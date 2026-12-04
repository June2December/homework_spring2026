from __future__ import annotations

import math
from typing import Dict

import torch

from hw4.models.logprobs import (
    approx_kl_from_logprobs,
    compute_per_token_logprobs,
    masked_mean,
    masked_mean_per_row,
)
from hw4.rl.base import RLAlgorithm
from hw4.rollout.rollout_buffer import RolloutBatch, iter_minibatches
from hw4.utils.torch_utils import clip_grad_norm_


class GRPO(RLAlgorithm):
    """GRPO update with a PPO-style clipped surrogate over completion tokens."""

    name = "grpo"

    def update(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        rollout: RolloutBatch,
        grad_accum_steps: int = 1,
    ) -> Dict[str, float]:
        cfg = self.cfg
        model.train()
        model.config.use_cache = False

        total_loss = 0.0
        total_kl = 0.0
        total_clipfrac = 0.0
        total_entropy = 0.0
        n_mb = 0
        accum = 0
        skipped_empty = 0
        skipped_nonfinite = 0
        total_grad_norm = 0.0
        opt_steps = 0
        trainable_params = [p for p in model.parameters() if p.requires_grad]

        optimizer.zero_grad(set_to_none=True)
        rng = torch.Generator(device=rollout.input_ids.device)
        rng.manual_seed(self._next_update_seed())

        for _ in range(cfg.ppo_epochs):
            for mb in iter_minibatches(
                rollout,
                cfg.minibatch_size,
                shuffle=True,
                generator=rng,
                device=next(model.parameters()).device,
            ):
                adv = mb.advantages.clamp(-cfg.adv_clip, cfg.adv_clip).detach()
                mask = mb.completion_mask
                if float(mask.sum().item()) <= 0.0:
                    skipped_empty += 1
                    continue

                # TODO(student): compute the GRPO minibatch quantities used by the
                # loss / logging code below.
                #
                # Shapes:
                # - mb.input_ids and mb.attention_mask: [B_mb, L]
                # - new_logp, mb.old_logprobs, mb.ref_logprobs, mask: [B_mb, L-1]
                # - adv: [B_mb]
                #
                # The rollout already cached:
                # - mb.old_logprobs: sampled-token log-probs under the behavior policy
                # - mb.ref_logprobs: sampled-token log-probs under the frozen reference
                # So in this update you should only recompute new_logp with the current
                # trainable policy model.
                #
                # Suggested order:
                # 1. new_logp = compute_per_token_logprobs(model, mb.input_ids, mb.attention_mask)
                # 2. log_ratio = clamp(new_logp - mb.old_logprobs, [-20, 20]) BEFORE exp
                #    for numerical stability
                # 3. ratio = exp(log_ratio)
                # 4. Broadcast advantages to per-token shape via adv.unsqueeze(1)
                # 5. Build the PPO-style unclipped / clipped token objectives:
                #      unclipped_t = ratio_t * A_i
                #      clipped_t   = clip(ratio_t, 1-clip_eps, 1+clip_eps) * A_i
                #      per_token_obj_t = min(unclipped_t, clipped_t) * mask_t
                # 6. Zero out prompt/padding positions with mask, then average over
                #    completion-token positions within each sampled completion:
                #      seq_obj_i = sum_t per_token_obj_{i,t} / (sum_t mask_{i,t} + eps)
                #    The helper masked_mean_per_row(...) imported above is useful here.
                # 7. pg_loss = - mean_i seq_obj_i
                # 8. kl = approx_kl_from_logprobs(new_logp, mb.ref_logprobs, mask)
                # 9. entropy = -masked_mean(new_logp, mask) for LOGGING ONLY
                #    (do not add an entropy term to the loss)
                # 10. clipfrac = masked fraction of completion-token positions where
                #     the PPO ratio was clipped outside [1-clip_eps, 1+clip_eps]
                
                # 1) 지금 정책(LoRA 켠 모델, 방금 전 minibatch 에서도 업데이트된 상태)이
                #    rollout 때 뽑힌 토큰들에 "지금" 주는 log-prob. 학습이라 grad 켜짐
                #    new_logp[i, t] = log pi_theta(토큰 t+1 | 앞 토큰들)          [B_mb, L-1]
                new_logp = compute_per_token_logprobs(model, mb.input_ids, mb.attention_mask)

                # 2) 비교 상대는 기준(ref) 모델이 아니라 old = "이 답변을 생성했던 그 순간의 정책"
                #    (ref 는 LoRA 끈 원본이고 KL 항(8번)에서만 씀. old/ref 헷갈리지 말기)
                #    log(pi_theta / pi_old) = new_logp - old_logprobs              [B_mb, L-1]
                #    exp 하기 전에 [-20, 20] 으로 눌러서 exp 가 폭발 안 하게
                #    torch.clamp 는 리스트 말고 min=, max= 로 따로 줘야 함
                log_ratio = torch.clamp(new_logp - mb.old_logprobs, min=-20.0, max=20.0)

                # 3) 갖고 있는 게 log 라서 exp 로 진짜 확률 비율로 바꿈
                #    ratio = pi_theta / pi_old. 첫 epoch 첫 minibatch 에선 거의 1 (정책이 아직 안 변함) [B_mb, L-1]
                ratio = torch.exp(log_ratio)

                # 4) adv 는 답변당 하나 [B_mb], ratio 는 토큰마다 [B_mb, L-1]
                #    [B_mb] -> [B_mb, 1] 로 만들면 곱할 때 같은 답변의 모든 토큰에 같은 A 가 퍼짐
                adv_broadcast = adv.unsqueeze(1)  # [B_mb, 1]

                # 5) PPO clip. 여기 쓰는 건 clip_eps (0.1), adv_clip (5.0) 아님!
                #    unclipped = ratio * A                                         [B_mb, L-1]
                #    clipped   = ratio 를 [1-eps, 1+eps] = [0.9, 1.1] 로 자른 뒤 * A [B_mb, L-1]
                #    둘 중 작은 쪽 = "정책을 old 에서 너무 멀리 옮겨서 얻는 이득은 인정 안 함"
                #    파이썬 min() 은 텐서 원소별 비교가 안 돼서 torch.minimum 써야 함
                unclipped_t = ratio * adv_broadcast
                clipped_t = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_broadcast
                per_token_obj_t = torch.minimum(unclipped_t, clipped_t)  # [B_mb, L-1]

                # 6) 프롬프트/패딩 칸은 mask 로 지우고, 답변마다 completion 토큰 평균
                #    masked_mean_per_row 안에서 (x * mask).sum(dim=1) / mask.sum(dim=1) 을 해줌
                #    [B_mb, L-1] -> [B_mb]   (reinforce 의 seq_logp 랑 같은 자리)
                seq_obj_i = masked_mean_per_row(per_token_obj_t, mask)

                # 7) 답변들 평균 내서 숫자 하나. 키우고 싶은 값이라 마이너스 붙여서 loss 로   [B_mb] -> 스칼라
                pg_loss = -seq_obj_i.mean()

                # 8) 원본(ref) 모델에서 너무 멀어지지 않게 하는 벌점. reinforce 랑 똑같음     스칼라
                kl = approx_kl_from_logprobs(new_logp, mb.ref_logprobs, mask)

                # 9) 로깅 전용 (loss 에 안 들어감). completion 토큰의 평균 -log p            스칼라
                entropy = -masked_mean(new_logp, mask)

                # 10) 로깅 전용. completion 토큰 중 ratio 가 [0.9, 1.1] 밖으로 나가서 잘린 비율
                #     was_clipped: 잘렸으면 1., 아니면 0.   [B_mb, L-1]  -> masked_mean 으로 스칼라
                #     이 값이 크면 = 정책이 old 에서 많이 움직였다는 신호
                was_clipped = ((ratio < 1.0 - cfg.clip_eps) | (ratio > 1.0 + cfg.clip_eps)).float()
                clipfrac = masked_mean(was_clipped, mask)

                loss = (pg_loss + cfg.kl_coef * kl) / max(1, grad_accum_steps)
                if not torch.isfinite(loss):
                    skipped_nonfinite += 1
                    optimizer.zero_grad(set_to_none=True)
                    accum = 0
                    continue
                loss.backward()

                accum += 1

                if (accum % max(1, grad_accum_steps)) == 0:
                    gnorm = clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                    if not math.isfinite(gnorm):
                        skipped_nonfinite += 1
                        optimizer.zero_grad(set_to_none=True)
                        accum = 0
                        continue
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    total_grad_norm += float(gnorm)
                    opt_steps += 1

                total_loss += float((loss.detach() * max(1, grad_accum_steps)).item())
                total_kl += float(kl.detach().item())
                total_entropy += float(entropy.detach().item())
                total_clipfrac += float(clipfrac.detach().item())
                n_mb += 1

        if accum > 0 and (accum % max(1, grad_accum_steps)) != 0:
            gnorm = clip_grad_norm_(trainable_params, cfg.max_grad_norm)
            if math.isfinite(gnorm):
                optimizer.step()
                total_grad_norm += float(gnorm)
                opt_steps += 1
            else:
                skipped_nonfinite += 1
            optimizer.zero_grad(set_to_none=True)

        denom = max(1, n_mb)
        return {
            "train/policy_loss_with_kl_penalty_mean_over_minibatches": total_loss / denom,
            "train/approximate_kl_divergence_policy_vs_reference_mean_over_minibatches": total_kl / denom,
            "train/policy_token_entropy_mean_over_minibatches": total_entropy / denom,
            "train/fraction_of_completion_tokens_where_ppo_ratio_was_clipped_mean_over_minibatches": total_clipfrac / denom,
            "train/count_minibatches_skipped_because_completion_mask_had_no_tokens": float(skipped_empty),
            "train/count_update_attempts_skipped_due_to_nonfinite_loss_or_gradients": float(skipped_nonfinite),
            "train/gradient_global_norm_after_clipping_mean_over_optimizer_steps": total_grad_norm / max(1, opt_steps),
            "train/count_optimizer_steps_per_training_iteration": float(opt_steps),
        }
