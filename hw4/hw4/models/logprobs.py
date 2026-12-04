from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def compute_per_token_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    enable_grad: bool = True,
) -> torch.Tensor:
    """Returns log p(x_t | x_<t) for t in [1, L-1]. input_ids/attention_mask are [B, L]; output is [B, L-1]."""
    # TODO(student): implement next-token log-probs aligned to target tokens.
    # Notation:
    # - B = batch size (number of sequences)
    # - L = tokenized sequence length including prompt, completion, and any padding
    # - V = vocabulary size
    #
    # Hugging Face model call signature to use here:
    #   out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    # and then out.logits has shape [B, L, V].
    #
    # For token position t>=1, use logits at position t-1 to score target token x_t:
    #   log p(x_t | x_<t) = log_softmax(logits[:, t-1, :])[x_t].
    #
    # The naive implementation would take logits[:, :-1, :] with shape [B, L-1, V],
    # materialize ANOTHER dense [B, L-1, V] log_softmax tensor, and then gather the
    # entries for the target tokens input_ids[:, 1:].
    #
    # A more memory-efficient path is to reuse the existing logits tensor and call
    # F.cross_entropy(..., reduction='none'), because cross-entropy is exactly the
    # fused "log_softmax + gather target token + negative sign" operation.
    # Concretely:
    # - logits[:, :-1, :] has shape [B, L-1, V]
    # - targets = input_ids[:, 1:] has shape [B, L-1]
    # - flatten to [(B*(L-1)), V] and [B*(L-1)]
    # - compute per-token NLL with reduction='none'
    # - negate and reshape back to [B, L-1]
    #
    # Respect enable_grad: when enable_grad=False this function should not build an
    # autograd graph.
    # enable_grad=False (rollout 수집) 이면 no_grad 처럼, True (학습) 이면 grad 흐름
    with torch.set_grad_enabled(enable_grad):
        # 입력: input_ids [B, L], attention_mask [B, L]
        # 출력: logits [B, L, V]
        #   logits[b, t, :] = b번째 문장에서 0..t 번 토큰까지 본 뒤 "t+1 번 토큰" 후보 V개의 점수
        out = model(input_ids, attention_mask, use_cache=False)
        logits = out.logits  # [B, L, V]

        B, L = input_ids.shape   # B = 문장(답변) 개수, L = 토큰 길이 (프롬프트+답변+패딩)
        V = logits.shape[-1]     # V = 어휘 크기 (약 15만)

        # 한 칸 어긋나게 짝짓기. 예) L=4, 토큰 [A, B, C, D]
        #   logits 위치 0 (A 봄)      -> 정답 B = input_ids[:, 1]
        #   logits 위치 1 (A,B 봄)    -> 정답 C = input_ids[:, 2]
        #   logits 위치 2 (A,B,C 봄)  -> 정답 D = input_ids[:, 3]
        #   logits 위치 3 (다 봄)     -> 정답 없음 (문장 끝) => 버림
        pred = logits[:, :-1, :]   # [B, L-1, V] 위치 0..L-2 만 씀 (마지막 위치 버림)
        target = input_ids[:, 1:]  # [B, L-1]    토큰 1..L-1 만 씀 (첫 토큰은 예측한 logits 가 없음)

        # F.cross_entropy 는 (예측 [개수, V], 정답 [개수]) 모양만 받아서 한 줄로 폄
        #   pred.reshape(-1, V)  : [B, L-1, V] -> [B*(L-1), V]
        #   target.reshape(-1)   : [B, L-1]    -> [B*(L-1)]
        # 결과 nll = -log p(정답 토큰), reduction='none' 이라 평균 안 내고 토큰마다 하나씩
        nll = F.cross_entropy(pred.reshape(-1, V), target.reshape(-1), reduction="none")  # [B*(L-1)]

        # 부호 뒤집어서 log p 로, 모양은 다시 [B, L-1]
        #   결과[b, t] = log p(토큰 t+1 | 토큰 0..t)
        return -nll.reshape(B, L - 1)


def build_completion_mask(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_input_len: int,
    pad_token_id: int,
) -> torch.Tensor:
    """Mask over per-token positions [B, L-1], selecting completion tokens only."""
    # TODO(student): return a float mask of shape [B, L-1] on the same device as
    # input_ids. Here input_ids and attention_mask both have shape [B, L].
    #
    # The per-token logprob tensor is indexed by t in [0, L-2], where entry t scores
    # token input_ids[:, t+1]. Therefore:
    #   mask[:, t] should be 1 iff token (t+1) belongs to the generated completion
    #   and is not padding; otherwise 0.
    # Equivalently, the FIRST completion token lives at token index prompt_input_len
    # in input_ids, which corresponds to per-token logprob index prompt_input_len - 1.
    #
    # prompt_input_len is the (padded) prompt length before completion tokens were
    # appended. You can use attention_mask to exclude padding; pad_token_id is passed
    # for convenience but a direct attention-mask-based solution is fine.

    # 예) L=6, prompt_input_len=3, 마지막 하나는 패딩
    #   토큰 번호       :  0   1   2 |  3   4 |  5
    #   input_ids       : P0  P1  P2 | C0  C1 | PAD
    #   attention_mask  :  1   1   1 |  1   1 |  0        [B, L]
    #
    #   logprob 칸 t    :  0   1   2   3   4              [B, L-1]  (칸 t 는 토큰 t+1 을 채점)
    #   칸 t 가 채점    : P1  P2  C0  C1  PAD
    #   원하는 mask     :  0   0   1   1   0

    # 1) 패딩 제외: attention_mask 를 한 칸 밀어서 자르면 칸 t 에 "토큰 t+1 이 진짜 토큰인가" 가 옴
    #    attention_mask[:, 1:] : [B, L] -> [B, L-1]   예시 결과: 1 1 1 1 0
    #    clone  = 아래에서 0 을 덮어쓸 거라 원본 attention_mask 안 건드리게 복사
    #    float  = 나중에 logprob(실수) 이랑 곱해야 해서
    mask = attention_mask[:, 1:].clone().float()  # [B, L-1]

    # 2) 프롬프트 제외: 첫 completion 토큰(C0)은 토큰 번호 prompt_input_len,
    #    그 점수는 한 칸 앞인 칸 prompt_input_len - 1 에 있음 (예시: 3 - 1 = 2)
    #    그래서 그 앞 칸들 (예시: 칸 0, 1) 은 프롬프트를 채점하는 칸 -> 0
    #    max(..., 0) = prompt_input_len 이 0 일 때 -1 이 돼서 [:-1] 로 거의 다 지워지는 것 방지
    first_completion_idx = max(prompt_input_len - 1, 0)
    mask[:, :first_completion_idx] = 0.0          # 예시 결과: 0 0 1 1 0

    # [B, L-1] float, attention_mask 에서 만들어서 device 도 같음
    return mask


def masked_sum(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (x * mask).sum(dim=1) / (mask.sum(dim=1) + eps)


def masked_mean(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (x * mask).sum() / (mask.sum() + eps)


def masked_mean_per_row(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (x * mask).sum(dim=1) / (mask.sum(dim=1) + eps)


def approx_kl_from_logprobs(
    new_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
    log_ratio_clip: float = 20.0,
) -> torch.Tensor:
    """Positive KL proxy from sampled actions."""
    # TODO(student): implement a masked mean KL proxy. All three inputs have shape
    # [B, L-1], and mask selects only completion-token positions.
    #
    # This is an approximate / sampled KL, not an exact full-vocabulary KL at each
    # position: we only evaluate the sampled completion tokens a, then average over
    # those sampled tokens.
    #
    # Compute:
    # 1. delta = clamp(log p_ref(a) - log p_new(a), [-log_ratio_clip, log_ratio_clip])
    # 2. per_token = exp(delta) - delta - 1
    # 3. return the masked average over completion tokens
    #
    # Why this estimates KL(p_new || p_ref):
    # With delta = log(p_ref(a) / p_new(a)) and a ~ p_new,
    #   E[exp(delta)] = E[p_ref(a) / p_new(a)] = 1.
    # So
    #   E[exp(delta) - delta - 1] = -E[delta]
    #                             = E[log p_new(a) - log p_ref(a)]
    #                             = KL(p_new || p_ref).
    #
    # The clamp to [-20, 20] is for numerical stability / variance control.
    delta = torch.clamp(ref_logprobs - new_logprobs, min=-log_ratio_clip, max=log_ratio_clip)
    per_token = torch.exp(delta) - delta - 1
    return masked_mean(per_token, mask, eps)
    # raise NotImplementedError("student TODO: approx_kl_from_logprobs")
