from typing import Optional
import torch
from torch import nn
import numpy as np
import infrastructure.pytorch_util as ptu

from typing import Callable, Optional, Sequence, Tuple, List


class SACBCAgent(nn.Module):
    def __init__(
        self,
        observation_shape: Sequence[int],
        action_dim: int,

        make_actor,
        make_actor_optimizer,
        make_critic,
        make_critic_optimizer,
        make_beta,
        make_beta_optimizer,

        discount: float,
        target_update_rate: float,
        alpha: float,
    ):
        super().__init__()

        self.actor = make_actor(observation_shape, action_dim)
        self.critic = make_critic(observation_shape, action_dim)
        self.target_critic = make_critic(observation_shape, action_dim)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.beta = make_beta()

        self.actor_optimizer = make_actor_optimizer(self.actor.parameters())
        self.critic_optimizer = make_critic_optimizer(self.critic.parameters())
        self.beta_optimizer = make_beta_optimizer(self.beta.parameters())

        self.discount = discount
        self.target_update_rate = target_update_rate
        self.alpha = alpha

        self.target_entropy = -action_dim / 2  # Heuristic value (|A| / 2) from the SAC paper.

    def get_action(self, observation: np.ndarray):
        """
        Used for evaluation.
        """
        observation = ptu.from_numpy(np.asarray(observation))[None]
        # Get the mode action from a tanh transformed distribution.
        action = self.actor(observation).base_dist.base_dist.mode.tanh()
        return ptu.to_numpy(action[0])

    @torch.compile
    def update_q(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
    ) -> dict:
        """
        Update Q(s, a)
        """
        # TODO(student): Compute the Q loss
        # q: [2, B]. critic 이 EnsembleCritic(n_ensembles=2) 라서 Q1, Q2 가 한 텐서에 쌓여 나옴
        #    q[0] = Q1(s, a), q[1] = Q2(s, a). 그래서 수식엔 Q 가 둘인데 변수는 하나
        #    여기 a 는 데이터에 있는 행동 (정책이 뽑은 행동 아님)
        q = self.critic(observations, actions)

        # 정답지 y = r + gamma * (1 - done) * (타깃 Q1, Q2 의 평균)(s', a')      식 (2) + tip 의 done
        # [처음 쓴 것에서 틀렸던 것]
        #  1) .mean(dim=0).values  -> .values 는 min/max 결과(값, 위치)에만 있음. mean 은 텐서를 바로 줌
        #  2) 끝에 / 2             -> mean(dim=0) 이 이미 2 로 나눈 것. 또 나누면 타깃 Q 가 절반이 됨
        #  3) no_grad 없이 계산    -> y 는 정답지라 고정이어야 함. 안 끊으면 loss.backward() 가
        #                             target_critic, actor 쪽으로도 grad 를 흘림 (HW3 DQN target 이랑 같은 이유)
        #  4) rsample()            -> grad 를 살리려고 쓰는 건데 여긴 no_grad 라 sample() 이면 됨
        with torch.no_grad():
            next_actions = self.actor(next_observations).sample()
            # 타깃 Q 두 개 [2, B] -> Q 축(dim=0)으로 평균 -> [B]
            # 원래 SAC 는 min 인데 mean
            next_q = self.target_critic(next_observations, next_actions).mean(dim=0)
            # done = 1 이면 뒤를 안 더함. rewards, dones, next_q 전부 [B] -> y [B]
            y = rewards + self.discount * (1 - dones) * next_q

        # 식 (1): Q1, Q2 각각 (Q - y)^2 를 배치 평균 낸 뒤 둘을 '더함'
        #   q [2, B] - y [B] : 뒤 축(B)이 같아서 y 가 두 줄에 자동으로 맞춰짐 -> [2, B]
        #   .mean(dim=1)     : 배치 축 평균 -> [2]
        #   .sum()           : Q 두 개 합 -> 숫자 하나
        # nn.MSELoss()(q, y) 로 썼었는데 그건 2*B 칸을 한꺼번에 평균 내서 식의 절반이 되고,
        # 모양이 달라서([2, B] vs [B]) 경고도 뜸. 그래서 식 그대로 풀어 씀
        loss = ((q - y) ** 2).mean(dim=1).sum()

        self.critic_optimizer.zero_grad()
        loss.backward()
        self.critic_optimizer.step()

        return {
            "q_loss": loss,
            "q_mean": q.mean(),
            "q_max": q.max(),
            "q_min": q.min(),
        }

    @torch.compile
    def update_actor(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ):
        """
        Update the actor
        """
        # TODO(student): Compute the actor loss

        # 먼저 세 가지를 세워 둠: 분포 -> 행동 -> 그 행동의 log 확률
        # [틀렸던 것] a_pi = self.actor(observations) 라고 썼는데 그건 행동이 아니라 '분포'
        dist = self.actor(observations)       # tanh 씌운 분포 (rl_networks.py:89-90)
        
        # rsample 이어야 grad 가 a_pi 를 거쳐 actor 까지 흐름. sample() 은 grad 가 끊겨서 정책이 안 배움
        a_pi = dist.rsample()                 # [B, ac_dim]
        # Independent 분포라 행동 차원은 이미 합쳐져서 나옴
        log_prob = dist.log_prob(a_pi)        # [B]

        # 1) Q 를 키우는 항. critic 출력 [2, B] -> Q 축 평균 [B] -> 배치 평균 -> 키우고 싶으니 마이너스
        # [틀렸던 것] self.critic(...).rsample() : rsample 은 분포의 함수. critic 출력은 그냥 텐서
        #             .values : 위 update_q 랑 같은 실수 (mean 엔 없음)
        q_loss = -self.critic(observations, a_pi).mean(dim=0).mean()

        # 2) 데이터 행동에 묶는 항 (BC).
        # mses = 샘플마다 하나씩인 MSE 라서 복수형. 식의 (1/|A|) * ||a_pi - a||^2 가 이거
        #   (a_pi - actions)^2 : [B, ac_dim]
        #   .mean(dim=-1)      : 행동 차원 평균 = 1/|A| -> [B]
        # [틀렸던 것] nn.MSELoss()(actions, a_pi) 는 숫자 하나를 줘서 [B] 가 안 됨
        #             bc_loss 에서 / actions.shape[-1] 로 또 나눴는데 평균을 이미 냈으니 중복
        #             (sum 대신 mean 을 써야 PDF 의 alpha 권장값 30~1000 이 그대로 맞음)
        mses = ((a_pi - actions) ** 2).mean(dim=-1)
        bc_loss = self.alpha * mses.mean()

        # 3) 엔트로피 항. beta * log pi(a_pi|s) 의 배치 평균
        # self.beta 는 숫자가 아니라 LogParam 객체(안에 log beta 저장). self.beta() 로 불러야 exp 씌운 값이 나옴
        # beta 는 update_beta 가 따로 배우니까 여기선 detach
        # [틀렸던 것] torch.logprob 는 없는 함수 -> dist.log_prob(...)
        #             a_pi.rsample() 로 또 뽑았는데, 위 q_loss 에 넣은 것과 '같은' a_pi 여야 함
        entropy_loss = (self.beta().detach() * log_prob).mean()

        loss = q_loss + bc_loss + entropy_loss

        self.actor_optimizer.zero_grad()
        loss.backward()
        self.actor_optimizer.step()

        return {
            "total_loss": loss,
            "q_loss": q_loss,
            "bc_loss": bc_loss,
            "entropy_loss": entropy_loss,
            "mse": mses.mean(),
        }

    @torch.compile
    def update_beta(
        self,
        observations: torch.Tensor,
    ):
        """
        Update the beta parameter using dual gradient descent.
        """
        actor_dists = self.actor(observations)
        actor_actions = actor_dists.rsample()
        log_probs = actor_dists.log_prob(actor_actions)

        loss = self.beta() * (-log_probs - self.target_entropy).detach().mean()

        self.beta_optimizer.zero_grad()
        loss.backward()
        self.beta_optimizer.step()

        return {
            "beta_loss": loss,
            "beta": self.beta(),
        }

    def update(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
        step: int,
    ):
        metrics_q = self.update_q(observations, actions, rewards, next_observations, dones)
        metrics_actor = self.update_actor(observations, actions)
        metrics_beta = self.update_beta(observations)
        metrics = {
            **{f"critic/{k}": v.item() for k, v in metrics_q.items()},
            **{f"actor/{k}": v.item() for k, v in metrics_actor.items()},
            **{f"beta/{k}": v.item() for k, v in metrics_beta.items()},
        }

        self.update_target_critic()

        return metrics

    def update_target_critic(self) -> None:
        # TODO(student): Update target_critic using Polyak averaging with self.target_update_rate
        # Polyak averaging = 타깃 신경망의 '가중치'를 지금 신경망 쪽으로 매 step 조금씩 옮기는 것
        #   타깃 <- (1 - tau) * 타깃 + tau * 지금,   tau = self.target_update_rate = 0.005
        # loss 나 metrics 를 섞는 게 아님. 신경망 안에 든 숫자(parameters)끼리 섞음
        # (BatchNorm/LayerNorm 은 층을 지나가는 값을 평균 내는 거고, 이건 가중치를 시간에 걸쳐 평균 내는 것)
        # tau 는 '지금' 쪽에 곱함. 거꾸로 넣으면 타깃이 매 step 거의 통째로 덮여서 타깃을 둔 의미가 없어짐
        # HW3 sac_agent.py:337-343 soft_update_target_critic 이랑 같은 일
        tau = self.target_update_rate
        for target_param, param in zip(self.target_critic.parameters(), self.critic.parameters()):
            # .data 로 값만 바꿈 (학습이 아니라 복사라서 grad 기록이 남으면 안 됨)
            target_param.data.copy_((1 - tau) * target_param.data + tau * param.data)
