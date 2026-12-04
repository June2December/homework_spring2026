from typing import Optional
import torch
from torch import nn
import numpy as np
import infrastructure.pytorch_util as ptu

from typing import Callable, Optional, Sequence, Tuple, List


class IQLAgent(nn.Module):
    def __init__(
        self,
        observation_shape: Sequence[int],
        action_dim: int,

        make_actor,
        make_actor_optimizer,
        make_critic,
        make_critic_optimizer,
        make_value,
        make_value_optimizer,

        discount: float,
        target_update_rate: float,
        alpha: float,
        expectile: float,
    ):
        super().__init__()

        self.actor = make_actor(observation_shape, action_dim)
        self.critic = make_critic(observation_shape, action_dim)
        self.target_critic = make_critic(observation_shape, action_dim)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.value = make_value(observation_shape)

        self.actor_optimizer = make_actor_optimizer(self.actor.parameters())
        self.critic_optimizer = make_critic_optimizer(self.critic.parameters())
        self.value_optimizer = make_value_optimizer(self.value.parameters())

        self.discount = discount
        self.target_update_rate = target_update_rate
        self.alpha = alpha
        self.expectile = expectile

    def get_action(self, observation: np.ndarray):
        """
        Used for evaluation.
        """
        observation = ptu.from_numpy(np.asarray(observation))[None]
        action = self.actor(observation).mode  # Take the mean (mode) action
        action = torch.clamp(action, -1, 1)
        return ptu.to_numpy(action[0])

    @staticmethod
    def iql_expectile_loss(
        adv: torch.Tensor, expectile: float,
    ) -> torch.Tensor:
        """
        Compute the expectile loss for IQL
        """
        # TODO(student): Implement the expectile loss
        # 근데 A 가 Q - V 아녔나 왜 식엔 L(V) 는 V-Q 에 대한 expectile loss..?

        # -> 같은 식을 부호만 뒤집어 쓴 것
        #    PDF  : x = V - Q,   가중치 |tau - I(x > 0)|  -> x > 0 (V 가 Q 보다 큼) 이면 |0.9 - 1| = 0.1, 아니면 0.9
        #    여기 : adv = Q - V = -x                      -> adv > 0 (V 가 Q 보다 작음) 이면 0.9, 아니면 0.1
        #    효과 : V 가 Q 보다 '낮을 때' 벌점이 9배 -> V 가 Q 들의 평균이 아니라 위쪽(max 근처)에 가서 붙음

        # if adv > 0 로 하면 "Boolean value of Tensor with more than one value is ambiguous" 에러
        #   adv 는 숫자 하나가 아니라 [B] 텐서. 칸마다 양수/음수가 섞여 있는데 if 는 True/False 하나만 받아서
        #   -> 칸마다 따로 고르는 torch.where(조건, 참인 칸에 쓸 값, 거짓인 칸에 쓸 값) 로 바꿈
        # 반환은 [B]. 평균은 부르는 쪽(update_v)에서 냄

        return torch.where(adv > 0, expectile * (adv ** 2), (1 - expectile) * (adv ** 2))

    @torch.compile
    def update_v(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ):
        """
        Update V(s) with expectile regression
        """
        # TODO(student): Compute the value loss
        # 근데 Value net 이 mlp 반환하는데 왜 squeeze 를 -1 해서 반환해야 되지?
        # -> mlp 가 output_size=1 이라 [B, 1] 로 나옴 (rl_networks.py:145). 끝의 1 을 떼서 [B] 로
        #    안 떼면 rewards [B] 랑 계산할 때 [B] + [B, 1] -> [B, B] 로 에러 없이 퍼져서 loss 가 조용히 틀림
        #    critic 도 같은 이유로 squeeze 해서 [2, B]
        v = self.value(observations)          # [B]

        # 식 (6): V(s) 를 min(타깃 Q1, 타깃 Q2)(s, a) 쪽으로 expectile 회귀. a 는 데이터 행동
        # [틀렸던 것]
        #  1) min 이 빠졌음. target_critic 출력은 [2, B]. 그대로 빼면 [2, B] - [B] = [2, B] 가 되고
        #     .mean() 이 Q1, Q2 를 '평균' 낸 셈이 됨. 식은 둘 중 작은 값 [B]
        #     .min(dim=0) 은 (값, 위치) 두 개를 줘서 .values 로 값만 꺼냄 (mean 은 .values 가 없고 min 은 있음)
        #  2) no_grad 가 없었음. 여기서 배우는 건 V 뿐이고 Q_target 은 정답지라 고정
        with torch.no_grad():
            Q_target = self.target_critic(observations, actions).min(dim=0).values   # [B]
        # Q - V 순서로 넣음 (위 함수의 adv). [B] -> 배치 평균 -> 숫자 하나
        loss = self.iql_expectile_loss(Q_target - v, self.expectile).mean()

        self.value_optimizer.zero_grad()
        loss.backward()
        self.value_optimizer.step()

        return {
            "v_loss": loss,
            "v_mean": v.mean(),
            "v_max": v.max(),
            "v_min": v.min(),
        }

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
        q = self.critic(observations, actions)       # [2, B]

        # 정답지 y = r + gamma * (1 - done) * V(s')      식 (5)
        # SAC+BC 랑 다른 건 이 한 줄: 타깃 Q(s', 정책이 뽑은 a') 자리에 V(s') 가 들어감
        # -> 정책이 뽑은 행동을 Q 에 넣을 일이 없어서, 데이터에 없는 행동의 Q 를 물어보지 않음 (IQL 의 핵심)
        # [틀렸던 것] no_grad 가 없었음. y 는 정답지라 고정이어야 하는데
        #  V 는 update_v 에서만 배움
        with torch.no_grad():
            V_next = self.value(next_observations)   # [B]
            y = rewards + self.discount * (1 - dones) * V_next   # [B]

        loss = ((q - y)**2).mean(dim=1).sum()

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
        Update the actor using advantage-weighted regression
        """
        # TODO(student): Compute the actor loss
        # 식 (7): L(pi) = -min(exp(alpha * A), M) * log pi(a|s),  a 는 '데이터 행동'
        # 뜻: 데이터 행동을 흉내 내되(BC), A 가 큰(= 평균보다 좋았던) 행동일수록 더 세게 흉내
        #     alpha = 0 이면 가중치가 전부 1 -> 그냥 BC. alpha 가 클수록 좋은 행동만 골라 따라 함
        #     (SAC+BC 는 alpha 가 클수록 BC 였음. 방향이 반대)

        dist = self.actor(observations)
        with torch.no_grad():
            # [틀렸던 것 2] min 이 빠졌음. critic 출력 [2, B] -> 식 (8) 은 min(Q1, Q2) [B]
            #   식 (8) 의 Q 엔 bar 가 없어서 target_critic 이 아니라 critic 을 쓴 건 맞았음
            A = self.critic(observations, actions).min(dim=0).values - self.value(observations)   # [B]
        # [틀렸던 것] log_prob(dist) 라고 썼음
        #   log_prob 는 "이 분포에서 '이 행동'이 나올 log 확률" 이라 괄호 안엔 행동이 들어가야 함
        #   식의 log pi(a|s) 에서 a 는 데이터 행동이니까 actions. dist 는 위에서 만든 걸 그대로 씀 (actor 두 번 안 부름)
        #   sacbc 는 정책이 뽑은 a_pi 를 넣었는데 여긴 뽑지 않음 -> rsample 도 필요 없음
        log_probs = dist.log_prob(actions)    # [B] (Independent 분포라 행동 차원은 이미 합쳐짐)
        
        loss = (-1 * torch.clamp(torch.exp(A * self.alpha), max=100.0) * log_probs).mean()

        self.actor_optimizer.zero_grad()
        loss.backward()
        self.actor_optimizer.step()

        return {
            "actor_loss": loss,
            "mse": torch.mean((dist.mode - actions) ** 2),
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
        metrics_v = self.update_v(observations, actions)
        metrics_q = self.update_q(observations, actions, rewards, next_observations, dones)
        metrics_actor = self.update_actor(observations, actions)
        metrics = {
            **{f"value/{k}": v.item() for k, v in metrics_v.items()},
            **{f"critic/{k}": v.item() for k, v in metrics_q.items()},
            **{f"actor/{k}": v.item() for k, v in metrics_actor.items()},
        }

        self.update_target_critic()

        return metrics

    def update_target_critic(self) -> None:
        # TODO(student): Update target_critic using Polyak averaging with self.target_update_rate
        # loss 나 metrics 를 섞는 게 아님. 신경망 안에 든 숫자(parameters)끼리 섞음
        # sacbc 랑 같은 코드. IQL 에서 target_critic 이 쓰이는 곳은 update_v 의 Q_target 한 군데
        # (V 는 타깃 망이 따로 없음)

        tau = self.target_update_rate
        for target_param, param in zip(self.target_critic.parameters(), self.critic.parameters()):
            # .data 로 값만 바꿈 (학습이 아니라 복사라서 grad 기록이 남으면 안 됨)
            target_param.data.copy_((1 - tau) * target_param.data + tau * param.data)
