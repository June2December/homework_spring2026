from typing import Optional
import torch
from torch import nn
import numpy as np
import infrastructure.pytorch_util as ptu

from typing import Callable, Optional, Sequence, Tuple, List


class FQLAgent(nn.Module):
    def __init__(
        self,
        observation_shape: Sequence[int],
        action_dim: int,

        make_bc_actor,
        make_bc_actor_optimizer,
        make_onestep_actor,
        make_onestep_actor_optimizer,
        make_critic,
        make_critic_optimizer,

        discount: float,
        target_update_rate: float,
        flow_steps: int,
        alpha: float,
    ):
        super().__init__()

        self.action_dim = action_dim

        self.bc_actor = make_bc_actor(observation_shape, action_dim)
        self.onestep_actor = make_onestep_actor(observation_shape, action_dim)
        self.critic = make_critic(observation_shape, action_dim)
        self.target_critic = make_critic(observation_shape, action_dim)
        self.target_critic.load_state_dict(self.critic.state_dict())

        self.bc_actor_optimizer = make_bc_actor_optimizer(self.bc_actor.parameters())
        self.onestep_actor_optimizer = make_onestep_actor_optimizer(self.onestep_actor.parameters())
        self.critic_optimizer = make_critic_optimizer(self.critic.parameters())

        self.discount = discount
        self.target_update_rate = target_update_rate
        self.flow_steps = flow_steps
        self.alpha = alpha

    def get_action(self, observation: np.ndarray):
        """
        Used for evaluation.
        """
        observation = ptu.from_numpy(np.asarray(observation))[None]
        # TODO(student): Compute the action for evaluation
        # Hint: Unlike SAC+BC and IQL, the evaluation action is *sampled* (i.e., not the mode or mean) from the policy
        # 힌트가 sample 이라는데 VectorFieldPolicy 보면 forward 에 net 그냥 통과한 다움에 웬 tanh ? 그리고 cat
        # 그리고 웬 action_dim 만큼 noise 에 곱 그냥 noise 곱이 아니라 긜고 수식엔 없던 웬 clamp?

        # action 같이 받는 VectorFieldPolicy 인거 같은데, 
        noise = torch.randn(observation.shape[0], self.action_dim, device=ptu.device)
        action = self.onestep_actor(observation, noise)
        action = torch.clamp(action, -1, 1)
        return ptu.to_numpy(action)[0]

    @torch.compile
    def get_bc_action(self, observation: torch.Tensor, noise: torch.Tensor):
        """
        Used for training.
        """
        # TODO(student): Compute the BC flow action using the Euler method for `self.flow_steps` steps
        # Hint: This function should *only* be used in `update_onestep_actor`
        # a = (1 - t)z + t * a / 는 학습할때 a 틸트인데

        # Euler: action = noise 에서 F 번, action += (1/F) * bc_actor(obs, action, t=i/F 를 [B, 1] 로)
        # 한 걸음 시간 간격. 시간 0 -> 1 을 F(=10) 칸으로 나눔 -> 0.1
        dt = 1 / self.flow_steps
        # 출발 위치 t = 0 일 때 1*z + 0*a ??
        action = noise                              # [B, ac_dim]
        for i in range(self.flow_steps):
            # 지금 시각 t = i/F  (i = 0..9 -> t = 0.0, 0.1, ..., 0.9. 칸의 '시작' 시각에서 속도를 잼)
            # cat 으로 붙이려면 행 수(B)가 같아야 해서 숫자 하나가 아니라 샘플마다 t 를 하나씩 가진 [B, 1]
            #   (*noise.shape[:-1], 1) = 마지막 차원(ac_dim)만 1 로 바꾼 모양 = [B, 1]. forward 기본값이랑 같은 모양
            times = torch.full((*noise.shape[:-1], 1), i * dt, device=noise.device)

            # 지금 위치에서의 속도 [B, ac_dim]
            # bc_actor 가 teasher 인거
            v = self.bc_actor(observation, action, times)
            # 위치 += 시간 간격 * 속도. 10 번 하면 시간 1 만큼 이동
            action = action + dt * v
        # 행동 범위 [-1, 1] 로 자르기. 중간 위치는 밖으로 나가도 되니 반복문 밖에서 한 번만
        action = torch.clamp(action, -1, 1)
        return action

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
        # Hint: Use the one-step actor to compute next actions
        # Hint: Remember to clamp the actions to be in [-1, 1] when feeding them to the critic!
        
        """
        sacbc update_q 랑 뼈대 같음. 다른 건 다음 행동 뽑는 정책 하나 (식 16 의 pi_w(s', z))
        [틀렸던 것]
        - get_bc_action 씀 -> 식 16 은 one-step 정책. get_bc_action 은 update_onestep_actor 전용
        - clamp 없었음 -> critic 은 [-1, 1] 행동으로만 배워서 밖 값 넣으면 엉뚱한 Q 나옴
        - .mean() -> dim 없이 하면 [2, B] 전부 평균 내서 숫자 하나 됨. Q1, Q2 축(dim=0)만 평균 내야 [B]
        - no_grad 없었음 -> y 는 정답지라 고정
        loss 의 .mean(dim=-1).sum() 은 맞았음 : [2, B] -> B 평균 [2] -> 합해서 숫자 하나
        """
        # 여기서도 Q 가 두개긴 한데
        q = self.critic(observations, actions)    # [2, B]
        with torch.no_grad():
            z = torch.randn_like(actions)
            next_actions = torch.clamp(self.onestep_actor(next_observations, z), -1, 1)
            next_q = self.target_critic(next_observations, next_actions).mean(dim=0)    # [2, B] -> [B]
            y = rewards + self.discount * (1 - dones) * next_q
        loss = ((q - y)**2).mean(dim=-1).sum()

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
    def update_bc_actor(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ):
        """
        Update the BC actor
        """
        # TODO(student): Compute the BC flow loss
        # BC 항이 손실함수에 별도로 없는데 뭐지 파이 오메가  - 파이 v 인건가 그건 distillation loss 인거 같고
        # v 항이라면 t 인 self.flow_steps 입력 받아야 하는데 인자로 안 받고
        
        """
        식 13 flow matching = flow 버전 BC. 선생님(bc_actor)한테 길 위 어디서든 맞는 속도 가르치는 것
        [틀렸던 것]
        - bc_actor 출력(속도 [B, ac_dim])을 그대로 loss 로 씀 -> 숫자 하나 아니라 backward 에러
        - t 를 torch.full(.., 0.0) 로 둠 -> ã = z 만 배워서 t = 0.1~0.9 속도는 모름. t ~ Unif[0, 1] 이라 torch.rand
        - / self.action_dim 또 나눔 -> mean(dim=-1) 이 이미 1/|A|. 배치 평균도 빠졌었음
        정답 속도가 a - z 인 이유 : ã 가 z(t=0) 에서 a(t=1) 로 가는 직선이라 어디서든 속도 같음
        """
        z =torch.randn_like(actions, device=actions.device)
        times = torch.rand((*actions.shape[:-1], 1), device=actions.device)
        action_tilde = (1 - times) * z + times * actions
        pred = self.bc_actor(observations, action_tilde, times)

        y = actions - z

        loss = ((pred - y)**2).mean(dim=-1).mean() # 행동 차원 A로 나누고, 배치 평균

        self.bc_actor_optimizer.zero_grad()
        loss.backward()
        self.bc_actor_optimizer.step()

        return {
            "loss": loss,
        }

    @torch.compile
    def update_onestep_actor(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ):
        """
        Update the one-step actor
        """
        # TODO(student): Compute the one-step actor loss
        # Hint: Do *not* clip the one-step actor actions when computing the distillation loss

        """
        웬 clip 타령 : one-step actor net 에 그냥 -1,1 clamp 값 로 넣으면 grad 사라진데 0으로 

        반대로 q_loss 에선 오히려 clamp 를 해줘야 -1, 1 에서만 학습 했으니 위험
        특히 offline RL 앞 섹션에서도 계속 implicit 이나 BC 한게 ODD 걱정이였지,,, 댕복잡하누
        """

        z = torch.randn_like(actions)
        with torch.no_grad():
            target_actions = self.get_bc_action(observations, z)    # 선생님 행동 pi_v(s, z) [B, ac_dim]
        actions_pi = self.onestep_actor(observations, z)             # 학생 행동 pi_w(s, z). 여긴 clip 안 함

        distill_loss = self.alpha * ((actions_pi - target_actions)**2).mean(dim=-1).mean()

        # Hint: *Do* clip the one-step actor actions when feeding them to the critic
        actions_pi_clip = torch.clamp(actions_pi, -1, 1)
        q_loss = -self.critic(observations, actions_pi_clip).mean(dim=0).mean()    # [2, B] -> [B] -> 숫자

        # Total loss.
        loss = distill_loss + q_loss

        # Additional metrics for logging.
        """
        mse 는 loss 아니고 기록용 PDF tip
        실제 실행될 행동(자른 것)이 데이터 행동이랑 얼마나 먼가
        계속 커지면 alpha 키우고, 0 에 붙어 있으면 alpha 줄임
        """
        with torch.no_grad():
            mse = ((actions_pi_clip - actions)**2).mean()

        self.onestep_actor_optimizer.zero_grad()
        loss.backward()
        self.onestep_actor_optimizer.step()

        return {
            "total_loss": loss,
            "distill_loss": distill_loss,
            "q_loss": q_loss,
            "mse": mse,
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
        metrics_bc_actor = self.update_bc_actor(observations, actions)
        metrics_onestep_actor = self.update_onestep_actor(observations, actions)
        metrics = {
            **{f"critic/{k}": v.item() for k, v in metrics_q.items()},
            **{f"bc_actor/{k}": v.item() for k, v in metrics_bc_actor.items()},
            **{f"onestep_actor/{k}": v.item() for k, v in metrics_onestep_actor.items()},
        }

        self.update_target_critic()

        return metrics

    def update_target_critic(self) -> None:
        # TODO(student): Update target_critic using Polyak averaging with self.target_update_rate
        """
        [틀렸던 것]
        - self.target_critic.data : 망 객체엔 .data 없음 (AttributeError). 파라미터 하나하나인 target_parm.data 여야 함
        - 둘째 항에 target 이 또 곱해져 있었음 -> (1 - tau) * target + tau * online 그대로
        """
        for target_parm, parm in zip(self.target_critic.parameters(), self.critic.parameters()):
            target_parm.data.copy_(target_parm.data * (1 - self.target_update_rate) + parm.data * self.target_update_rate)
