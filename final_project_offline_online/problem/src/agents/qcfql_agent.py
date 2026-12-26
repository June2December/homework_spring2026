from typing import Sequence

import numpy as np
import torch
from torch import nn

import infrastructure.pytorch_util as ptu


class QCFQLAgent(nn.Module):
    """
    FQL 에서 '행동 1개' 자리를 전부 '행동 h 개 이어붙인 청크' 로 바꾼 것
    네트워크 셋(선생님 bc_actor, 학생 onestep_actor, critic 2개)이랑 손실 모양은 fql_agent.py 랑 같고
    다른 곳은
        1. 차원      : 행동 |A| → 청크 |A|*h (네트워크 입출력, 노이즈 전부)
        2. critic y  : r + g*Q  →  R(보상 h개 할인 합) + g^h * Q
        3. 실행      : 청크를 한 번 뽑아서 h 스텝 동안 하나씩 꺼내 씀
        4. 목줄 alpha: online 에서 바꾸거나 자동으로 움직일 수 있게 텐서로 들고 있음
    데이터를 h 칸씩 묶어 뽑는 건 여기가 아니라 ChunkReplayBuffer (replay_buffer.py) 가 함
    """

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
        horizon_length: int,
    ):
        super().__init__()

        # 여기 들어오는 action_dim 은 dataset.sample(1)['actions'].shape[-1] 이라 이미 |A|*h 인거지
        # (cube 면 5*5 = 25). 그래서 네트워크는 fql 이랑 똑같이 action_dim 만 넘기면 알아서 청크 크기가 됨
        self.action_dim = action_dim
        self.horizon_length = horizon_length
        # env.step 에는 행동 하나(|A|)만 들어가니까 청크를 다시 쪼갤 때 필요
        self.env_action_dim = action_dim // horizon_length
        assert self.env_action_dim * horizon_length == action_dim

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

        # fql 에선 self.alpha = alpha 로 그냥 숫자였는데 여기선 학습 도중에 값이 바뀜
        # 숫자로 두면 torch.compile 이 그 값을 박아넣고 컴파일해서 바뀔 때마다 다시 컴파일할거 같음
        # 텐서(buffer)로 두면 값만 바뀌는 건 상관없고, state_dict 에도 같이 저장됨
        # optimizer 가 업데이트하는 게 아니니까 Parameter 가 아니라 buffer
        self.register_buffer("alpha", torch.tensor(float(alpha), device=ptu.device))

        # 목줄 자동 조절 (start_auto_alpha 를 불러야 켜짐. offline 에선 안 씀)
        self.auto_alpha = False
        self.eps = None
        self.alpha_lr = None
        self.alpha_min = None
        self.alpha_max = None

        # 뽑아둔 청크에서 아직 안 쓴 행동들
        self.action_queue = []

    def reset(self):
        """
        에피소드가 새로 시작하면 남은 청크를 버림. 이전 에피소드 상태를 보고 뽑은 행동이니까
        """
        self.action_queue = []

    def get_action(self, observation: np.ndarray):
        """
        평가랑 online 수집 둘 다 이걸 씀. env step 마다 불리는데 추론은 h 번에 한 번만 함
        """
        if len(self.action_queue) == 0:
            # 행동만 뽑는 거라 grad 필요 없음
            with torch.no_grad():
                observation = ptu.from_numpy(np.asarray(observation))[None]
                # 노이즈도 청크 크기 [1, |A|*h]
                noise = torch.randn(observation.shape[0], self.action_dim, device=ptu.device)
                chunk = self.onestep_actor(observation, noise)
                chunk = torch.clamp(chunk, -1, 1)
            # [1, |A|*h] → [h, |A|]. 버퍼에서 이어붙일 때 (a_n, a_{n+1}, ...) 순서였으니까
            # 같은 순서로 쪼개면 k 번째 줄이 k 번째로 실행할 행동
            chunk = ptu.to_numpy(chunk)[0].reshape(self.horizon_length, self.env_action_dim)
            self.action_queue = list(chunk)
        return self.action_queue.pop(0)

    @torch.compile
    def get_bc_action(self, observation: torch.Tensor, noise: torch.Tensor):
        """
        선생님(flow BC)이 노이즈에서 출발해 Euler 로 flow_steps 걸음 가서 만든 청크
        fql 이랑 같은 코드고 noise 가 청크 크기일 뿐
        """
        dt = 1 / self.flow_steps
        action = noise
        for i in range(self.flow_steps):
            times = torch.full((*noise.shape[:-1], 1), i * dt, device=noise.device)
            v = self.bc_actor(observation, action, times)
            action = action + dt * v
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
        Update Q(s_n, 청크)
        """
        # 예측 쪽: 지금 상태 s_n 이랑 '데이터에 있던' 청크. q [2, B]
        q = self.critic(observations, actions)

        # 정답지 y = R + g^h * (1 - d) * (타깃 Q 두 개 평균)(s_{n+h}, 학생이 뽑은 다음 청크)
        #   rewards 는 버퍼가 이미 h 개를 할인해서 더해 준 R
        #   next_observations 는 s_{n+h}
        #   그래서 할인도 g 가 아니라 g^h 여야 함. h 스텝 건너뛰었으니까
        #   이걸 g 로 두면 에러는 안 나는데 Q 가 조용히 틀려짐 (h=5 면 0.99 vs 0.951)
        # 보상 h 개를 만든 행동이 바로 critic 입력으로 넣은 그 청크라서 n-step 인데도 off-policy 문제가 없는거
        with torch.no_grad():
            z = torch.randn_like(actions)
            next_actions = torch.clamp(self.onestep_actor(next_observations, z), -1, 1)
            next_q = self.target_critic(next_observations, next_actions).mean(dim=0)
            y = rewards + (self.discount ** self.horizon_length) * (1 - dones) * next_q
        loss = ((q - y) ** 2).mean(dim=-1).sum()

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
        Update the BC actor (선생님). 청크를 통째로 흉내내는 flow matching
        """
        z = torch.randn_like(actions)
        times = torch.rand((*actions.shape[:-1], 1), device=actions.device)
        action_tilde = (1 - times) * z + times * actions
        pred = self.bc_actor(observations, action_tilde, times)

        y = actions - z

        # mean(dim=-1) 이 |A|*h 로 나누는거. h 를 바꿔도 손실 크기가 비슷하게 유지됨
        loss = ((pred - y) ** 2).mean(dim=-1).mean()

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
        Update the one-step actor (학생). 목줄 alpha 가 걸린 곳
        """
        z = torch.randn_like(actions)
        # 선생님 출력은 정답지라 grad 를 끊음. 안 끊으면 선생님이 학생 쪽으로 끌려옴
        with torch.no_grad():
            target_actions = self.get_bc_action(observations, z)
        # 같은 z 를 넣어야 '같은 출발점에서 둘이 얼마나 다른 데로 갔나' 가 됨
        actions_pi = self.onestep_actor(observations, z)

        # 목줄 거리 delta = 학생이랑 선생님 사이 거리 (alpha 안 곱한 것)
        # distill_loss 는 alpha 가 곱해져 있어서 alpha 가 다른 런끼리 비교가 안 되니까 따로 기록
        # clip 안 한 actions_pi 를 씀. clamp 하면 범위 밖에서 grad 가 0 이 돼서 못 돌아옴
        delta = ((actions_pi - target_actions) ** 2).mean(dim=-1).mean()
        distill_loss = self.alpha * delta

        # critic 에 넣을 땐 clip. critic 은 [-1, 1] 안의 행동만 보고 배웠으니까
        # Q 의 grad 는 critic 을 '통과' 해서 actions_pi → 학생으로 흐름. critic 파라미터는 여기서 안 바뀜
        # (step 을 onestep_actor_optimizer 만 하니까)
        actions_pi_clip = torch.clamp(actions_pi, -1, 1)
        q_loss = -self.critic(observations, actions_pi_clip).mean(dim=0).mean()

        # Total loss.
        loss = distill_loss + q_loss

        # Additional metrics for logging.
        with torch.no_grad():
            mse = ((actions_pi_clip - actions) ** 2).mean()

        self.onestep_actor_optimizer.zero_grad()
        loss.backward()
        self.onestep_actor_optimizer.step()

        return {
            "total_loss": loss,
            "distill_loss": distill_loss,
            "q_loss": q_loss,
            "mse": mse,
            "delta": delta,
        }

    def set_alpha(self, alpha: float):
        """
        목줄 세기를 밖에서 바꿈 (online 들어갈 때 한 번 낮추는 갈래 B)
        """
        # self.alpha = ... 로 새 텐서를 넣는 게 아니라 값만 덮어씀. buffer 그대로 유지
        self.alpha.fill_(float(alpha))

    @torch.no_grad()
    def measure_delta(self, observations: torch.Tensor) -> float:
        """
        업데이트 없이 목줄 거리만 잼. 사전학습 끝난 시점의 delta 를 알아야 eps 를 정할 수 있어서
        """
        z = torch.randn(observations.shape[0], self.action_dim, device=observations.device)
        target_actions = self.get_bc_action(observations, z)
        actions_pi = self.onestep_actor(observations, z)
        return ((actions_pi - target_actions) ** 2).mean(dim=-1).mean().item()

    def start_auto_alpha(self, eps: float, alpha_lr: float, alpha_min: float, alpha_max: float):
        """
        목줄 자동 조절을 켬 (갈래 C, D). eps = 목줄 길이(delta 가 머물렀으면 하는 값)
        """
        self.auto_alpha = True
        self.eps = eps
        self.alpha_lr = alpha_lr
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max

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

        # 이번 스텝 손실에 실제로 곱해진 alpha 를 기록해야 distill_loss / alpha = delta 가 맞음
        # 아래에서 alpha 를 움직이면 그건 다음 스텝부터 쓰이는 값이니까 움직이기 전에 꺼내둠
        alpha_used = self.alpha.item()

        if self.auto_alpha:
            # alpha <- clip(alpha + lr * (delta - eps), min, max)
            #   delta > eps : 학생이 정해둔 길이보다 멀리 나감 → alpha 올려서 더 당김
            #   delta < eps : 아직 여유 있음 → alpha 내려서 Q 쪽으로 더 가게 풀어줌
            # SAC+BC 의 beta 가 목표 엔트로피에 맞춰 움직이는 거랑 같은 구조인거 (dual gradient descent)
            # delta 는 방금 학생 업데이트에 쓴 그 batch 에서 잰 값. alpha 쪽으로 grad 가 흐를 일이 없게 detach
            delta = metrics_onestep_actor["delta"].detach()
            new_alpha = self.alpha + self.alpha_lr * (delta - self.eps)
            # 0 아래로 가면 목줄이 미는 힘이 돼버리고, 위로 폭주하면 Q 를 아예 안 봄
            self.alpha.copy_(torch.clamp(new_alpha, self.alpha_min, self.alpha_max))

        metrics = {
            **{f"critic/{k}": v.item() for k, v in metrics_q.items()},
            **{f"bc_actor/{k}": v.item() for k, v in metrics_bc_actor.items()},
            **{f"onestep_actor/{k}": v.item() for k, v in metrics_onestep_actor.items()},
            "leash/alpha": alpha_used,
        }

        self.update_target_critic()

        return metrics

    def update_target_critic(self) -> None:
        for target_parm, parm in zip(self.target_critic.parameters(), self.critic.parameters()):
            target_parm.data.copy_(target_parm.data * (1 - self.target_update_rate) + parm.data * self.target_update_rate)
