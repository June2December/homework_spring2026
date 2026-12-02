"""Model definitions for Push-T imitation policies."""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from torch import nn


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        """Compute training loss for a batch."""

    @abc.abstractmethod
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,  # only applicable for flow policy
    ) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""


class MSEPolicy(BasePolicy):
    """Predicts action chunks with an MSE loss."""

    ### TODO: IMPLEMENT MSEPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        # self.model = nn.Sequential(
        #     nn.Linear(state_dim, hidden_dims[0]),
        #     nn.ReLU(),
        #     nn.Linear(hidden_dims[0], hidden_dims[1]),
        #     nn.ReLU(),
        #     nn.Linear(hidden_dims[1], hidden_dims[2]),
        #     nn.ReLU(),
        #     nn.Linear(hidden_dims[2], chunk_size * action_dim),
        #     nn.Unflatten(1, (chunk_size, action_dim)),
        #     # 이제 chunk 사이즈만큼 뭘 해야 하는데 우짜지 linear 만 다루다가 늘릴 생각하니까 그냥 뭐 어쩌지..
        # )
        layers: list[nn.Module] = []
        in_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, chunk_size * action_dim))
        layers.append(nn.Unflatten(1, (chunk_size, action_dim)))
        self.model = nn.Sequential(*layers)

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        # state: (batch_size, state_dim)
        # pred / action_chunk: (batch_size, chunk_size, action_dim)
        pred = self.model(state)
        loss = nn.MSELoss()(pred, action_chunk)
        return loss

    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        return self.model(state)


class FlowMatchingPolicy(BasePolicy):
    """Predicts action chunks with a flow matching loss."""

    ### TODO: IMPLEMENT FlowMatchingPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        # 
        in_dim = state_dim + chunk_size * action_dim + 1
        layers : list[nn.Module] = []
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, chunk_size * action_dim))
        layers.append(nn.Unflatten(1, (chunk_size, action_dim)))
        self.model = nn.Sequential(*layers)
    
    def concat_input(
        self,
        state:torch.Tensor,
        action_chunk:torch.Tensor,
        time:torch.Tensor,
    ) -> torch.Tensor:
        state = state.flatten(1)
        action_chunk = action_chunk.flatten(1)
        time = time.flatten(1)
        return torch.cat([state, action_chunk, time], dim=1)
        
    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        # 1. 노이즈를 랜덤 만들고
        # 2. 시간도 사실상 랜덤으로 뽑아서
        # 3. 정답과 노이즈 사이를 선형 보간해서 약간 이상한 action_chunk 만들고?
        # 4. 속도 velocity 따로 구해놓고
        # 5. 속도를 학습 시켜서 정답인 속도랑 비교하자?
        noise = torch.randn_like(action_chunk)
        # time = torch.randn(0, 1)
        time = torch.rand(
            action_chunk.shape[0], 1, 1,
            device=action_chunk.device,
            dtype=action_chunk.dtype,
        )
        # interpolated_action_chunk = action_chunk * (1-time) + noise * time
        interpolated_action_chunk = (1 - time) * noise + time * action_chunk
        # velocity = (interpolated_action_chunk - action_chunk) / time
        velocity = action_chunk - noise
        velocity_pred = self.model(self.concat_input(state, interpolated_action_chunk, time))
        loss = nn.MSELoss()(velocity, velocity_pred)
        return loss

    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        # self.model이 내는 것은 속도 v이고, 환경이 원하는 것은 행동 x다.
        # 학습 때 연습한 경로가 노이즈(t=0) → 정답 chunk(t=1)이므로
        # 실행도 노이즈에서 시작해 dt씩 걸어서 x를 만든다.
        # state는 출발점이 아니라, 매 스텝 concat에 넣는 조건이다.

        batch_size = state.shape[0]

        # 1. 노이즈로 x 시작. 모양 (B, chunk_size, action_dim), device는 state와 같게
        x = torch.randn(
            batch_size,
            self.chunk_size,
            self.action_dim,
            device=state.device,
            dtype=state.dtype,
        )
        # 2. t를 0→1로 나누는 간격
        dt = 1 / num_steps

        for i in range(num_steps):
            # 3. 지금 시각 t. 값만 i*dt, 모양은 concat/브로드캐스트용 (B, 1, 1)
            t = torch.full(
                (batch_size, 1, 1),
                i * dt,
                device=state.device,
                dtype=state.dtype,
            )
            # 4. 속도 v = model(state, 지금 x, t)
            v = self.model(self.concat_input(state, x, t))
            # 5. 오일러 한 칸: x ← x + dt * v
            x += dt * v

        # 6. 다 걸어간 x가 action chunk
        return x


PolicyType: TypeAlias = Literal["mse", "flow"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int,
    hidden_dims: tuple[int, ...] = (128, 128),
) -> BasePolicy:
    if policy_type == "mse":
        return MSEPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    if policy_type == "flow":
        return FlowMatchingPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
