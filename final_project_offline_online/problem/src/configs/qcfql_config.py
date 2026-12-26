from typing import Optional, Tuple

import gymnasium
import numpy as np
import ogbench
import torch
import torch.nn as nn

import infrastructure.pytorch_util as ptu
from infrastructure.replay_buffer import ChunkReplayBuffer
from infrastructure.utils import EpisodeMonitor
from networks.rl_networks import Policy, EnsembleCritic, DeterministicPolicy, VectorFieldPolicy



def qcfql_config(
    env_name: str,
    exp_name: Optional[str] = None,
    hidden_size: int = 512,
    num_layers: int = 4,
    learning_rate: float = 3e-4,
    discount: float = 0.99,
    target_update_rate: float = 0.005,
    flow_steps: int = 10,
    alpha: float = 1.0,
    horizon_length: int = 5,
    total_steps: int = 1000000,
    batch_size: int = 256,
    **kwargs,
):
    def make_bc_actor(observation_shape: Tuple[int, ...], action_dim: int) -> nn.Module:
        return VectorFieldPolicy(
            ac_dim=action_dim,
            ob_dim=int(np.prod(observation_shape)),
            n_layers=num_layers,
            layer_size=hidden_size,
        )

    def make_onestep_actor(observation_shape: Tuple[int, ...], action_dim: int) -> nn.Module:
        return VectorFieldPolicy(
            ac_dim=action_dim,
            ob_dim=int(np.prod(observation_shape)),
            n_layers=num_layers,
            layer_size=hidden_size,
        )

    def make_critic(observation_shape: Tuple[int, ...], action_dim: int) -> nn.Module:
        return EnsembleCritic(
            ob_dim=int(np.prod(observation_shape)),
            ac_dim=action_dim,
            n_layers=num_layers,
            size=hidden_size,
            n_ensembles=2,
        )

    def make_optimizer(params: torch.nn.ParameterList) -> torch.optim.Optimizer:
        return torch.optim.Adam(params, lr=learning_rate)

    def make_env_and_dataset() -> Tuple[gymnasium.Env, ChunkReplayBuffer]:
        env, train_dataset, _ = ogbench.make_env_and_datasets(env_name)
        env = EpisodeMonitor(env, filter_regexes=['.*privileged.*', '.*proprio.*'])
        # fql_config 랑 다른 곳은 버퍼 종류뿐. sample 하면 h 칸씩 묶여서 나옴
        # 보상 할인 합을 버퍼가 계산하니까 discount 도 같이 넘겨야 함 (agent 랑 같은 값이어야 y 가 맞음)
        dataset = ChunkReplayBuffer(
            capacity=len(train_dataset['observations']),
            horizon=horizon_length,
            discount=discount,
        )
        dataset.size = len(train_dataset['observations'])
        dataset.observations = train_dataset['observations']
        dataset.next_observations = train_dataset['next_observations']
        dataset.actions = train_dataset['actions']
        dataset.rewards = train_dataset['rewards']
        dataset.dones = 1 - train_dataset['masks']
        # 궤적 경계. cube 는 1000 칸마다 1 (999, 1999, ...). 청크가 여길 넘어가면 안 됨
        dataset.terminals = train_dataset['terminals']

        return env, dataset

    log_string = f"{exp_name or 'qcfql'}_{env_name}"

    config = {
        "agent_kwargs": {
            "make_bc_actor": make_bc_actor,
            "make_bc_actor_optimizer": make_optimizer,
            "make_onestep_actor": make_onestep_actor,
            "make_onestep_actor_optimizer": make_optimizer,
            "make_critic": make_critic,
            "make_critic_optimizer": make_optimizer,

            "discount": discount,
            "target_update_rate": target_update_rate,
            "flow_steps": flow_steps,
            "alpha": alpha,
            "horizon_length": horizon_length,
        },
        "agent": "qcfql",
        "log_name": log_string,
        "make_env_and_dataset": make_env_and_dataset,
        "total_steps": total_steps,
        "env_name": env_name,
        "batch_size": batch_size,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "learning_rate": learning_rate,
        "horizon_length": horizon_length,
        **kwargs,
    }

    return config
