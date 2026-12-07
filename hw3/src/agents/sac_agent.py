from typing import Callable, Optional, Sequence, Tuple
import copy

import torch
from torch import nn
import numpy as np

from infrastructure import pytorch_util as ptu


class SoftActorCritic(nn.Module):
    def __init__(
        self,
        observation_shape: Sequence[int],
        action_dim: int,
        make_actor: Callable[[Tuple[int, ...], int], nn.Module],
        make_actor_optimizer: Callable[[torch.nn.ParameterList], torch.optim.Optimizer],
        make_actor_schedule: Callable[
            [torch.optim.Optimizer], torch.optim.lr_scheduler._LRScheduler
        ],
        make_critic: Callable[[Tuple[int, ...], int], nn.Module],
        make_critic_optimizer: Callable[
            [torch.nn.ParameterList], torch.optim.Optimizer
        ],
        make_critic_schedule: Callable[
            [torch.optim.Optimizer], torch.optim.lr_scheduler._LRScheduler
        ],
        discount: float,
        target_update_period: Optional[int] = None,
        soft_target_update_rate: Optional[float] = None,
        # Actor-critic configuration
        num_critic_updates: int = 1,
        # Settings for multiple critics
        num_critic_networks: int = 1,
        target_critic_backup_type: str = "mean",  # One of "min" or "mean"
        # Soft actor-critic
        use_entropy_bonus: bool = False,
        temperature: float = 0.0,
        backup_entropy: bool = True,
        # Automatic temperature tuning (Section 3.5)
        auto_tune_temperature: bool = False,
        alpha_learning_rate: float = 3e-4,
    ):
        super().__init__()

        assert target_critic_backup_type in [
            "min",
            "mean",
        ], f"{target_critic_backup_type} is not a valid target critic backup type"

        assert (
            target_update_period is not None or soft_target_update_rate is not None
        ), "Must specify either target_update_period or soft_target_update_rate"

        self.actor = make_actor(observation_shape, action_dim)
        self.actor_optimizer = make_actor_optimizer(self.actor.parameters())
        self.actor_lr_scheduler = make_actor_schedule(self.actor_optimizer)

        self.critics = nn.ModuleList(
            [
                make_critic(observation_shape, action_dim)
                for _ in range(num_critic_networks)
            ]
        )

        self.critic_optimizer = make_critic_optimizer(self.critics.parameters())
        self.critic_lr_scheduler = make_critic_schedule(self.critic_optimizer)
        self.target_critics = nn.ModuleList(
            [
                make_critic(observation_shape, action_dim)
                for _ in range(num_critic_networks)
            ]
        )

        self.observation_shape = observation_shape
        self.action_dim = action_dim
        self.discount = discount
        self.target_update_period = target_update_period
        self.target_critic_backup_type = target_critic_backup_type
        self.num_critic_networks = num_critic_networks
        self.use_entropy_bonus = use_entropy_bonus
        self.temperature = temperature
        self.num_critic_updates = num_critic_updates
        self.soft_target_update_rate = soft_target_update_rate
        self.backup_entropy = backup_entropy

        # Automatic temperature tuning (Section 3.5)
        self.auto_tune_temperature = auto_tune_temperature
        if self.auto_tune_temperature:
            # TODO(Section 3.5): Initialize log_alpha, alpha_optimizer, and target_entropy
            # Hint: Initialize log_alpha to log(temperature) so alpha starts at the given temperature
            self.log_alpha = torch.tensor(np.log(self.temperature), requires_grad=True, device=ptu.device)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_learning_rate)
            self.target_entropy = -self.action_dim
            # ENDTODO

        self.critic_loss = nn.MSELoss()

        self.update_target_critic()

    def get_temperature(self) -> float:
        """
        Get the current temperature value (either fixed or learned).
        """
        if self.auto_tune_temperature:
            # TODO(Section 3.5): Return the current learned temperature
            # skip here until we implement the temperature tuning
            return torch.exp(self.log_alpha).detach().item()
            # ENDTODO
        else:
            return self.temperature

    def get_action(self, observation: np.ndarray) -> np.ndarray:
        """
        Compute the action for a given observation.
        """
        with torch.no_grad():
            observation = ptu.from_numpy(observation)[None]

            action_distribution: torch.distributions.Distribution = self.actor(observation)
            action: torch.Tensor = action_distribution.sample()

            assert action.shape == (1, self.action_dim), action.shape
            return ptu.to_numpy(action).squeeze(0)

    def critic(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Compute the (ensembled) Q-values for the given state-action pair.
        """
        return torch.stack([critic(obs, action) for critic in self.critics], dim=0)

    def target_critic(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Compute the (ensembled) target Q-values for the given state-action pair.
        """
        return torch.stack(
            [critic(obs, action) for critic in self.target_critics], dim=0
        )

    def q_backup_strategy(self, next_qs: torch.Tensor) -> torch.Tensor:
        """
        Handle Q-values from multiple different target critic networks to produce target values.

        For example:
         - for "mean", we average the Q-values across critics (single-Q baseline).
         - for "min", we take the minimum of the two critics' predictions (clipped double-Q).

        Parameters:
            next_qs (torch.Tensor): Q-values of shape (num_critics, batch_size).
                Leading dimension corresponds to target values FROM the different critics.
        Returns:
            torch.Tensor: Target values of shape (num_critics, batch_size).
                Leading dimension corresponds to target values FOR the different critics.
        """

        assert (
            next_qs.ndim == 2
        ), f"next_qs should have shape (num_critics, batch_size) but got {next_qs.shape}"
        num_critic_networks, batch_size = next_qs.shape
        assert num_critic_networks == self.num_critic_networks

        # TODO(Section 3.6): Implement the "min" backup strategy (clipped double-Q).
        if self.target_critic_backup_type == "mean":
            next_qs = next_qs.mean(dim=0)
        elif self.target_critic_backup_type == "min":
            # critic 2개가 같은 (s', a') 보고 낸 값 중에 작은거 = 부풀린 쪽 잘라내는거 (clipped)
            #
            # hopper singleq vs clipq 결과로 진짜 부풀었나 손계산 해봄 (학습 400k 이후 평균)
            #   c = 보상/step + β*H  (critic target 에 들어가는거 그대로)
            #   hopper 는 넘어지면 끝나니까 치타처럼 c/(1-γ) 무한합 하면 안되고
            #   판 길이 L 이면 남은 step k 마다 c*(1-γ^k)/(1-γ), 이걸 판 안 모든 상태로 평균냄
            #   clipq  : 3.67 + 0.1*(-1.32) = 3.54, L=314 -> 손계산 243 vs 로그 Q 249 (거의 맞음)
            #   singleq: 3.38 + 0.1*(-2.20) = 3.16, L=234 -> 손계산 193 vs 로그 Q 279 (279/193 = 약 1.45)
            # 왜 45% 부풀었냐
            #   singleq 가 실제로 덜 벌고(3.38<3.67) 더 빨리 넘어지는데(234<314) Q 는 더 높음(279>249)
            #   critic 이 정확하면 못하는 쪽 Q 가 더 낮아야 정상인데 반대니까 이건 부풀린거
            #   clipq 는 같은 계산으로 2% 정도만 차이 -> min 이 부풀림 잘라낸거지
            #   (버퍼에 옛날 상태 섞여있고 보상 step 마다 일정하다 가정한거라 대충이긴 한데 6 vs 86 차이라 결론은 확실)
            # 천장 얘기
            #   singleq: 부풀린 Q 쪽 행동으로 actor 가 몰려가서 좁게 고정(H -2.2) -> 실제론 별로라 일찍 넘어짐
            #            근데 critic 은 계속 좋다고 하니까 딴거 찾을 이유가 없음 -> train 상위5% 1051 에서 막힘
            #   clipq  : Q 가 실제랑 맞으니까 가짜 좋은 행동에 안 끌려감 + 덜 좁혀서(H -1.3) 이것저것 해봄
            #            해보다 진짜 좋은 행동 걸리면 critic 이 그걸 제대로 높게 쳐줌 -> 그쪽으로 감
            #            그래서 위로 튀는 판(상위5% 1530, eval 최고 2004)이 나오고 그게 다음 학습으로 이어짐
            next_qs = next_qs.min(dim=0).values
        else:
            raise ValueError(
                f"Invalid critic backup strategy {self.target_critic_backup_type}"
            )
        # ENDTODO

        # If our backup strategy removed a dimension, add it back in explicitly
        # (assume the target for each critic will be the same)
        if next_qs.shape == (batch_size,):
            next_qs = next_qs[None].expand((self.num_critic_networks, batch_size)).contiguous()

        assert next_qs.shape == (
            self.num_critic_networks,
            batch_size,
        ), next_qs.shape
        return next_qs

    def update_critic(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
    ):
        """
        Update the critic networks by computing target values and minimizing Bellman error.
        """
        (batch_size,) = reward.shape

        # Compute target values
        with torch.no_grad():
            # TODO(Section 3.2): Sample from the actor and compute next Q-values
            next_action_distribution = self.actor(next_obs)
            next_action = next_action_distribution.sample()
            # 지금 학습 no grad 고 s' 일대 a 했을대 값 궁금한거지..?
            next_qs = self.target_critic(obs=next_obs, action=next_action)
            # ENDTODO

            if self.use_entropy_bonus and self.backup_entropy:
                # TODO(Section 3.3): Add entropy bonus to the target values for SAC
                next_action_entropy = self.entropy(next_action_distribution)
                # Hint: next_qs = ...
                next_qs += next_action_entropy * self.get_temperature()
                # ENDTODO

            # Handle Q-values from multiple different target critic networks (if necessary)
            next_qs = self.q_backup_strategy(next_qs)

            assert next_qs.shape == (
                self.num_critic_networks,
                batch_size,
            ), next_qs.shape

            # TODO(Section 3.2): Compute the target Q-value
            target_values = reward + (1-done.float())*self.discount*next_qs
            # ENDTODO
            assert target_values.shape == (
                self.num_critic_networks,
                batch_size,
            ), target_values.shape

        # TODO(Section 3.2): Update the critic
        # Predict Q-values
        q_values = self.critic(obs, action)
        assert q_values.shape == (self.num_critic_networks, batch_size), q_values.shape

        # Compute loss
        loss = self.critic_loss(q_values, target_values)
        # ENDTODO

        self.critic_optimizer.zero_grad()
        loss.backward()
        self.critic_optimizer.step()

        return {
            "critic_loss": loss.item(),
            "q_values": q_values.mean().item(),
            "target_values": target_values.mean().item(),
        }

    def entropy(self, action_distribution: torch.distributions.Distribution):
        """
        Compute the (approximate) entropy of the action distribution for each batch element.
        """

        # TODO(Section 3.3): Compute the entropy of the action distribution.
        # Note: Think about whether to use .rsample() or .sample() here...
        action = action_distribution.rsample()
        return -action_distribution.log_prob(action)
        # ENDTODO

    def actor_loss_reparametrize(self, obs: torch.Tensor):
        batch_size = obs.shape[0]

        # Sample from the actor
        action_distribution: torch.distributions.Distribution = self.actor(obs)

        # TODO(Section 3.4): Sample actions using reparameterization (replace the placeholder below)
        # Note: Think about whether to use .rsample() or .sample() here, and why...
        # action = torch.zeros(batch_size, self.action_dim, device=obs.device) # replace this with the correct action
        action = action_distribution.rsample()
        assert action.shape == (batch_size, self.action_dim), action.shape
        # ENDTODO

        # TODO(Section 3.4): Compute Q-values for the sampled state-action pair (replace the placeholder below)
        # q_values = torch.zeros(self.num_critic_networks, batch_size, device=obs.device) # replace this with the correct q_values
        q_values = self.critic(obs, action)
        assert q_values.shape == (self.num_critic_networks, batch_size), q_values.shape
        # ENDTODO

        # Compute log probabilities for alpha update (Section 3.5)
        log_prob = action_distribution.log_prob(action)

        # TODO(Section 3.4): Compute the actor loss (replace the placeholder below)
        # loss = torch.tensor(0.0, device=obs.device) # replace this with the correct loss
        loss = -q_values.mean()
        # ENDTODO

        return loss, torch.mean(self.entropy(action_distribution)), log_prob

    def update_actor(self, obs: torch.Tensor):
        """
        Update the actor by one gradient step using reparameterization.
        """
        loss, entropy, log_prob = self.actor_loss_reparametrize(obs)

        # TODO(Section 3.3): Add the entropy bonus to the actor loss: loss -= [your entropy bonus here]
        loss -= entropy * self.get_temperature()
        # ENDTODO

        self.actor_optimizer.zero_grad()
        loss.backward()
        self.actor_optimizer.step()

        return {
            "actor_loss": loss.item(),
            "entropy": entropy.item(),
            "log_prob": log_prob.detach(),  # Detach for alpha update
        }

    def update_alpha(self, log_prob: torch.Tensor):
        """
        Update temperature parameter using dual gradient descent (Section 3.5).

        The goal is to maintain a minimum entropy level (target_entropy).
        If current entropy is below target, alpha should increase to encourage exploration.
        If current entropy is above target, alpha should decrease.

        Args:
            log_prob: Log probability of actions from current policy, shape (batch_size,)
                     Should be detached from actor gradients.

        Returns:
            dict: Dictionary with alpha and alpha_loss for logging
        """
        if not self.auto_tune_temperature:
            return {}

        # TODO(Section 3.5): Implement dual gradient descent for temperature tuning
        # 베타 값인데 동시에 log_alpha 랑 기울기 공유? grad=True..?
        alpha = torch.exp(self.log_alpha)
        alpha_loss = (alpha * (-log_prob - self.target_entropy)).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        return {
            "alpha": alpha.item(),
            "alpha_loss": alpha_loss.item(),
        }
        # ENDTODO

    def update_target_critic(self):
        self.soft_update_target_critic(1.0)

    def soft_update_target_critic(self, tau):
        for target_critic, critic in zip(self.target_critics, self.critics):
            for target_param, param in zip(
                target_critic.parameters(), critic.parameters()
            ):
                target_param.data.copy_(
                    target_param.data * (1.0 - tau) + param.data * tau
                )

    def update(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
        step: int,
    ):
        """
        Update the actor and critic networks.
        """

        critic_infos = []
        # TODO(Section 3.2): Update the critic for num_critic_updates steps
        for _ in range(self.num_critic_updates):
            info = self.update_critic(observations, actions, rewards, next_observations, dones)
            critic_infos.append(info)
        # ENDTODO

        # TODO(Section 3.3): Enable the actor update (once you have implemented entropy)
        actor_info = self.update_actor(observations)
        # ENDTODO

        # Update alpha (temperature) using dual gradient descent (Section 3.5)
        if self.auto_tune_temperature:
            alpha_info = self.update_alpha(actor_info["log_prob"])
        else:
            alpha_info = {}

        # TODO(Section 3.2): Perform either hard or soft target updates.
        # Relevant variables:
        #  - step
        #  - self.target_update_period (None when using soft updates)
        #  - self.soft_target_update_rate (None when using hard updates)
        # 지금 soft actor critic 하는거니까 위에서 저 period 를 보면 즉 매번 조금씩 안 따라가면 soft 하게 안하고 hard 하게 하는거네?
        if self.target_update_period is not None:
            # Hard?
            if step % self.target_update_period == 0:
                self.update_target_critic()
        else:
            # Soft?
            self.soft_update_target_critic(self.soft_target_update_rate)
        # ENDTODO

        # Average the critic info over all of the steps
        critic_info = {
            k: np.mean([info[k] for info in critic_infos]) for k in critic_infos[0]
        }

        # Deal with LR scheduling
        self.actor_lr_scheduler.step()
        self.critic_lr_scheduler.step()

        # Remove log_prob from actor_info before returning (only needed for alpha update)
        if "log_prob" in actor_info:
            del actor_info["log_prob"]

        result = {
            **actor_info,
            **critic_info,
            **alpha_info,
            "actor_lr": self.actor_lr_scheduler.get_last_lr()[0],
            "critic_lr": self.critic_lr_scheduler.get_last_lr()[0],
        }

        # Always log temperature (whether fixed or learned)
        result["temperature"] = self.get_temperature()

        return result
