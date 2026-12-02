import itertools
from torch import nn
from torch.nn import functional as F
import torch.distributions as D
from torch import optim

import numpy as np
import torch
from torch import distributions

from infrastructure import pytorch_util as ptu


class MLPPolicy(nn.Module):
    """Base MLP policy, which can take an observation and output a distribution over actions.

    This class should implement the `forward` and `get_action` methods. The `update` method should be written in the
    subclasses, since the policy update rule differs for different algorithms.
    """

    def __init__(
        self,
        ac_dim: int,
        ob_dim: int,
        discrete: bool,
        n_layers: int,
        layer_size: int,
        learning_rate: float,
    ):
        super().__init__()

        if discrete:
            self.logits_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            parameters = self.logits_net.parameters()
        else:
            self.mean_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            self.logstd = nn.Parameter(
                torch.zeros(ac_dim, dtype=torch.float32, device=ptu.device)
            )
            parameters = itertools.chain([self.logstd], self.mean_net.parameters())

        self.optimizer = optim.Adam(
            parameters,
            learning_rate,
        )

        self.discrete = discrete

    @torch.no_grad()
    def get_action(self, obs: np.ndarray) -> np.ndarray:
        """Takes a single observation (as a numpy array) and returns a single action (as a numpy array)."""
        # TODO: implement get_action
        # forward 호출해서 단순 wrapper 느낌이라는데..?

        # batch_size 가 1이면 (N, ) 형태를 (1, N) 로 해서 혼동하지 않도록
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)
        
        dist = self.forward(ptu.from_numpy(obs))
        
        action = dist.sample() # 행동을 뽑기만 하면 되나
        

        # if self.discrete:
        #     action = torch.argmax(probs, dim=-1)
        # else:
        #     action = dist.sample()

        return ptu.to_numpy(action)[0]

    def forward(self, obs: torch.FloatTensor):
        """
        This function defines the forward pass of the network.  You can return anything you want, but you should be
        able to differentiate through it. For example, you can return a torch.FloatTensor. You can also return more
        flexible objects, such as a `torch.distributions.Distribution` object. It's up to you!
        """
        if self.discrete:
            # TODO: define the forward pass for a policy with a discrete action space.
            action = torch.distributions.Categorical(logits=self.logits_net(obs)) # logits 로 해야 안에서 softmax 를 씌워주고 continuous 의 경우엔 sofrmax 필요 없으니까 그냥 넘기고
        else:
            # TODO: define the forward pass for a policy with a continuous action space.
            # 연속이면 Categorical 이 아니라 Normal 이지
            # 행동 차원 여러개라 Independent 로 묶어야 log_prob 가 (B,) 로 합쳐짐
            action = D.Independent(D.Normal(self.mean_net(obs), torch.exp(self.logstd)), 1)

        return action

    def update(self, obs: np.ndarray, actions: np.ndarray, *args, **kwargs) -> dict:
        """
        Performs one iteration of gradient descent on the provided batch of data. You don't need to implement this
        method in the base class, but you do need to implement it in the subclass.
        """
        raise NotImplementedError


class MLPPolicyPG(MLPPolicy):
    """Policy subclass for the policy gradient algorithm."""

    def update(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        advantages: np.ndarray,
    ) -> dict:
        """Implements the policy gradient actor update."""
        obs = ptu.from_numpy(obs)
        actions = ptu.from_numpy(actions)
        advantages = ptu.from_numpy(advantages)

        # TODO: compute the policy gradient actor loss
        # forward 로 주사위 돌리듯 행동하고 그 렇게 얻은 분포를 확률로 바꾸고 그럼 파이(a|s) 형태고
        # log pi(a|s) * A 평균내면 그게 목적함수지 policy gradient 의
        # 그럼 손실은 -야코비안 이니까
        dist = self.forward(obs)
        if self.discrete:
            actions = actions.long()  # 이산일 때만! 연속에 long 하면 소수점 다 날아감
        log_prob = dist.log_prob(actions)
        loss = -1 * (log_prob * advantages).mean()

        # TODO: perform an optimizer step
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {
            "Actor Loss": loss.item(),
        }
