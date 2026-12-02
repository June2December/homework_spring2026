"""Train and evaluate a Push-T imitation policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro
import wandb
from torch.utils.data import DataLoader

from hw1_imitation.data import (
    Normalizer,
    PushtChunkDataset,
    download_pusht,
    load_pusht_zarr,
)
from hw1_imitation.model import build_policy, PolicyType
from hw1_imitation.evaluation import Logger, evaluate_policy
import matplotlib.pyplot as plt

LOGDIR_PREFIX = "exp"


@dataclass
class TrainConfig:
    # The path to download the Push-T dataset to.
    data_dir: Path = Path("data")

    # The policy type -- either MSE or flow.
    policy_type: PolicyType = "mse"
    # The number of denoising steps to use for the flow policy (has no effect for the MSE policy).
    flow_num_steps: int = 10
    # The action chunk size.
    chunk_size: int = 8

    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 0.0
    hidden_dims: tuple[int, ...] = (256, 256, 256)
    # The number of epochs to train for.
    num_epochs: int = 400
    # How often to run evaluation, measured in training steps.
    eval_interval: int = 10_000
    num_video_episodes: int = 5
    video_size: tuple[int, int] = (256, 256)
    # How often to log training metrics, measured in training steps.
    log_interval: int = 100
    # Random seed.
    seed: int = 42
    # WandB project name.
    wandb_project: str = "hw1-imitation"
    # Experiment name suffix for logging and WandB.
    exp_name: str | None = None


def parse_train_config(
    args: list[str] | None = None,
    *,
    defaults: TrainConfig | None = None,
    description: str = "Train a Push-T MLP policy.",
) -> TrainConfig:
    defaults = defaults or TrainConfig()
    return tyro.cli(
        TrainConfig,
        args=args,
        default=defaults,
        description=description,
    )


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def config_to_dict(config: TrainConfig) -> dict[str, Any]:
    data = asdict(config)
    for key, value in data.items():
        if isinstance(value, Path):
            data[key] = str(value)
    return data


def run_training(config: TrainConfig) -> None:
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    zarr_path = download_pusht(config.data_dir)
    states, actions, episode_ends = load_pusht_zarr(zarr_path)
    normalizer = Normalizer.from_data(states, actions)

    dataset = PushtChunkDataset(
        states,
        actions,
        episode_ends,
        chunk_size=config.chunk_size,
        normalizer=normalizer,
    )

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
    )

    model = build_policy(
        config.policy_type,
        state_dim=states.shape[1],
        action_dim=actions.shape[1],
        chunk_size=config.chunk_size,
        hidden_dims=config.hidden_dims,
    ).to(device)

    exp_name = f"seed_{config.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if config.exp_name is not None:
        exp_name += f"_{config.exp_name}"
    log_dir = Path(LOGDIR_PREFIX) / exp_name
    wandb.init(
        project=config.wandb_project, config=config_to_dict(config), name=exp_name
    )
    logger = Logger(log_dir)

    ### TODO: PUT YOUR MAIN TRAINING LOOP HERE ###
    # dataset / loader / model / wandb / logger / normalizer 는 이미 위에 있고
    # wandb 곡선은 logger.log가 올려 주고 
    # 학습 곡선 figure 로 그려보라고 했으니 리스트 만들어야 하고 
    # DataLoader는 (state, action_chunk) 튜플
    # episode_ends는 데이터셋이 이미 써서 배치에 안 나옴?

    """
    state vs states 헷갈리는 거:
    위에 load_pusht_zarr 이 주는 states 는 데이터 전체 배열

    확인할 때 DataLoader 라이브러리 안으로 들어가지 말고,
    data.py 의 __getitem__ 이 return 하는 것만 보면 됨. (state, action_chunk) 튜플 !!!!!
    """

    """
    log_interval 마다 train/loss, eval_interval 마다 evaluate_policy 가 eval/mean_reward 올림.
    
    evaluate_policy 가 올리는 값이 eval 곡선이라서 리스트 안 넣어도 되나
    """

    train_loss_list = []
    # eval_loss_list = []

    # 1. optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    # 2. 배치 횟수
    step = 0

    for epoch in range(config.num_epochs):
        for batch in loader:
            # 3. 언팩 후 device로
            # state, action_chunk = state.to(device), action_chunk.to(device)
            state, action_chunk = batch
            state = state.to(device)
            action_chunk = action_chunk.to(device)

            # 4. 학습 스텝: zero_grad → loss → backward → optimizer.step
            # loss = model.forward(state, action_chunk)
            # 이 과제 모델은 forward(state, action_chunk) 가 없음.
            # 학습은 compute_loss, 실행은 sample_actions 임.
            # zero_grad 를 backward 앞에만 두면 되긴 하는데, 보통은 순전파 전에 함.
            optimizer.zero_grad()
            loss = model.compute_loss(state, action_chunk)
            loss.backward()
            optimizer.step()

            step += 1

            # 5. log_interval마다 train loss
            if step % config.log_interval == 0:
                # logger.log({"train/loss": ...}, step=step)
                logger.log({"train/loss": loss.item()}, step=step)
                train_loss_list.append(loss.item())

            # 6. eval_interval마다 평가
            if step % config.eval_interval == 0:
                # evaluate_policy(model=..., normalizer=..., ...)
                evaluate_policy(
                    model=model,
                    normalizer=normalizer,
                    device=device,
                    chunk_size=config.chunk_size,
                    video_size=config.video_size,
                    num_video_episodes=config.num_video_episodes,
                    flow_num_steps=config.flow_num_steps,
                    step=step,
                    logger=logger,
                )
                model.train()
                # eval_loss_list.append(loss.item())

    if train_loss_list:
        plt.figure()
        plt.plot(train_loss_list)
        plt.xlabel("log interval")
        plt.ylabel("loss")
        plt.legend(["train loss"])
        plt.savefig(log_dir / "train_loss.png")
        plt.close()

    logger.dump_for_grading()


def main() -> None:
    config = parse_train_config()
    run_training(config)
    # plt.savefig('train_loss.png', legend='train loss', ylabel='loss', xlabel='step')
    # plt.savefig('eval_loss.png', legend='eval loss', ylabel='loss', xlabel='step')
    """
    그리고 여기서 저장하면 log_dir 도 모르고, plot 도 안 한 빈 그림임.
    dump_for_grading 은 이미 wandb 닫아서, 그림은 루프 끝난 뒤 logger.dump 전에 그리는 게 맞음.
    eval 곡선은 evaluate_policy 가 남긴 eval/mean_reward 를 wandb/csv 에서 보면 됨.
    """


if __name__ == "__main__":
    main()
