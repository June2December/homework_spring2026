from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional, Tuple

import torch


@dataclass
class RolloutBatch:
    input_ids: torch.Tensor          # [N, L]
    attention_mask: torch.Tensor     # [N, L]
    completion_mask: torch.Tensor    # [N, L-1] float
    old_logprobs: torch.Tensor       # [N, L-1]
    ref_logprobs: torch.Tensor       # [N, L-1]
    rewards: torch.Tensor            # [N]
    advantages: torch.Tensor         # [N]

    # Optional debug
    task_names: Optional[list] = None
    completion_texts: Optional[list] = None

    def to(self, device: torch.device) -> "RolloutBatch":
        return RolloutBatch(
            input_ids=self.input_ids.to(device, non_blocking=True),
            attention_mask=self.attention_mask.to(device, non_blocking=True),
            completion_mask=self.completion_mask.to(device, non_blocking=True),
            old_logprobs=self.old_logprobs.to(device, non_blocking=True),
            ref_logprobs=self.ref_logprobs.to(device, non_blocking=True),
            rewards=self.rewards.to(device, non_blocking=True),
            advantages=self.advantages.to(device, non_blocking=True),
            task_names=self.task_names,
            completion_texts=self.completion_texts,
        )


def iter_minibatches(
    batch: RolloutBatch,
    minibatch_size: int,
    shuffle: bool = True,
    generator: Optional[torch.Generator] = None,
    device: Optional[torch.device] = None,
) -> Iterator[RolloutBatch]:
    # TODO(student): yield RolloutBatch minibatches of size minibatch_size.
    # Requirements:
    # - Let N = batch.input_ids.shape[0] be the number of sampled completions.
    # - If shuffle=True, permute indices with torch.randperm using the provided generator.
    # - Otherwise iterate in the original order 0, 1, ..., N-1.
    # - Slice ALL tensor fields consistently with the same minibatch indices.
    # - Keep task_names / completion_texts aligned with the same indices when present.
    # - If device is not None, move the minibatch to that device before yielding.
    
    # N = 답변 개수 (batch_size * group_size, 예: 8*6 = 48)
    # batch 는 dataclass 라 batch.shape 은 없음 -> 안에 든 텐서 하나의 첫 차원으로 구함
    N = batch.input_ids.shape[0]
    src_device = batch.input_ids.device

    # 1) 순서 먼저 정하고 2) 그 순서를 minibatch_size 씩 끊음
    #    (끊은 다음에 섞으면 묶음 안에서만 섞여서 묶음 구성이 매번 똑같아짐)
    if shuffle:
        # 0..N-1 을 무작위로 섞은 번호 [N]. generator 는 seed 고정용 난수 발생기라 그대로 넘김
        idx = torch.randperm(N, generator=generator, device=src_device)
    else:
        idx = torch.arange(N, device=src_device)  # [N] = 0, 1, ..., N-1

    for start in range(0, N, minibatch_size):
        # 이번 묶음에 들어갈 답변 번호들 [minibatch_size] (마지막 묶음은 더 짧을 수 있음)
        mb_idx = idx[start : start + minibatch_size]
        mb_list = mb_idx.tolist()  # 파이썬 리스트 필드 뽑을 때 쓸 정수 리스트

        # 모든 필드를 "같은 번호" 로 뽑아야 답변 i 의 토큰/보상/advantage 가 한 묶음에 같이 있음
        mb = RolloutBatch(
            input_ids=batch.input_ids[mb_idx],              # [N, L]   -> [mb, L]
            attention_mask=batch.attention_mask[mb_idx],    # [N, L]   -> [mb, L]
            completion_mask=batch.completion_mask[mb_idx],  # [N, L-1] -> [mb, L-1]
            old_logprobs=batch.old_logprobs[mb_idx],        # [N, L-1] -> [mb, L-1]
            ref_logprobs=batch.ref_logprobs[mb_idx],        # [N, L-1] -> [mb, L-1]
            rewards=batch.rewards[mb_idx],                  # [N]      -> [mb]
            advantages=batch.advantages[mb_idx],            # [N]      -> [mb]
            # 리스트는 텐서 번호로 못 뽑아서 하나씩 꺼냄. 없으면(None) 그대로 None
            task_names=[batch.task_names[i] for i in mb_list] if batch.task_names is not None else None,
            completion_texts=[batch.completion_texts[i] for i in mb_list]
            if batch.completion_texts is not None
            else None,
        )

        # rollout 이 CPU 에 있어도 학습은 모델이 있는 device 에서 해야 함
        if device is not None:
            mb = mb.to(device)

        # return 이 아니라 yield: 묶음 하나 내주고 멈췄다가, for 문이 다음 걸 달라 하면 이어서 돎
        yield mb
