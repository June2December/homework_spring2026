from infrastructure.utils import *


class ReplayBuffer:
    def __init__(self, capacity=1000000):
        self.max_size = capacity
        self.size = 0
        self.observations = None
        self.actions = None
        self.rewards = None
        self.next_observations = None
        self.dones = None

    def sample(self, batch_size):
        rand_indices = np.random.randint(0, self.size, size=(batch_size,)) % self.max_size
        return {
            "observations": self.observations[rand_indices],
            "actions": self.actions[rand_indices],
            "rewards": self.rewards[rand_indices],
            "next_observations": self.next_observations[rand_indices],
            "dones": self.dones[rand_indices],
        }

    def __len__(self):
        return self.size

    def insert(
        self,
        /,
        observation: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        next_observation: np.ndarray,
        done: np.ndarray,
    ):
        """
        Insert a single transition into the replay buffer.

        Use like:
            replay_buffer.insert(
                observation=observation,
                action=action,
                reward=reward,
                next_observation=next_observation,
                done=done,
            )
        """
        if isinstance(reward, (float, int)):
            reward = np.array(reward)
        if isinstance(done, bool):
            done = np.array(done)
        if isinstance(action, int):
            action = np.array(action, dtype=np.int64)

        if self.observations is None:
            self.observations = np.empty(
                (self.max_size, *observation.shape), dtype=observation.dtype
            )
            self.actions = np.empty((self.max_size, *action.shape), dtype=action.dtype)
            self.rewards = np.empty((self.max_size, *reward.shape), dtype=reward.dtype)
            self.next_observations = np.empty(
                (self.max_size, *next_observation.shape), dtype=next_observation.dtype
            )
            self.dones = np.empty((self.max_size, *done.shape), dtype=done.dtype)

        assert observation.shape == self.observations.shape[1:]
        assert action.shape == self.actions.shape[1:]
        assert reward.shape == ()
        assert next_observation.shape == self.next_observations.shape[1:]
        assert done.shape == ()

        self.observations[self.size % self.max_size] = observation
        self.actions[self.size % self.max_size] = action
        self.rewards[self.size % self.max_size] = reward
        self.next_observations[self.size % self.max_size] = next_observation
        self.dones[self.size % self.max_size] = done

        self.size += 1


class ChunkReplayBuffer(ReplayBuffer):
    """
    연속된 h 칸을 한 묶음(청크)으로 뽑아주는 버퍼. h = 1 이면 위 ReplayBuffer 랑 똑같이 동작
    sample 이 돌려주는 키 이름은 그대로 (observations, actions, rewards, next_observations, dones) 라서
    학습 루프나 agent.update 쪽은 청크인지 몰라도 됨. 뜻만 바뀜
        observations      : s_n
        actions           : a_n ~ a_{n+h-1} 을 한 줄로 이어붙인 것 [B, |A|*h]
        rewards           : 보상 h 개의 할인 합 R = r_n + g*r_{n+1} + ... + g^(h-1)*r_{n+h-1}
        next_observations : s_{n+h} (h 스텝 뒤 상태)
        dones             : 이 h 칸 안에서 성공으로 끝났으면 1
    """

    def __init__(self, capacity=1000000, horizon=1, discount=0.99):
        super().__init__(capacity)
        self.horizon = horizon
        self.discount = discount
        # dones 랑 다른 건가..? dones 는 '성공해서 끝남' 만 1 이고 (configs 에서 1 - masks)
        # terminals 는 궤적이 여기서 끊기면 1. 시간초과로 끊긴 것도 포함
        # 청크가 궤적 두 개에 걸치면 안 되니까 경계를 따로 알고 있어야 함
        self.terminals = None
        # offline 데이터를 미리 채워 넣은 개수. online 데이터 비중 계산할 때 씀
        self.num_offline = 0

    def prefill(self, dataset, num):
        """
        online 시작 전에 offline 데이터 앞에서부터 num 개를 그대로 복사해 넣음 (문서 4.1)
        """
        num = min(num, dataset.size)
        assert self.size == 0 and num <= self.max_size

        # insert 는 한 칸씩이라 100만개면 너무 느림 → 배열을 통째로 만들고 슬라이스로 복사
        # 랜덤으로 num 개 뽑으면 안 되나..? 그럼 이웃한 칸이 서로 다른 궤적이 돼서 청크를 못 만듦
        # 그래서 순서 그대로 앞에서부터. play 데이터는 궤적마다 내용이 제각각이라 앞쪽만 써도 치우치진 않을듯
        def alloc(src):
            arr = np.empty((self.max_size, *src.shape[1:]), dtype=src.dtype)
            arr[:num] = src[:num]
            return arr

        self.observations = alloc(dataset.observations)
        self.actions = alloc(dataset.actions)
        self.rewards = alloc(dataset.rewards)
        self.next_observations = alloc(dataset.next_observations)
        self.dones = alloc(dataset.dones)

        self.terminals = np.zeros((self.max_size,), dtype=np.float32)
        if getattr(dataset, "terminals", None) is not None:
            self.terminals[:num] = dataset.terminals[:num]
        # 채운 것의 마지막 칸 다음부터는 내가 모은 online 데이터라 완전히 다른 궤적
        # 여기를 안 끊어두면 offline 끝이랑 online 처음이 한 청크로 묶일 수 있음
        self.terminals[num - 1] = 1.0

        self.size = num
        self.num_offline = num

    def insert(self, /, observation, action, reward, next_observation, done, terminal):
        # 부모 insert 가 size 를 +1 하니까 그 전에 지금 쓸 칸 번호를 잡아둬야 함
        idx = self.size % self.max_size
        super().insert(
            observation=observation,
            action=action,
            reward=reward,
            next_observation=next_observation,
            done=done,
        )
        if self.terminals is None:
            self.terminals = np.zeros((self.max_size,), dtype=np.float32)
        self.terminals[idx] = terminal

    def online_fraction(self):
        if self.size == 0:
            return 0.0
        return (self.size - self.num_offline) / self.size

    def sample(self, batch_size):
        h = self.horizon
        # 버퍼가 한 바퀴 돌아서 덮어쓰기 시작하면 '이웃한 칸 = 이어진 스텝' 이 깨짐
        # capacity 를 넉넉히 잡아서 애초에 안 돌게 함 (train_offline_online.py 에서)
        assert self.size <= self.max_size

        # 시작 칸 n 을 뽑음. n ~ n+h-1 이 배열 안에 있어야 하니까 범위가 size - h + 1 까지
        idxs = np.random.randint(0, self.size - h + 1, size=(batch_size,))
        steps = np.arange(h)
        while True:
            # win[b] = [n, n+1, ..., n+h-1]. idxs [B] → [B, 1] 로 만들어 steps [h] 랑 더하면 [B, h]
            win = idxs[:, None] + steps
            # 마지막 칸 말고 그 앞 칸에서 궤적이 끊겼으면 그 다음 칸은 다른 궤적인거니까 버림
            # 마지막 칸이 끊기는 건 괜찮음. 그 뒤 칸은 안 쓰니까
            # h = 1 이면 win[:, :-1] 이 빈 칸이라 sum 이 0 → 전부 통과
            bad = self.terminals[win[:, :-1]].sum(axis=1) > 0 if self.terminals is not None else np.zeros(batch_size, dtype=bool)
            if not bad.any():
                break
            idxs[bad] = np.random.randint(0, self.size - h + 1, size=(int(bad.sum()),))

        rewards = self.rewards[win]   # [B, h]
        dones = self.dones[win]       # [B, h]

        # alive[b, k] = k 번째 칸에 도착하기 전까지 안 끝났으면 1
        #   k = 0 이면 무조건 1, k = 1 이면 (1 - d_0), k = 2 면 (1 - d_0)(1 - d_1) ...
        # 중간에 성공해서 끝났으면 그 뒤 보상은 없는 거니까 0 을 곱해서 지움
        not_done = 1.0 - dones
        alive = np.concatenate([np.ones((batch_size, 1)), np.cumprod(not_done, axis=1)[:, :-1]], axis=1)
        # R = sum_k g^k * r_{n+k}
        chunk_rewards = ((self.discount ** steps) * alive * rewards).sum(axis=1)
        # h 칸 중 한 번이라도 done 이면 청크 전체가 done → y 에서 뒤쪽 Q 를 안 더함
        chunk_dones = 1.0 - np.prod(not_done, axis=1)

        return {
            "observations": self.observations[idxs],
            # [B, h, |A|] → [B, h*|A|]. 순서는 (a_n 의 |A| 개, a_{n+1} 의 |A| 개, ...)
            "actions": self.actions[win].reshape(batch_size, -1),
            "rewards": chunk_rewards.astype(np.float32),
            # 마지막 칸(n+h-1)의 next_observation 이 s_{n+h}
            "next_observations": self.next_observations[idxs + h - 1],
            "dones": chunk_dones.astype(np.float32),
        }
