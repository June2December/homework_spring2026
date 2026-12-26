import argparse
import os
from datetime import datetime

import numpy as np
import torch
import tqdm

import configs
from agents import agents
from infrastructure import utils
from infrastructure import pytorch_util as ptu
from infrastructure.log_utils import setup_wandb, Logger, dump_log
from infrastructure.replay_buffer import ReplayBuffer, ChunkReplayBuffer


def run_offline_training_loop(config: dict, train_logger, eval_logger, args: argparse.Namespace, start_step: int = 0):
    """
    Run offline training loop
    """
    # TODO(student): Implement offline training loop
    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    ptu.init_gpu(use_gpu=not args.no_gpu, gpu_id=args.which_gpu)

    # Make the gymnasium environment
    env, dataset = config["make_env_and_dataset"]()

    example_batch = dataset.sample(1)
    agent_cls = agents[config["agent"]]
    agent = agent_cls(
        example_batch['observations'].shape[1:],
        example_batch['actions'].shape[-1],
        **config["agent_kwargs"],
    )

    ep_len = env.spec.max_episode_steps or env.max_episode_steps

    for step in tqdm.trange(config["offline_training_steps"] + 1, dynamic_ncols=True):
        # Train with offline RL
        batch = dataset.sample(config["batch_size"])

        batch = {
            k: ptu.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in batch.items()
        }

        metrics = agent.update(
            batch["observations"],
            batch["actions"],
            batch["rewards"],
            batch["next_observations"],
            batch["dones"],
            step,
        )

        if step % args.log_interval == 0:
            # csv 는 맨 첫 줄의 키로 헤더가 정해짐 (log_utils.py:31-33). 나중에 생긴 키는 csv 에 안 적힘
            # online 에서 기록할 buffer/online_frac 를 여기서도 0 으로 넣어둬야 같은 csv 에 이어서 들어감
            metrics["buffer/online_frac"] = 0.0
            train_logger.log(metrics, step=step)

        if step % args.eval_interval == 0:
            # Evaluate
            trajectories = utils.sample_n_trajectories(
                env,
                agent,
                args.num_eval_trajectories,
                ep_len,
            )
            
            successes = [t["episode_statistics"]["s"] for t in trajectories]

            eval_logger.log(
                {
                    "eval/success_rate": float(np.mean(successes)),
                },
                step=step,
            )
    return dump_log(agent, train_logger, eval_logger, config, args.save_dir)

def run_online_training_loop(config: dict, train_logger, eval_logger, args: argparse.Namespace, agent_path: str, start_step: int = 0):
    """
    Run online training loop
    0. 기본 seed 같은 설정 해주고 환경도 초기화?
    1. s, o 보고 action 출력
    2. env.step? 같은걸로 action 한번하기 
    3. 기록은 저장하해주고 interval 에 맞춰서 평가 한번 해주거나
    4. 기록까진 했으니 다시 배치에서 몇개 뽑아서 V 든 pi 든 Q 든 업데이트?
    """
    # TODO(student): Implement online training loop
    # Set random seeds
    # 일단 위에 offline거랑 여기까진 공통일듯 반환은 agent .pt 의 경로였고 저장은 이미 그 함수에서 했
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    ptu.init_gpu(use_gpu=not args.no_gpu, gpu_id=args.which_gpu)

    # Make the gymnasium environment
    env, dataset = config["make_env_and_dataset"]()

    example_batch = dataset.sample(1)
    agent_cls = agents[config["agent"]]
    agent = agent_cls(
        example_batch['observations'].shape[1:],
        example_batch['actions'].shape[-1],
        **config["agent_kwargs"],
    )

    ep_len = env.spec.max_episode_steps or env.max_episode_steps

    # 이제 이어서 뭔가 불러오고 해야하지 / trainlogger 는 왜 받지 불필요 아닌감
    # offline 을 같이 돌렸으면 dump_log 가 준 경로가 오고, online 만 돌릴 땐 --agent_path 로 받은 경로가 옴
    # 둘 다 없으면 불러올 게 없으니까 여기서 멈춤
    if agent_path is None:
        raise ValueError("online 만 돌리려면 --agent_path 로 사전학습한 agent.pt 경로를 줘야 함")
    agent.load_state_dict(torch.load(agent_path, map_location=ptu.device))

    # ---- 목줄 세기 alpha ----
    # alpha 를 텐서로 들고 있는 agent (qcfql) 만 online 에서 바꿀 수 있음. fql, sacbc 는 숫자라 그대로
    if hasattr(agent, "set_alpha"):
        # 갈래 B: online 들어가는 순간 alpha 를 한 번 바꿈
        # load_state_dict 가 저장돼 있던 alpha 로 덮어쓰니까 꼭 그 뒤에 해야 함
        if args.online_alpha is not None:
            agent.set_alpha(args.online_alpha)

        # 갈래 C, D: delta 가 eps 근처에 머물도록 alpha 를 자동으로 움직임
        if args.alpha_auto:
            # eps 를 뭘로 정하지..? 사전학습이 끝난 지금 시점의 delta 를 재서 기준으로 삼음
            # 아직 online 데이터가 하나도 없으니까 offline 데이터의 상태로 잼
            # batch 하나는 들쭉날쭉할테니 100 번 평균
            deltas = []
            for _ in range(100):
                obs = ptu.from_numpy(dataset.sample(config["batch_size"])["observations"])
                deltas.append(agent.measure_delta(obs))
            delta_end = float(np.mean(deltas))
            # eps_scale = 1 이면 지금 길이 그대로 (C), 2~3 이면 그만큼 길게 (D)
            eps = args.eps_scale * delta_end

            # alpha 가 움직일 수 있는 범위. 따로 안 주면 시작값의 1/10 ~ 10 배
            alpha0 = agent.alpha.item()
            alpha_min = args.alpha_min if args.alpha_min is not None else alpha0 / 10
            alpha_max = args.alpha_max if args.alpha_max is not None else alpha0 * 10
            agent.start_auto_alpha(eps=eps, alpha_lr=args.alpha_lr, alpha_min=alpha_min, alpha_max=alpha_max)

            # flags.json 에 남겨둠. 나중에 그래프 볼 때 eps 가 얼마였는지 알아야 하니까
            config["leash_delta_end"] = delta_end
            config["leash_eps"] = eps
            print(f"auto alpha: delta_end={delta_end:.5f} eps={eps:.5f} alpha {alpha0} in [{alpha_min}, {alpha_max}]")

    # ---- 버퍼 (목줄의 기둥) ----
    # online 할거니까 buffer capacity 는 10만으로 하기로 했느데 args 는 받으니까
    # 청크 길이랑 할인율은 offline 때 쓴 dataset 이랑 같아야 함. fql, sacbc 는 horizon 이 없으니까 1
    horizon = getattr(dataset, "horizon", 1)
    discount = config["agent_kwargs"]["discount"]

    # offline 데이터를 몇 개 미리 넣어둘지 (문서 4.1). 0 이면 빈 버퍼로 시작 (단순 전환, WSRL)
    num_offline = min(args.offline_data, dataset.size)
    # 버퍼가 한 바퀴 돌면 청크가 깨지니까 (넣어둔 것 + 앞으로 모을 것) 이 다 들어가게 잡음
    capacity = max(config["replay_buffer_capacity"], num_offline + config["online_training_steps"])
    replay_buffer = ChunkReplayBuffer(capacity=capacity, horizon=horizon, discount=discount)
    if num_offline > 0:
        replay_buffer.prefill(dataset, num_offline)

    # 전환 직후가 궁금한건데 eval_interval 기본이 10만이라 online 에선 끝에 한 번만 평가됨
    # online 만 따로 촘촘하게 볼 수 있게
    online_eval_interval = args.online_eval_interval if args.online_eval_interval is not None else args.eval_interval

    # 일단 buffer 까지도 만들어뒀으니 본격적으로 training?
    # SAC 할때 코드 복붙하면
    observation, _ = env.reset()
    # 청크 agent 는 뽑아둔 행동이 남아 있을 수 있음. 에피소드가 새로 시작할 때마다 비워야 함
    if hasattr(agent, "reset"):
        agent.reset()
    eval_env, _ = config["make_env_and_dataset"]()
    for step in tqdm.trange(start_step+1, start_step+1+config["online_training_steps"], dynamic_ncols=True):

        action = agent.get_action(observation=observation)

        # Step the environment and add the data to the replay buffer
        next_observation, reward, terminated, truncated, info = env.step(action)
        replay_buffer.insert(
            observation=observation,
            action=action,
            reward=reward,
            next_observation=next_observation,
            # done 은 '성공해서 끝남' 만. 시간초과(truncated)를 done 으로 넣으면 y 에서 뒤쪽 Q 를 지워버려서
            # '시간만 더 있었으면 갔을 상태' 를 영영 못 가는 상태로 배움
            done=np.float32(terminated),
            # 궤적 경계는 둘 다 포함. 다음 칸은 reset 된 새 에피소드니까 청크가 넘어가면 안 됨
            terminal=np.float32(terminated or truncated),
        )

        if terminated or truncated:
            observation, _ = env.reset()
            if hasattr(agent, "reset"):
                agent.reset()
        else:
            observation = next_observation

        # WSRL (문서 4.2): 처음 wsrl_steps 동안은 사전학습된 정책으로 데이터만 모으고 업데이트는 쉼
        # step 은 start_step+1 부터 세니까 online 에서 몇 번째 env step 인지는 step - start_step
        warmup_done = (step - start_step) > args.wsrl_steps

        # Train the agent
        if warmup_done and len(replay_buffer) >= config["batch_size"]:
            # TODO(Section 3.1): Sample a batch of config["batch_size"] transitions from the replay buffer
            batch = ptu.from_numpy(replay_buffer.sample(config["batch_size"]))
            # 평가나 학습하고 나온 기록?을 반환하는 함수 없는디...
            update_info = agent.update(**batch, step=step)
            # ENDTODO

            # Logging
            if step % args.log_interval == 0:
                # 버퍼에서 내가 모은 데이터가 차지하는 비율. 기둥이 어디 있는지 보려고
                update_info["buffer/online_frac"] = replay_buffer.online_fraction()
                train_logger.log(update_info, step)

        # Run evaluation
        if step % online_eval_interval == 0:
            # Evaluate
            trajectories = utils.sample_n_trajectories(
                eval_env,
                policy=agent,
                ntraj=args.num_eval_trajectories,
                max_length=ep_len,
            )
            successes = [t["episode_statistics"]["s"] for t in trajectories]

            eval_logger.log(
                {
                    "eval/success_rate": float(np.mean(successes)),
                },
                step=step,
            )
            # 평가도 같은 agent 로 하니까 평가 에피소드에서 남은 청크가 큐에 들어 있음
            # 그대로 두면 학습 env 에 엉뚱한 상태에서 뽑은 행동이 들어감 → 비우고 지금 상태에서 다시 뽑게
            if hasattr(agent, "reset"):
                agent.reset()

    return dump_log(agent, train_logger, eval_logger, config, args.save_dir)


def setup_arguments(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", type=str, default='sacbc')
    parser.add_argument("--env_name", type=str, default='cube-single-play-singletask-task1-v0')
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run_group", type=str, default='Debug')
    parser.add_argument("--no_gpu", action="store_true")
    parser.add_argument("--which_gpu", default=0)
    parser.add_argument("--offline_training_steps", type=int, default=500000)  # Should be 500k to pass the autograder
    parser.add_argument("--online_training_steps", type=int, default=100000)  # Should be 100k to pass the autograder
    parser.add_argument("--replay_buffer_capacity", type=int, default=1000000)
    parser.add_argument("--log_interval", type=int, default=10000)
    parser.add_argument("--eval_interval", type=int, default=100000)
    parser.add_argument("--num_eval_trajectories", type=int, default=25)  # Should be greater than or equal to 20 to pass autograder
    
    # Online retention of offline data
    # TODO(student): If desired, add arguments for online retention of offline data
    # online 시작 전에 버퍼에 넣어둘 offline 데이터 개수. 0 이면 안 넣음, 데이터셋보다 크면 전부
    parser.add_argument("--offline_data", type=int, default=0)

    # WSRL
    # TODO (student): If desired, add arguments for WSRL
    # online 처음 몇 env step 동안 업데이트를 쉬고 데이터만 모을지
    parser.add_argument("--wsrl_steps", type=int, default=0)

    # 청크 길이 h (qcfql 만). 안 주면 config 기본값 5
    parser.add_argument("--horizon_length", type=int, default=None)

    # online 목줄 (qcfql 만)
    #   아무것도 안 줌            : offline 이랑 같은 alpha 로 고정 (갈래 A)
    #   --online_alpha 30         : online 들어갈 때 alpha 를 이 값으로 바꿈 (갈래 B)
    #   --alpha_auto              : delta 를 eps 에 맞추도록 alpha 자동 조절 (갈래 C)
    #   --alpha_auto --eps_scale 2: eps 를 사전학습 끝 delta 의 2 배로 (갈래 D)
    parser.add_argument("--online_alpha", type=float, default=None)
    parser.add_argument("--alpha_auto", action="store_true")
    parser.add_argument("--eps_scale", type=float, default=1.0)
    parser.add_argument("--alpha_lr", type=float, default=10.0)
    parser.add_argument("--alpha_min", type=float, default=None)
    parser.add_argument("--alpha_max", type=float, default=None)

    # 사전학습을 한 번만 하고 거기서 여러 갈래로 나눌 때
    #   --offline_training_steps 0 --agent_path <agent.pt> 로 online 만 돌림
    #   step 은 start_step 부터 이어서 셈 (사전학습이 50만이었으니까 기본 50만)
    parser.add_argument("--agent_path", type=str, default=None)
    parser.add_argument("--start_step", type=int, default=500000)

    # online 구간만 평가를 더 자주 하고 싶을 때. 안 주면 eval_interval 그대로
    parser.add_argument("--online_eval_interval", type=int, default=None)


    # IFQL
    parser.add_argument("--expectile", type=float, default=None)

    # FQL / QSM
    parser.add_argument("--alpha", type=float, default=None)

    # QSM
    parser.add_argument("--inv_temp", type=float, default=None)

    # DSRL
    parser.add_argument("--noise_scale", type=float, default=None)

    # For njobs mode (optional)
    parser.add_argument("--njobs", type=int, default=None)
    parser.add_argument("job_specs", nargs="*")

    args = parser.parse_args(args=args)

    return args


def main(args):
    # Create directory for logging
    logdir_prefix = "exp"  # Keep for autograder

    # horizon_length 는 config 함수 안에서 버퍼랑 agent 를 만들 때 쓰여서 만들 때 같이 넘겨야 함
    config_kwargs = {}
    if args.horizon_length is not None:
        config_kwargs["horizon_length"] = args.horizon_length
    config = configs.configs[args.base_config](args.env_name, **config_kwargs)

    # Set common config values from args for autograder
    config['seed'] = args.seed
    config['run_group'] = args.run_group
    config['offline_training_steps'] = args.offline_training_steps
    config['online_training_steps'] = args.online_training_steps
    config['log_interval'] = args.log_interval
    config['eval_interval'] = args.eval_interval
    config['num_eval_trajectories'] = args.num_eval_trajectories
    config['replay_buffer_capacity'] = args.replay_buffer_capacity
    
    # TODO(student): If necessary, add additional config values
    # flags.json 에 같이 저장돼서 나중에 이 런이 어떤 설정이었는지 알 수 있게
    config['offline_data'] = args.offline_data
    config['wsrl_steps'] = args.wsrl_steps
    config['online_alpha'] = args.online_alpha
    config['alpha_auto'] = args.alpha_auto
    config['eps_scale'] = args.eps_scale
    config['alpha_lr'] = args.alpha_lr
    config['agent_path'] = args.agent_path

    exp_name = f"sd{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{config['log_name']}"

    # Override agent hyperparameters if specified
    if args.expectile is not None:
        config['agent_kwargs']['expectile'] = args.expectile
        exp_name = f"{exp_name}_e{args.expectile}"
    if args.alpha is not None:
        config['agent_kwargs']['alpha'] = args.alpha
        exp_name = f"{exp_name}_a{args.alpha}"
    if args.inv_temp is not None:
        config['agent_kwargs']['inv_temp'] = args.inv_temp
        exp_name = f"{exp_name}_i{args.inv_temp}"
    if args.noise_scale is not None:
        config['agent_kwargs']['noise_scale'] = args.noise_scale
        exp_name = f"{exp_name}_n{args.noise_scale}"
    # 폴더 이름만 봐도 어떤 갈래인지 알 수 있게
    if args.horizon_length is not None:
        exp_name = f"{exp_name}_h{args.horizon_length}"
    if args.offline_data > 0:
        exp_name = f"{exp_name}_od{args.offline_data}"
    if args.wsrl_steps > 0:
        exp_name = f"{exp_name}_ws{args.wsrl_steps}"
    if args.online_alpha is not None:
        exp_name = f"{exp_name}_oa{args.online_alpha}"
    if args.alpha_auto:
        exp_name = f"{exp_name}_auto{args.eps_scale}"
    if args.online_training_steps > 0:
        exp_name = f"{exp_name}_online"
    if args.offline_training_steps > 0:
        exp_name = f"{exp_name}_offline"

    setup_wandb(project='cs185_default_project', name=exp_name, group=args.run_group, config=config)
    args.save_dir = os.path.join(logdir_prefix, args.run_group, exp_name)
    os.makedirs(args.save_dir, exist_ok=True)
    train_logger = Logger(os.path.join(args.save_dir, 'train.csv'))
    eval_logger = Logger(os.path.join(args.save_dir, 'eval.csv'))

    start_step = 0
    # offline 을 안 돌리면 아래 if 를 건너뛰어서 offline_result 가 안 만들어짐 → 미리 agent_path 로 채워둠
    offline_result = args.agent_path
    if args.agent_path is not None and args.offline_training_steps == 0:
        start_step = args.start_step
    if args.offline_training_steps > 0:
        print(f"Running offline training loop with {args.offline_training_steps} steps")
        # TODO(student): Implement offline training loop
        # Hint: You might consider passing the agent's path to the online training loop
        offline_result = run_offline_training_loop(config, train_logger, eval_logger, args, start_step=0)
        start_step = args.offline_training_steps
        
    
    if args.online_training_steps > 0:
        print(f"Running online training loop with {args.online_training_steps} steps")
        # TODO(student): Implement online training loop
        run_online_training_loop(config, train_logger, eval_logger, args, offline_result, start_step=start_step)


if __name__ == "__main__":
    args = setup_arguments()
    if args.njobs is not None and len(args.job_specs) > 0:
        # Run n jobs in parallel
        from scripts.run_njobs import main_njobs
        main_njobs(job_specs=args.job_specs, njobs=args.njobs)
    else:
        # Run a single job
        main(args)
