import torch
import os
import cv2
import csv
import yaml
import numpy as np
import argparse
import time

from PIL import Image
from scipy.io import savemat

from gcbf.trainer.utils import set_seed, read_settings, eval_ctrl_epi
from gcbf.env import make_env
from gcbf.algo import make_algo


def _mkdir(path: str):
    if path is not None and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def _safe_mean(xs):
    if len(xs) == 0:
        return float("nan")
    return float(np.mean(xs))


def _safe_std(xs):
    if len(xs) == 0:
        return float("nan")
    return float(np.std(xs))


def _read_settings_or_default(args):
    """
    Resolve settings robustly.

    Priority:
        command line args > loaded settings > default nominal.

    This is important because args.path=None previously forced algo='nominal',
    which broke:
        python test.py --algo handcrafted_dec_cbf --env SimpleCar -n 16
    """
    settings = {}

    if args.path is not None:
        try:
            settings = read_settings(args.path)
        except Exception as e:
            print(f"> Warning: failed to read settings from {args.path}: {e}")
            settings = {}

    # Command-line override has highest priority.
    algo_name = args.algo if args.algo is not None else settings.get("algo", "nominal")

    env_name = args.env if args.env is not None else settings.get("env", None)
    num_agents = (
        args.num_agents
        if args.num_agents is not None
        else settings.get("num_agents", None)
    )

    if env_name is None:
        raise ValueError(
            "Environment is not specified. Use --env SimpleCar, "
            "or provide --path to a trained log directory."
        )

    if num_agents is None:
        raise ValueError(
            "Number of agents is not specified. Use -n 16, "
            "or provide --path to a trained log directory."
        )

    hyper_params = settings.get("hyper_params", None)

    return {
        "algo": algo_name,
        "env": env_name,
        "num_agents": int(num_agents),
        "hyper_params": hyper_params,
        "raw_settings": settings,
    }


def _make_test_env(env_name, num_agents, device, args, algo_name):
    """
    Build env twice, following original test.py style:
        1. build once to get default_params
        2. modify params
        3. rebuild final env
    """
    max_neighbors = 12 if algo_name == "macbf" else None

    env = make_env(
        env=env_name,
        num_agents=num_agents,
        device=device,
        max_neighbors=max_neighbors,
    )

    params = dict(env.default_params)

    if args.area_size is not None:
        params["area_size"] = args.area_size

    if args.obs is not None:
        params["num_obs"] = args.obs

    if args.sense_radius is not None:
        params["comm_radius"] = args.sense_radius

    env = make_env(
        env=env_name,
        num_agents=num_agents,
        device=device,
        params=params,
        max_neighbors=max_neighbors,
    )

    if args.demo is None:
        env.test()
    else:
        env.demo(args.demo)

    return env


def _build_algo(algo_name, env, num_agents, device, hyper_params, batch_size):
    return make_algo(
        algo=algo_name,
        env=env,
        num_agents=num_agents,
        node_dim=env.node_dim,
        edge_dim=env.edge_dim,
        action_dim=env.action_dim,
        device=device,
        batch_size=batch_size,
        hyperparams=hyper_params,
    )


def _maybe_load_algo(algo, args):
    """
    Load learned model if args.path is provided and models exist.

    For non-learning algorithms like handcrafted_dec_cbf, there may be no models.
    In that case we skip loading.
    """
    if args.no_load:
        print("> Skip loading model because --no-load is set")
        return None

    if args.path is None:
        return None

    model_path = os.path.join(args.path, "models")

    if not os.path.exists(model_path):
        print(f"> No model directory found at {model_path}; skip loading.")
        return

    if args.iter is not None:
        load_dir = os.path.join(model_path, f"step_{args.iter}")
        if not os.path.exists(load_dir):
            raise FileNotFoundError(f"Model checkpoint not found: {load_dir}")
        algo.load(load_dir)
        print(f"> Loaded model: {load_dir}")
        return load_dir

    controller_name = os.listdir(model_path)
    controller_name = [i for i in controller_name if "step" in i]

    if len(controller_name) == 0:
        print(f"> No step_* checkpoints found under {model_path}; skip loading.")
        return None

    controller_id = sorted(
        [int(i.split("step_")[1].split(".")[0]) for i in controller_name]
    )

    load_dir = os.path.join(model_path, f"step_{controller_id[-1]}")
    algo.load(load_dir)
    print(f"> Loaded model: {load_dir}")
    return load_dir


def _resolve_output_paths(args, env_name, algo_name):
    """
    If args.path is None, create:
        ./logs/<env>/<algo>/
    so test_log.csv and videos have somewhere to go.
    """
    if args.path is None:
        base_path = os.path.join(".", "logs", env_name, algo_name)
        _mkdir(base_path)
        args.path = base_path
    else:
        base_path = args.path
        _mkdir(base_path)

    video_path = os.path.join(base_path, "videos")
    return base_path, video_path


def test(args):
    # set random seed
    set_seed(args.seed)

    # set up testing device
    use_cuda = torch.cuda.is_available() and not args.cpu
    if use_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    device = torch.device("cuda" if use_cuda else "cpu")

    cfg = _read_settings_or_default(args)

    algo_name = cfg["algo"]
    env_name = cfg["env"]
    num_agents = cfg["num_agents"]
    hyper_params = cfg["hyper_params"]

    print(f"> Testing with device: {device}")
    print(f"> Algorithm: {algo_name}")
    print(f"> Environment: {env_name}")
    print(f"> Number of agents: {num_agents}")

    # make environment
    env = _make_test_env(
        env_name=env_name,
        num_agents=num_agents,
        device=device,
        args=args,
        algo_name=algo_name,
    )

    # build algorithm
    algo = _build_algo(
        algo_name=algo_name,
        env=env,
        num_agents=num_agents,
        device=device,
        hyper_params=hyper_params,
        batch_size=args.batch_size,
    )

    # output path
    base_path, video_path = _resolve_output_paths(args, env_name, algo_name)
    if hasattr(algo, "set_diagnostic_path"):
        algo.set_diagnostic_path(base_path)

    # load model if needed
    loaded_checkpoint = _maybe_load_algo(algo, args)

    test_config_path = os.path.join(base_path, 'test_config.yaml')
    env_params = dict(getattr(env, '_params', {}))
    area_size = env_params.get('area_size', args.area_size)
    density = None
    if area_size is not None:
        pos_dim = 3 if env_name == 'SimpleDrone' else 2
        density = env.num_agents / (float(area_size) ** pos_dim)
    with open(test_config_path, 'w') as f:
        yaml.safe_dump({
            'algo': algo_name,
            'env': env_name,
            'checkpoint_path': loaded_checkpoint,
            'test_seed': args.seed,
            'episodes': args.epi,
            'num_agents': env.num_agents,
            'env_params': env_params,
            'density': density,
            'rand': args.rand,
            'mode': 'actor-only' if args.rand is not None and args.rand < 0 else 'shield-or-default',
            'device': str(device),
        }, f, sort_keys=False)

    # mkdir for the video and the figures
    if not args.no_video:
        _mkdir(video_path)

    # evaluate policy
    def apply(data):
        return algo.apply(data, rand=args.rand)

    start_time = time.time()
    results = []

    for i in range(args.epi):
        print(f"epi: {i}")
        if hasattr(algo, "start_diagnostic_episode"):
            algo.start_diagnostic_episode(i)
        results.append(
            eval_ctrl_epi(
                apply,
                env,
                np.random.randint(100000),
                not args.no_video,
                plot_edge=not args.no_edge,
            )
        )

    if hasattr(algo, "finish_diagnostics"):
        algo.finish_diagnostics()

    rewards, lengths, video, info = zip(*results)
    video = sum(video, ())

    # calculate safe rate and goal reaching rate
    safe_rates = []
    reach_rates = []
    success_rates = []
    n_traj = 0

    for i_info in info:
        if "safe" in i_info.keys():
            safe_rates.append(float(i_info["safe"]))
            n_traj += 1

        if "reach" in i_info.keys():
            reach_rates.append(float(i_info["reach"]))

        if "success" in i_info.keys():
            success_rates.append(float(i_info["success"]))

    mean_reward = _safe_mean(rewards)
    mean_length = _safe_mean(lengths)

    mean_safe = _safe_mean(safe_rates)
    std_safe = _safe_std(safe_rates)

    mean_reach = _safe_mean(reach_rates)
    std_reach = _safe_std(reach_rates)

    mean_success = _safe_mean(success_rates)
    std_success = _safe_std(success_rates)

    # output trajectory
    if args.write_traj is not None:
        if args.write_traj == "mat":
            traj_path = os.path.join(base_path, "trajs")
            _mkdir(traj_path)

            for i, i_info in enumerate(info):
                if "states" not in i_info:
                    continue

                savemat(
                    os.path.join(
                        traj_path,
                        f"demo{args.demo}_seed{args.seed}_agent{env.num_agents}_"
                        f"size_{args.area_size}_safe{mean_safe}_reach{mean_reach}_"
                        f"success{mean_success}_reward{mean_reward:.2f}_traj{i}.mat",
                    ),
                    {"states": i_info["states"].cpu().numpy()},
                )

    # make video
    if not args.no_video:
        if len(video) == 0:
            print("> No video frames collected; skip video writing.")
        else:
            print("> Making video...")

            out = cv2.VideoWriter(
                os.path.join(
                    video_path,
                    f"demo{args.demo}_seed{args.seed}_agent{env.num_agents}_"
                    f"size_{args.area_size}_safe{mean_safe}_reach{mean_reach}_"
                    f"success{mean_success}_reward{mean_reward:.2f}.mp4",
                ),
                cv2.VideoWriter_fourcc(*"mp4v"),
                25,
                (video[-1].shape[1], video[-1].shape[0]),
            )

            for fig in video:
                if fig.shape[2] == 4:
                    img_pil = Image.fromarray(fig, "RGBA")
                    img_rgb = img_pil.convert("RGB")
                    img_rgb.save(f"{video_path}/tmp.png")
                    fig = cv2.imread(f"{video_path}/tmp.png")

                out.write(np.uint8(fig))

            out.release()

            if os.path.exists(f"{video_path}/tmp.png"):
                os.remove(f"{video_path}/tmp.png")

    # print evaluation results
    verbose = f"average reward: {mean_reward:.2f}, average length: {mean_length:.2f}"

    if n_traj > 0:
        verbose += (
            f", safe rate: {mean_safe} +/- {std_safe}, "
            f"reach rate: {mean_reach} +/- {std_reach}, "
            f"success rate: {mean_success} +/- {std_success}"
        )

    print(verbose)

    # write log
    _mkdir(base_path)
    test_log_path = os.path.join(base_path, "test_log.csv")
    summary_log_path = os.path.join(base_path, "test_summary.csv")
    episode_log_path = os.path.join(base_path, "test_episode_log.csv")
    agent_log_path = os.path.join(base_path, "test_agent_log.csv")

    with open(test_log_path, "a") as f:
        f.write(
            f"{algo_name},{env.num_agents},{args.obs},{args.epi},{args.area_size},"
            f"{mean_safe},{std_safe},"
            f"{mean_reach},{std_reach},"
            f"{mean_success},{std_success},"
            f"{mean_reward},{mean_length}\n"
        )

    summary_exists = os.path.exists(summary_log_path)
    with open(summary_log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not summary_exists:
            writer.writerow([
                "algo", "env", "checkpoint_path", "num_agents", "episodes", "area_size", "obs", "rand",
                "safe_mean", "safe_std", "reach_mean", "reach_std", "success_mean", "success_std",
                "reward_mean", "reward_std", "length_mean", "length_std", "total_test_time"
            ])
        writer.writerow([
            algo_name, env_name, loaded_checkpoint, env.num_agents, args.epi, args.area_size, args.obs, args.rand,
            mean_safe, std_safe, mean_reach, std_reach, mean_success, std_success,
            mean_reward, _safe_std(rewards), mean_length, _safe_std(lengths), time.time() - start_time,
        ])

    with open(episode_log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "episode", "reward", "length", "safe", "reach", "success", "safe_agents", "reach_agents",
            "success_agents", "collision_count", "timeout", "min_pairwise_dist", "edge_count_mean",
            "neighbor_count_mean", "inference_time_mean"
        ])
        for i, (reward_i, length_i, info_i) in enumerate(zip(rewards, lengths, info)):
            writer.writerow([
                i, reward_i, length_i, info_i.get("safe", float("nan")), info_i.get("reach", float("nan")),
                info_i.get("success", float("nan")),
                int(info_i.get("safe_agent", torch.empty(0)).sum().item()) if "safe_agent" in info_i else "",
                int(info_i.get("reach_agent", torch.empty(0)).sum().item()) if "reach_agent" in info_i else "",
                int(info_i.get("success_agent", torch.empty(0)).sum().item()) if "success_agent" in info_i else "",
                info_i.get("collision_count", ""), info_i.get("timeout", ""),
                info_i.get("min_pairwise_dist", ""), info_i.get("edge_count_mean", ""),
                info_i.get("neighbor_count_mean", ""), info_i.get("inference_time_mean", ""),
            ])

    with open(agent_log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "agent_id", "collision_free", "reach", "success", "time_to_reach", "collision_time"])
        for i, info_i in enumerate(info):
            if not all(k in info_i for k in ["safe_agent", "reach_agent", "success_agent", "time_to_reach", "collision_time"]):
                continue
            for agent_id in range(env.num_agents):
                writer.writerow([
                    i, agent_id,
                    bool(info_i["safe_agent"][agent_id].item()),
                    bool(info_i["reach_agent"][agent_id].item()),
                    bool(info_i["success_agent"][agent_id].item()),
                    float(info_i["time_to_reach"][agent_id].item()),
                    float(info_i["collision_time"][agent_id].item()),
                ])

    print(f"> Test log written to: {test_log_path}")
    print(f"> Test summary written to: {summary_log_path}")
    print(f"> Test episode log written to: {episode_log_path}")
    print(f"> Test agent log written to: {agent_log_path}")
    print(f"> Done in {time.time() - start_time:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # custom
    parser.add_argument("--path", type=str, default=None)
    parser.add_argument("--algo", type=str, default=None)

    parser.add_argument("--obs", type=int, default=None)
    parser.add_argument("--sense-radius", type=float, default=None)
    parser.add_argument("--area-size", type=float, default=None)
    parser.add_argument("-n", "--num-agents", type=int, default=None)
    parser.add_argument("--demo", type=int, default=None)
    parser.add_argument("--env", type=str, default=None)
    parser.add_argument("--iter", type=int, default=None)
    parser.add_argument("--epi", type=int, default=5)
    parser.add_argument("--no-video", action="store_true", default=False)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--no-edge", action="store_true", default=False)
    parser.add_argument("--write_traj", type=str, default=None)
    parser.add_argument("--rand", type=float, default=30)

    # for algorithms that accept batch_size in make_algo
    parser.add_argument("--batch-size", type=int, default=500)

    # skip model loading even when --path is provided
    parser.add_argument("--no-load", action="store_true", default=False)

    # default
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", default=False)

    args = parser.parse_args()
    test(args)
