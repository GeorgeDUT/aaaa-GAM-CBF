import time
import torch
from torch_geometric.data import Data

from gcbf.env import make_env
from gcbf.algo import make_algo


device = torch.device("cpu")
num_agents = 16

params = {
    "m": 1.0,
    "comm_radius": 1.0,
    "car_radius": 0.05,
    "dist2goal": 0.04,
    "speed_limit": 0.8,
    "max_distance": 4.0,
    "area_size": 4.0,
    "num_obs": 0,
}

hyperparams = {
    "alpha": 1.0,
    "eps": 0.02,
    "inner_iter": 1,
    "loss_action_coef": 0.001,
    "loss_unsafe_coef": 1.0,
    "loss_safe_coef": 1.0,
    "loss_h_dot_coef": 0.2,
}

env = make_env("SimpleCar", num_agents, device, params=params)
env.train()

data = env.reset()
data.update(Data(u_ref=env.u_ref(data)))

algo = make_algo(
    "gatmf_gcbf",
    env,
    num_agents,
    env.node_dim,
    env.edge_dim,
    env.action_dim,
    device,
    batch_size=32,
    hyperparams=hyperparams,
)

for step in range(10):
    print(f"\n[STEP {step}] start", flush=True)

    t = time.time()
    data.update(Data(u_ref=env.u_ref(data)))
    print(f"[STEP {step}] u_ref done: {time.time() - t:.4f}s", flush=True)

    t = time.time()
    action = algo.step(data, prob=1.0)
    print(f"[STEP {step}] algo.step done: {time.time() - t:.4f}s", flush=True)

    t = time.time()
    next_data, reward, done, info = env.step(action)
    print(f"[STEP {step}] env.step done: {time.time() - t:.4f}s", flush=True)

    print(
        f"[STEP {step}] reward={reward}, done={done}, safe={info.get('safe')}",
        flush=True,
    )

    data = next_data

    if bool(done):
        print(f"[STEP {step}] reset", flush=True)
        data = env.reset()

print("\nOK: 10-step rollout finished", flush=True)