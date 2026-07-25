import time
import torch
from torch_geometric.data import Data

from gcbf.env import make_env
from gcbf.algo import make_algo


def tic(name):
    print(f"[START] {name}", flush=True)
    return time.time()


def toc(name, t):
    print(f"[DONE ] {name}: {time.time() - t:.4f}s", flush=True)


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

t = tic("make env")
env = make_env("SimpleCar", num_agents, device, params=params)
env.train()
toc("make env", t)

t = tic("reset")
data = env.reset()
toc("reset", t)

print("edge_index:", data.edge_index.shape, flush=True)
print("edge_attr:", data.edge_attr.shape, flush=True)
print("states:", data.states.shape, flush=True)

t = tic("u_ref")
data.update(Data(u_ref=env.u_ref(data)))
toc("u_ref", t)

t = tic("make algo")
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
toc("make algo", t)

t = tic("algo.step")
action = algo.step(data, prob=1.0)
toc("algo.step", t)

print("action:", action.shape, action.min().item(), action.max().item(), flush=True)

t = tic("env.step")
next_data, reward, done, info = env.step(action)
toc("env.step", t)

print("done:", done, flush=True)
print("info:", info, flush=True)
print("OK", flush=True)