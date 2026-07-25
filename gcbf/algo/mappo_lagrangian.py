import copy
import os
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.data import Batch, Data

from gcbf.env import MultiAgentEnv
from gcbf.nn import MLP

from .base import Algorithm


class MeanFieldPolicy(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int, log_std_init: float):
        super().__init__()
        self.net = MLP(
            in_channels=2 * state_dim + action_dim,
            out_channels=action_dim,
            hidden_layers=(hidden_dim, hidden_dim),
            output_activation=None,
        )
        self.log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)
        last_layer = self.net.net[-1]
        if isinstance(last_layer, nn.Linear):
            nn.init.zeros_(last_layer.weight)
            nn.init.zeros_(last_layer.bias)

    def forward(self, state: Tensor, global_state: Tensor, u_ref: Tensor) -> Tuple[Tensor, Tensor]:
        mean = self.net(torch.cat([state, global_state, u_ref], dim=-1))
        log_std = self.log_std.clamp(-5.0, 2.0).expand_as(mean)
        return mean, log_std


class MeanFieldValue(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.net = MLP(
            in_channels=2 * state_dim + action_dim,
            out_channels=1,
            hidden_layers=(hidden_dim, hidden_dim),
            output_activation=None,
        )

    def forward(self, state: Tensor, global_state: Tensor, u_ref: Tensor) -> Tensor:
        return self.net(torch.cat([state, global_state, u_ref], dim=-1)).squeeze(-1)


class MAPPOLagrangian(Algorithm):
    """
    MAPPO-Lagrangian baseline for the gcbf-pytorch training interface.

    The policy is decentralized and shared by all agents, while reward and cost
    critics use a mean-field global state feature. The Lagrange multiplier
    penalizes collision cost measured by env.collision_mask(next_data).
    """

    def __init__(
            self,
            env: MultiAgentEnv,
            num_agents: int,
            node_dim: int,
            edge_dim: int,
            action_dim: int,
            device: torch.device,
            batch_size: int = 128,
            hyperparams: Optional[dict] = None,
    ):
        super().__init__(env, num_agents, node_dim, edge_dim, action_dim, device)
        params = {
            "rollout_length": 1024,
            "ppo_epochs": 5,
            "mini_batch_size": 2048,
            "hidden_dim": 128,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_coef": 0.2,
            "entropy_coef": 0.01,
            "value_coef": 0.5,
            "cost_value_coef": 0.5,
            "max_grad_norm": 0.5,
            "lr": 3e-4,
            "lagrangian_lr": 0.05,
            "cost_limit": 0.0,
            "lagrangian_init": 1.0,
            "residual_scale": 0.3,
            "action_std_init": -1.5,
            "residual_reg_coef": 0.001,
        }
        if hyperparams is not None:
            params.update(hyperparams)
        if batch_size is not None:
            params["mini_batch_size"] = batch_size
        self.params = params

        self._state_dim = getattr(env, "state_dim", node_dim)
        hidden_dim = int(params["hidden_dim"])
        self.actor = MeanFieldPolicy(
            self._state_dim,
            action_dim,
            hidden_dim,
            float(params["action_std_init"]),
        ).to(device)
        self.reward_critic = MeanFieldValue(self._state_dim, action_dim, hidden_dim).to(device)
        self.cost_critic = MeanFieldValue(self._state_dim, action_dim, hidden_dim).to(device)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters())
            + list(self.reward_critic.parameters())
            + list(self.cost_critic.parameters()),
            lr=float(params["lr"]),
        )

        self._rollout: List[dict] = []
        self._last_log_prob: Optional[Tensor] = None
        self._lagrangian = torch.tensor(float(params["lagrangian_init"]), device=device)

    def _agent_mask(self, data: Data) -> Tensor:
        if hasattr(data, "agent_mask"):
            return data.agent_mask.bool()
        return torch.ones(data.states.shape[0], dtype=torch.bool, device=data.states.device)

    def _features(self, data: Data) -> Tuple[Tensor, Tensor, Tensor]:
        states = data.states.to(self.device)
        u_ref = data.u_ref.to(self.device)
        agent_mask = self._agent_mask(data).to(self.device)
        agent_states = states[agent_mask]

        batch = getattr(data, "batch", None)
        if batch is not None:
            node_batch = batch.to(self.device)
            agent_batch = node_batch[agent_mask]
            num_graphs = int(agent_batch.max().item()) + 1
            sums = torch.zeros(num_graphs, states.shape[-1], device=self.device)
            counts = torch.zeros(num_graphs, 1, device=self.device)
            sums.index_add_(0, agent_batch, agent_states)
            counts.index_add_(0, agent_batch, torch.ones(agent_states.shape[0], 1, device=self.device))
            global_states = sums / counts.clamp_min(1.0)
            global_agent_states = global_states[agent_batch]
        else:
            global_agent_states = agent_states.mean(dim=0, keepdim=True).expand_as(agent_states)

        return agent_states, global_agent_states, u_ref

    def _distribution(self, data: Data) -> Normal:
        state, global_state, u_ref = self._features(data)
        mean, log_std = self.actor(state, global_state, u_ref)
        lower_lim, upper_lim = self._env.action_lim
        lower_lim = lower_lim.to(self.device)
        upper_lim = upper_lim.to(self.device)
        residual_lim = (upper_lim - lower_lim) / 2.0 * float(self.params["residual_scale"])
        mean = torch.tanh(mean) * residual_lim
        return Normal(mean, log_std.exp())

    def _values(self, data: Data) -> Tuple[Tensor, Tensor]:
        state, global_state, u_ref = self._features(data)
        return self.reward_critic(state, global_state, u_ref), self.cost_critic(state, global_state, u_ref)

    def _log_prob_entropy(self, data: Data, action: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        dist = self._distribution(data)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, dist.mean

    def _cost(self, next_data: Data) -> Tensor:
        with torch.no_grad():
            return self._env.collision_mask(next_data).float().to(self.device)

    @torch.no_grad()
    def act(self, data: Data) -> Tensor:
        dist = self._distribution(data)
        lower_lim, upper_lim = self._env.action_lim
        return dist.mean.clamp(lower_lim.to(self.device), upper_lim.to(self.device))

    @torch.no_grad()
    def step(self, data: Data, prob: float) -> Tensor:
        dist = self._distribution(data)
        action = dist.sample()
        lower_lim, upper_lim = self._env.action_lim
        action = action.clamp(lower_lim.to(self.device), upper_lim.to(self.device))
        self._last_log_prob = dist.log_prob(action).sum(dim=-1).detach()
        return action

    def post_step(self, data: Data, action: Tensor, reward: float, done: bool, next_data: Data):
        reward_tensor = torch.as_tensor(reward, dtype=torch.float, device=self.device)
        self._rollout.append({
            "data": copy.deepcopy(data).to("cpu"),
            "action": action.detach().to("cpu"),
            "reward": reward_tensor.detach().to("cpu"),
            "done": float(done),
            "log_prob": self._last_log_prob.detach().to("cpu"),
            "cost": self._cost(next_data).detach().to("cpu"),
            "next_data": copy.deepcopy(next_data).to("cpu"),
        })
        self._last_log_prob = None

    def is_update(self, step: int) -> bool:
        return len(self._rollout) >= int(self.params["rollout_length"])

    def _gae(self, rewards: Tensor, values: Tensor, next_values: Tensor, dones: Tensor) -> Tuple[Tensor, Tensor]:
        gamma = float(self.params["gamma"])
        gae_lambda = float(self.params["gae_lambda"])
        advantages = torch.zeros_like(rewards)
        gae = torch.zeros(self.num_agents, device=self.device)
        for t in reversed(range(rewards.shape[0])):
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_values[t] * nonterminal - values[t]
            gae = delta + gamma * gae_lambda * nonterminal * gae
            advantages[t] = gae
        returns = advantages + values
        return advantages, returns

    def update(self, step: int, writer: SummaryWriter = None) -> dict:
        rollout = self._rollout
        self._rollout = []

        data_list = [item["data"] for item in rollout]
        next_data_list = [item["next_data"] for item in rollout]
        actions = torch.stack([item["action"] for item in rollout]).to(self.device)
        rewards = torch.stack([item["reward"] for item in rollout]).to(self.device)
        costs = torch.stack([item["cost"] for item in rollout]).to(self.device)
        dones = torch.tensor([item["done"] for item in rollout], dtype=torch.float, device=self.device).view(-1, 1)
        old_log_probs = torch.stack([item["log_prob"] for item in rollout]).to(self.device)

        batch_data = Batch.from_data_list(data_list).to(self.device)
        batch_next_data = Batch.from_data_list(next_data_list).to(self.device)
        with torch.no_grad():
            values, cost_values = self._values(batch_data)
            next_values, next_cost_values = self._values(batch_next_data)
            values = values.view(len(rollout), self.num_agents)
            cost_values = cost_values.view(len(rollout), self.num_agents)
            next_values = next_values.view(len(rollout), self.num_agents)
            next_cost_values = next_cost_values.view(len(rollout), self.num_agents)
            advantages, returns = self._gae(rewards, values, next_values, dones)
            cost_advantages, cost_returns = self._gae(costs, cost_values, next_cost_values, dones)
            lag_advantages = advantages - self._lagrangian.detach() * cost_advantages
            lag_advantages = (lag_advantages - lag_advantages.mean()) / (lag_advantages.std() + 1e-8)

        flat_actions = actions.reshape(-1, self.action_dim)
        flat_old_log_probs = old_log_probs.reshape(-1)
        flat_advantages = lag_advantages.reshape(-1)
        flat_returns = returns.reshape(-1)
        flat_cost_returns = cost_returns.reshape(-1)

        num_samples = flat_actions.shape[0]
        mini_batch_size = min(int(self.params["mini_batch_size"]), num_samples)
        actor_loss_value = critic_loss_value = entropy_value = 0.0
        cost_critic_loss_value = 0.0
        residual_reg_value = 0.0

        for _ in range(int(self.params["ppo_epochs"])):
            indices = torch.randperm(num_samples, device=self.device)
            for start in range(0, num_samples, mini_batch_size):
                mb_idx = indices[start:start + mini_batch_size]
                log_probs, entropy, action_mean = self._log_prob_entropy(batch_data, flat_actions)
                new_values, new_cost_values = self._values(batch_data)

                ratio = (log_probs[mb_idx] - flat_old_log_probs[mb_idx]).exp()
                unclipped = ratio * flat_advantages[mb_idx]
                clipped = ratio.clamp(1.0 - float(self.params["clip_coef"]),
                                      1.0 + float(self.params["clip_coef"])) * flat_advantages[mb_idx]
                actor_loss = -torch.min(unclipped, clipped).mean()
                critic_loss = F.mse_loss(new_values[mb_idx], flat_returns[mb_idx])
                cost_critic_loss = F.mse_loss(new_cost_values[mb_idx], flat_cost_returns[mb_idx])
                entropy_loss = entropy[mb_idx].mean()
                residual_reg = action_mean[mb_idx].pow(2).mean()

                loss = (
                    actor_loss
                    + float(self.params["value_coef"]) * critic_loss
                    + float(self.params["cost_value_coef"]) * cost_critic_loss
                    + float(self.params["residual_reg_coef"]) * residual_reg
                    - float(self.params["entropy_coef"]) * entropy_loss
                )
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters())
                    + list(self.reward_critic.parameters())
                    + list(self.cost_critic.parameters()),
                    float(self.params["max_grad_norm"]),
                )
                self.optimizer.step()

                actor_loss_value = actor_loss.item()
                critic_loss_value = critic_loss.item()
                cost_critic_loss_value = cost_critic_loss.item()
                entropy_value = entropy_loss.item()
                residual_reg_value = residual_reg.item()

        avg_cost = costs.mean().item()
        new_lagrangian = self._lagrangian + float(self.params["lagrangian_lr"]) * (
            avg_cost - float(self.params["cost_limit"])
        )
        self._lagrangian = new_lagrangian.clamp_min(0.0).detach()

        verbose = {
            "actor_loss": actor_loss_value,
            "critic_loss": critic_loss_value,
            "cost_critic_loss": cost_critic_loss_value,
            "entropy": entropy_value,
            "residual_reg": residual_reg_value,
            "cost": avg_cost,
            "max_cost": costs.max().item(),
            "constraint_violation_rate": (costs > float(self.params["cost_limit"])).float().mean().item(),
            "lagrangian": self._lagrangian.item(),
        }
        if writer is not None:
            for key, value in verbose.items():
                writer.add_scalar(f"train/{key}", value, step)
        return verbose

    def save(self, save_dir: str):
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        torch.save({
            "actor": self.actor.state_dict(),
            "reward_critic": self.reward_critic.state_dict(),
            "cost_critic": self.cost_critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "lagrangian": self._lagrangian.detach().cpu(),
            "params": self.params,
        }, os.path.join(save_dir, "mappo_lagrangian.pt"))

    def load(self, load_dir: str):
        checkpoint = torch.load(os.path.join(load_dir, "mappo_lagrangian.pt"), map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.reward_critic.load_state_dict(checkpoint["reward_critic"])
        self.cost_critic.load_state_dict(checkpoint["cost_critic"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self._lagrangian = checkpoint["lagrangian"].to(self.device)

    def apply(self, data: Data, rand: Optional[float] = 30) -> Tensor:
        return self.act(data)
