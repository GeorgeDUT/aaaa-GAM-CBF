import copy
import os
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.data import Batch, Data

from gcbf.env import MultiAgentEnv

from .base import Algorithm
from .informarl_lagr import InforMARLPolicy, InforMARLValue


class DGPPOTorch(Algorithm):
    """
    PyTorch adaptation of DGPPO for this gcbf-pytorch codebase.

    This v1 implementation keeps the existing residual-action environment
    interface and uses a GNN PPO policy with:
        - reward critic Vl
        - safety / discrete-CBF critic Vh
        - a DCBF violation penalty in the PPO advantage

    It is not a line-by-line port of the official JAX implementation. It is a
    practical baseline compatible with train.py, test.py, logging and
    checkpoints in this project.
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
            "gnn_layers": 2,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_coef": 0.2,
            "entropy_coef": 0.01,
            "value_coef": 0.5,
            "safety_value_coef": 0.5,
            "cbf_coef": 1.0,
            "cbf_alpha": 1.0,
            "cbf_gamma": 0.99,
            "cost_limit": 0.0,
            "max_grad_norm": 0.5,
            "lr": 3e-4,
            "residual_scale": 0.3,
            "action_std_init": -1.5,
            "residual_reg_coef": 0.001,
            "cost_type": "unsafe",
        }
        if hyperparams is not None:
            params.update(hyperparams)
        if batch_size is not None:
            params["mini_batch_size"] = batch_size
        self.params = params

        self._state_dim = getattr(env, "state_dim", node_dim)
        hidden_dim = int(params["hidden_dim"])
        gnn_layers = int(params["gnn_layers"])

        self.actor = InforMARLPolicy(
            self._state_dim,
            action_dim,
            edge_dim,
            hidden_dim,
            gnn_layers,
            float(params["action_std_init"]),
        ).to(device)
        self.reward_critic = InforMARLValue(
            self._state_dim, action_dim, edge_dim, hidden_dim, gnn_layers
        ).to(device)
        self.safety_critic = InforMARLValue(
            self._state_dim, action_dim, edge_dim, hidden_dim, gnn_layers
        ).to(device)

        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters())
            + list(self.reward_critic.parameters())
            + list(self.safety_critic.parameters()),
            lr=float(params["lr"]),
        )

        self._rollout: List[dict] = []
        self._last_log_prob: Optional[Tensor] = None

    def _agent_mask(self, data: Data) -> Tensor:
        mask = getattr(data, "agent_mask", None)
        if mask is None:
            return torch.ones(data.states.shape[0], dtype=torch.bool, device=data.states.device)
        return mask.bool()

    def _node_features(self, data: Data) -> Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
        states = data.states.to(self.device)
        u_ref = data.u_ref.to(self.device)
        edge_index = data.edge_index.to(self.device)
        edge_attr = data.edge_attr.to(self.device)
        agent_mask = self._agent_mask(data).to(self.device)
        batch = getattr(data, "batch", None)
        if batch is not None:
            batch = batch.to(self.device)

        u_ref_full = torch.zeros(states.shape[0], self.action_dim, device=self.device)
        u_ref_full[agent_mask] = u_ref
        node_feat = torch.cat([states, u_ref_full], dim=-1)
        return node_feat, edge_index, edge_attr, agent_mask, batch

    def _agent_features_from_node_feat(self, node_feat: Tensor, agent_mask: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        agent_feat = node_feat[agent_mask]
        state = agent_feat[:, :self._state_dim]
        u_ref = agent_feat[:, self._state_dim:self._state_dim + self.action_dim]
        return agent_feat, state, u_ref

    def _distribution(self, data: Data) -> Normal:
        node_feat, edge_index, edge_attr, agent_mask, _ = self._node_features(data)
        _, _, u_ref = self._agent_features_from_node_feat(node_feat, agent_mask)
        mean, log_std = self.actor(node_feat, edge_index, edge_attr, agent_mask, u_ref)
        lower_lim, upper_lim = self._env.action_lim
        lower_lim = lower_lim.to(self.device)
        upper_lim = upper_lim.to(self.device)
        residual_lim = (upper_lim - lower_lim) / 2.0 * float(self.params["residual_scale"])
        mean = torch.tanh(mean) * residual_lim
        return Normal(mean, log_std.exp())

    def _values(self, data: Data) -> Tuple[Tensor, Tensor]:
        node_feat, edge_index, edge_attr, agent_mask, batch = self._node_features(data)
        _, _, u_ref = self._agent_features_from_node_feat(node_feat, agent_mask)
        reward_value = self.reward_critic(node_feat, edge_index, edge_attr, agent_mask, u_ref, batch)
        safety_value = self.safety_critic(node_feat, edge_index, edge_attr, agent_mask, u_ref, batch)
        return reward_value, safety_value

    def _log_prob_entropy(self, data: Data, action: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        dist = self._distribution(data)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, dist.mean

    def _cost(self, next_data: Data) -> Tensor:
        with torch.no_grad():
            if self.params.get("cost_type", "unsafe") == "collision":
                cost = self._env.collision_mask(next_data)
            else:
                cost = self._env.unsafe_mask(next_data)
            return cost.float().to(self.device)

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

    def _safety_targets(self, costs: Tensor, safety_values: Tensor, next_safety_values: Tensor, dones: Tensor):
        gamma_h = float(self.params["cbf_gamma"])
        alpha = float(self.params["cbf_alpha"])
        nonterminal = 1.0 - dones

        # Value target: discounted future max-like unsafe signal. This trains
        # Vh as a soft safety-risk value.
        targets = torch.zeros_like(costs)
        running = torch.zeros(self.num_agents, device=self.device)
        for t in reversed(range(costs.shape[0])):
            running = torch.maximum(costs[t], gamma_h * running * nonterminal[t])
            targets[t] = running

        # Discrete-CBF violation on sampled transitions. Larger values mean
        # the sampled policy transition does not decrease safety risk enough.
        dcbf = next_safety_values * nonterminal - safety_values + alpha * safety_values + costs
        violation = torch.relu(dcbf - float(self.params["cost_limit"]))
        return targets, violation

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
            reward_values, safety_values = self._values(batch_data)
            next_reward_values, next_safety_values = self._values(batch_next_data)
            reward_values = reward_values.view(len(rollout), self.num_agents)
            safety_values = safety_values.view(len(rollout), self.num_agents)
            next_reward_values = next_reward_values.view(len(rollout), self.num_agents)
            next_safety_values = next_safety_values.view(len(rollout), self.num_agents)
            advantages, returns = self._gae(rewards, reward_values, next_reward_values, dones)
            safety_targets, dcbf_violation = self._safety_targets(
                costs, safety_values, next_safety_values, dones
            )
            dcbf_advantages = dcbf_violation.detach()
            combined_advantages = advantages - float(self.params["cbf_coef"]) * dcbf_advantages
            combined_advantages = (
                combined_advantages - combined_advantages.mean()
            ) / (combined_advantages.std() + 1e-8)

        flat_actions = actions.reshape(-1, self.action_dim)
        flat_old_log_probs = old_log_probs.reshape(-1)
        flat_advantages = combined_advantages.reshape(-1)
        flat_returns = returns.reshape(-1)
        flat_safety_targets = safety_targets.reshape(-1)

        num_samples = flat_actions.shape[0]
        mini_batch_size = min(int(self.params["mini_batch_size"]), num_samples)
        actor_loss_value = critic_loss_value = safety_loss_value = 0.0
        entropy_value = residual_reg_value = clip_frac_value = approx_kl_value = 0.0

        for _ in range(int(self.params["ppo_epochs"])):
            indices = torch.randperm(num_samples, device=self.device)
            for start in range(0, num_samples, mini_batch_size):
                mb_idx = indices[start:start + mini_batch_size]
                log_probs, entropy, action_mean = self._log_prob_entropy(batch_data, flat_actions)
                new_reward_values, new_safety_values = self._values(batch_data)

                log_ratio = log_probs[mb_idx] - flat_old_log_probs[mb_idx]
                ratio = log_ratio.exp()
                unclipped = ratio * flat_advantages[mb_idx]
                clipped = ratio.clamp(
                    1.0 - float(self.params["clip_coef"]),
                    1.0 + float(self.params["clip_coef"]),
                ) * flat_advantages[mb_idx]
                actor_loss = -torch.min(unclipped, clipped).mean()
                critic_loss = F.mse_loss(new_reward_values[mb_idx], flat_returns[mb_idx])
                safety_loss = F.mse_loss(new_safety_values[mb_idx], flat_safety_targets[mb_idx])
                entropy_loss = entropy[mb_idx].mean()
                residual_reg = action_mean[mb_idx].pow(2).mean()

                loss = (
                    actor_loss
                    + float(self.params["value_coef"]) * critic_loss
                    + float(self.params["safety_value_coef"]) * safety_loss
                    + float(self.params["residual_reg_coef"]) * residual_reg
                    - float(self.params["entropy_coef"]) * entropy_loss
                )
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.actor.parameters())
                    + list(self.reward_critic.parameters())
                    + list(self.safety_critic.parameters()),
                    float(self.params["max_grad_norm"]),
                )
                self.optimizer.step()

                actor_loss_value = actor_loss.item()
                critic_loss_value = critic_loss.item()
                safety_loss_value = safety_loss.item()
                entropy_value = entropy_loss.item()
                residual_reg_value = residual_reg.item()
                clip_frac_value = ((ratio - 1.0).abs() > float(self.params["clip_coef"])).float().mean().item()
                approx_kl_value = ((ratio - 1.0) - log_ratio).mean().item()

        verbose = {
            "actor_loss": actor_loss_value,
            "critic_loss": critic_loss_value,
            "safety_critic_loss": safety_loss_value,
            "entropy": entropy_value,
            "residual_reg": residual_reg_value,
            "cost": costs.mean().item(),
            "max_cost": costs.max().item(),
            "dcbf_violation": dcbf_violation.mean().item(),
            "dcbf_violation_max": dcbf_violation.max().item(),
            "constraint_violation_rate": (costs > float(self.params["cost_limit"])).float().mean().item(),
            "clip_fraction": clip_frac_value,
            "approx_kl": approx_kl_value,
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
            "safety_critic": self.safety_critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "params": self.params,
        }, os.path.join(save_dir, "dgppo_torch.pt"))

    def load(self, load_dir: str):
        checkpoint = torch.load(os.path.join(load_dir, "dgppo_torch.pt"), map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.reward_critic.load_state_dict(checkpoint["reward_critic"])
        self.safety_critic.load_state_dict(checkpoint["safety_critic"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])

    def apply(self, data: Data, rand: Optional[float] = 30) -> Tensor:
        return self.act(data)
