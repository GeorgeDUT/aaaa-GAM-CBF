from typing import Optional

import numpy as np
import torch
from torch import Tensor
from torch.optim import Adam
from torch_geometric.data import Data

from .gatmf_gcbf_v3 import GATMFGCBFV3


class GATMFGCBFV4(GATMFGCBFV3):
    """
    GATMF-GCBF v4.

    v4 keeps the v3 actor and CBF training pipeline, but makes test-time
    shielding progress-aware. The shield still enforces the CBF derivative
    condition, while softly preferring residual actions that stay close to the
    nominal controller and reduce distance to the goal.
    """

    def __init__(
        self,
        env,
        num_agents: int,
        node_dim: int,
        edge_dim: int,
        action_dim: int,
        device: torch.device,
        batch_size: int = 500,
        params: Optional[dict] = None,
    ):
        if params is None:
            params = {}
        params.setdefault("loss_action_coef", 0.02)
        params.setdefault("gatmf_output_scale", 0.3)
        params.setdefault("gatmf_gate_bias", -2.0)
        params.setdefault("goal_taper_radius", 0.12)
        params.setdefault("goal_taper_min", 0.0)

        super().__init__(
            env=env,
            num_agents=num_agents,
            node_dim=node_dim,
            edge_dim=edge_dim,
            action_dim=action_dim,
            device=device,
            batch_size=batch_size,
            params=params,
        )
        self.params.setdefault("shield_action_coef", 0.01)
        self.params.setdefault("shield_progress_coef", 0.5)
        self.params.setdefault("shield_progress_margin", 0.0)
        self.params.setdefault("shield_nominal_relax", 0.02)

    def _agent_states(self, data: Data) -> Tensor:
        if hasattr(data, "agent_mask"):
            return data.states[data.agent_mask]
        return data.states

    def _goal_distance(self, data: Data) -> Optional[Tensor]:
        goal = getattr(self._env, "_goal", None)
        if goal is None:
            return None
        states = self._agent_states(data)
        if states.shape[0] != goal.shape[0]:
            return None
        pos_dim = 3 if states.shape[1] >= 6 and goal.shape[1] >= 3 else min(2, goal.shape[1])
        return torch.norm(states[:, :pos_dim] - goal[:, :pos_dim], dim=1)

    def _taper_residual_near_goal(self, data: Data, action: Tensor) -> Tensor:
        goal_dist = self._goal_distance(data)
        if goal_dist is None:
            return action
        dist2goal = float(getattr(self._env, "_params", {}).get("dist2goal", 0.0))
        taper_radius = max(float(self.params["goal_taper_radius"]), dist2goal + 1e-6)
        scale = (goal_dist - dist2goal) / (taper_radius - dist2goal)
        scale = scale.clamp(float(self.params["goal_taper_min"]), 1.0).unsqueeze(-1)
        return action * scale

    def _cbf_violation(self, data: Data, action: Tensor, h: Tensor) -> tuple[Tensor, Data]:
        data_next = self._maybe_add_communication_links(self._env.forward_graph(data, action))
        h_next = self.cbf(data_next)
        h_dot = (h_next - h) / self._env.dt
        return torch.relu(-h_dot - self.params["alpha"] * h), data_next

    @torch.no_grad()
    def act(self, data: Data) -> Tensor:
        return self._taper_residual_near_goal(data, self.actor(data))

    @torch.no_grad()
    def step(self, data: Data, prob: float) -> Tensor:
        action = self.act(data)
        if np.random.rand() < prob:
            action = torch.zeros_like(action)
        is_safe = True
        if torch.any(self._env.unsafe_mask(data)):
            is_safe = not is_safe
        self.buffer.append(data, is_safe)
        return action

    def get_step_diagnostics(self, data: Data, action: Tensor, next_data: Optional[Data] = None) -> dict:
        with torch.no_grad():
            u_ref = data.u_ref if hasattr(data, 'u_ref') else torch.zeros_like(action)
            final_action = u_ref + action
            edge_count = int(data.edge_index.shape[1]) if hasattr(data, 'edge_index') else 0
            return {
                'u_ref_norm_mean': u_ref.norm(dim=1).mean().item(),
                'residual_norm_mean': action.norm(dim=1).mean().item(),
                'residual_norm_max': action.norm(dim=1).max().item(),
                'final_action_norm_mean': final_action.norm(dim=1).mean().item(),
                'edge_count': edge_count,
                'neighbor_count_mean': edge_count / max(self.num_agents, 1),
            }

    def apply(self, data: Data, rand: Optional[float] = 30) -> Tensor:
        data = data.to(self.device)
        if rand is not None and rand < 0:
            with torch.no_grad():
                return self.act(data).detach()

        lr = float(self.params["shield_lr"])
        max_iter = int(self.params["shield_max_iter"])
        rand_eff = 0.0 if rand is None else float(rand)
        if bool(self.params["cap_shield_noise"]):
            rand_eff = min(max(rand_eff, 0.0), float(self.params["shield_noise"]))

        h = self.cbf(data).detach()
        actor_action = self.act(data).detach()
        nominal = torch.zeros_like(actor_action)
        current_goal_dist = self._goal_distance(data)

        nominal_violation, nominal_next = self._cbf_violation(data, nominal, h)
        nominal_safe = nominal_violation <= float(self.params["shield_nominal_relax"])
        action = actor_action.clone()
        action[nominal_safe] = nominal[nominal_safe]

        actions = [a.detach().clone().requires_grad_(True) for a in torch.split(action, 1, dim=0)]
        optimizers = [Adam((actions[i],), lr=lr) for i in range(self.num_agents)]

        i_iter = 0
        while True:
            action_cat = torch.cat(actions, dim=0)
            max_val_h_dot, data_next = self._cbf_violation(data, action_cat, h)
            loss_h_dot = torch.mean(max_val_h_dot)
            if loss_h_dot.item() <= 0.0 or i_iter >= max_iter:
                break

            val_agent = torch.nonzero(max_val_h_dot)[:, 0]
            total_loss = loss_h_dot

            if val_agent.numel() > 0:
                total_loss = total_loss + float(self.params["shield_action_coef"]) * torch.mean(
                    action_cat[val_agent].pow(2).sum(dim=1)
                )

            next_goal_dist = self._goal_distance(data_next)
            if current_goal_dist is not None and next_goal_dist is not None:
                progress_violation = torch.relu(
                    next_goal_dist
                    - current_goal_dist
                    + float(self.params["shield_progress_margin"])
                )
                if val_agent.numel() > 0:
                    total_loss = total_loss + float(self.params["shield_progress_coef"]) * torch.mean(
                        progress_violation[val_agent]
                    )

            for i_agent in val_agent:
                optimizers[i_agent].zero_grad(set_to_none=True)
            total_loss.backward()

            for i_agent in val_agent:
                optimizers[i_agent].step()
                if actions[i_agent].grad is not None and rand_eff > 0:
                    with torch.no_grad():
                        actions[i_agent] -= (
                            rand_eff
                            * lr
                            * torch.randn_like(actions[i_agent].grad)
                            * actions[i_agent].grad
                        )
                actions[i_agent] = actions[i_agent].detach().clone().requires_grad_(True)
                optimizers[i_agent] = Adam((actions[i_agent],), lr=lr)
            i_iter += 1

        final_action = torch.cat(actions, dim=0).detach()
        final_violation, final_next = self._cbf_violation(data, final_action, h)

        if current_goal_dist is not None:
            final_goal_dist = self._goal_distance(final_next)
            nominal_goal_dist = self._goal_distance(nominal_next)
            if final_goal_dist is not None and nominal_goal_dist is not None:
                worse_than_nominal = final_goal_dist > nominal_goal_dist + 1e-4
                can_relax = nominal_violation <= float(self.params["shield_nominal_relax"])
                final_action[torch.logical_and(worse_than_nominal, can_relax)] = 0.0

        return final_action
