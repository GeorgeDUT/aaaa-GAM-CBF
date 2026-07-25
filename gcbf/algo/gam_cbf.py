from typing import Optional

import numpy as np
import torch
from torch import Tensor
from torch.optim import Adam, AdamW
from torch_geometric.data import Data

from gcbf.controller import GATMFV3Controller
from gcbf.env import MultiAgentEnv

from .gcbf_plus_torch_v2 import GCBFPlusTorchV2


class GAMCBF(GCBFPlusTorchV2):
    """
    GAM-CBF: Graph Attention Mean-Field policy with decentralized CBF learning.

    This implementation follows the latest GAM-CBF design used in the paper:

    1. Residual control:
        actor(data) returns Delta u and the environment executes u_ref + Delta u.

    2. Graph attention mean-field policy:
        the actor uses edge-aware attention to aggregate local population
        statistics and predicts decentralized residual actions.

    3. Decentralized CBF learning:
        the inherited GCBF+ pipeline trains a local CBF with safe/unsafe labels
        and the one-step CBF dynamics loss.

    4. Barrier-guided residual supervision:
        the inherited nominal-centered local CBF-QP generates residual action
        targets, and the actor imitates these QP residual labels.

    5. Deployment:
        by default, a progress-aware gradient shield refines the residual action
        only when needed. Use rand < 0 for actor-only evaluation and rand <= -2
        for QP-shield evaluation.
    """

    def __init__(
        self,
        env: MultiAgentEnv,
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

        # Core CBF / GCBF+ training defaults.
        params.setdefault("alpha", 1.0)
        params.setdefault("eps", 0.02)
        params.setdefault("inner_iter", 10)
        params.setdefault("loss_safe_coef", 1.0)
        params.setdefault("loss_unsafe_coef", 1.0)
        params.setdefault("loss_h_dot_coef", 0.1)
        params.setdefault("loss_action_coef", 0.05)
        params.setdefault("loss_residual_coef", 1e-4)
        params.setdefault("target_tau", 0.5)
        params.setdefault("relax_penalty", 1e3)
        params.setdefault("qp_alpha_scale", 1.0)
        params.setdefault("qp_margin", params["eps"])
        params.setdefault("qp_every", 2)
        params.setdefault("max_qp_graphs", 8)
        params.setdefault("segment_len", 3)
        params.setdefault("horizon", params["segment_len"])
        params.setdefault("lr_cbf", 3e-4)
        params.setdefault("lr_actor", 1e-3)
        params.setdefault("max_grad_norm", 1e-3)

        # Graph attention mean-field actor defaults.
        params.setdefault("gam_hidden_dim", 128)
        params.setdefault("gam_num_heads", 4)
        params.setdefault("gam_head_dim", 32)
        params.setdefault("gam_output_scale", 0.3)
        params.setdefault("gam_attn_temperature", 1.5)
        params.setdefault("gam_gate_bias", -2.0)

        # Test-time shield defaults.
        params.setdefault("shield_lr", 0.05)
        params.setdefault("shield_max_iter", 20)
        params.setdefault("shield_noise", 0.0)
        params.setdefault("cap_shield_noise", True)
        params.setdefault("shield_action_coef", 0.01)
        params.setdefault("shield_progress_coef", 0.5)
        params.setdefault("shield_progress_margin", 0.0)
        params.setdefault("shield_nominal_relax", 0.02)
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

        # Replace the inherited GNN actor with the GAM actor.
        self.actor = GATMFV3Controller(
            num_agents=num_agents,
            node_dim=node_dim,
            edge_dim=edge_dim,
            action_dim=action_dim,
            state_dim=getattr(env, "state_dim", node_dim),
            hidden_dim=int(self.params["gam_hidden_dim"]),
            num_heads=int(self.params["gam_num_heads"]),
            head_dim=int(self.params["gam_head_dim"]),
            output_scale=float(self.params["gam_output_scale"]),
            attn_temperature=float(self.params["gam_attn_temperature"]),
            gate_bias=float(self.params["gam_gate_bias"]),
        ).to(device)
        self.optim_actor = AdamW(
            self.actor.parameters(),
            lr=float(self.params["lr_actor"]),
            weight_decay=1e-3,
        )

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
        h_curr = h.reshape(-1)
        h_next = self.cbf(data_next).reshape(-1)
        h_dot = (h_next - h_curr) / float(self._env.dt)
        violation = torch.relu(-h_dot - float(self.params["alpha"]) * h_curr)
        return violation, data_next

    @torch.no_grad()
    def act(self, data: Data) -> Tensor:
        data = data.to(self.device)
        return self._taper_residual_near_goal(data, self.actor(data)).detach()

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

    def _apply_actor_only(self, data: Data) -> Tensor:
        with torch.no_grad():
            return self.act(data.to(self.device)).detach()

    def _apply_progress_shield(self, data: Data, rand: Optional[float] = 30) -> Tensor:
        data = data.to(self.device)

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
            violation, data_next = self._cbf_violation(data, action_cat, h)
            loss_h_dot = violation.mean()
            if loss_h_dot.item() <= 0.0 or i_iter >= max_iter:
                break

            val_agent = torch.nonzero(violation)[:, 0]
            total_loss = loss_h_dot

            if val_agent.numel() > 0:
                total_loss = total_loss + float(self.params["shield_action_coef"]) * torch.mean(
                    action_cat[val_agent].pow(2).sum(dim=1)
                )

            next_goal_dist = self._goal_distance(data_next)
            if current_goal_dist is not None and next_goal_dist is not None and val_agent.numel() > 0:
                progress_violation = torch.relu(
                    next_goal_dist
                    - current_goal_dist
                    + float(self.params["shield_progress_margin"])
                )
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

        # If nominal is already safe and makes better goal progress, fall back
        # to nominal residual for that agent. This reduces large-scale deadlock.
        if current_goal_dist is not None:
            _, final_next = self._cbf_violation(data, final_action, h)
            final_goal_dist = self._goal_distance(final_next)
            nominal_goal_dist = self._goal_distance(nominal_next)
            if final_goal_dist is not None and nominal_goal_dist is not None:
                worse_than_nominal = final_goal_dist > nominal_goal_dist + 1e-4
                can_relax = nominal_violation <= float(self.params["shield_nominal_relax"])
                final_action[torch.logical_and(worse_than_nominal, can_relax)] = 0.0

        return final_action

    def apply(self, data: Data, rand: Optional[float] = 30) -> Tensor:
        """
        Test-time modes:

        rand is None or rand >= 0:
            progress-aware gradient shield.

        -2 < rand < 0:
            actor only.

        rand <= -2:
            local CBF-QP shield inherited from GCBF+.
        """
        if rand is not None and rand <= -2:
            return self._apply_qp_shield(data)

        if rand is not None and rand < 0:
            return self._apply_actor_only(data)

        return self._apply_progress_shield(data, rand=rand)

    def get_step_diagnostics(self, data: Data, action: Tensor, next_data: Optional[Data] = None) -> dict:
        with torch.no_grad():
            u_ref = data.u_ref if hasattr(data, "u_ref") else torch.zeros_like(action)
            final_action = u_ref + action
            edge_count = int(data.edge_index.shape[1]) if hasattr(data, "edge_index") else 0
            return {
                "u_ref_norm_mean": u_ref.norm(dim=1).mean().item(),
                "residual_norm_mean": action.norm(dim=1).mean().item(),
                "residual_norm_max": action.norm(dim=1).max().item(),
                "final_action_norm_mean": final_action.norm(dim=1).mean().item(),
                "edge_count": edge_count,
                "neighbor_count_mean": edge_count / max(self.num_agents, 1),
            }
