import csv
import os
from typing import Optional

import torch
from torch import Tensor
from torch_geometric.data import Data

from .gatmf_gcbf_v3 import GATMFGCBFV3


class GATMFGCBFV4Test(GATMFGCBFV3):
    """
    Diagnostic wrapper for GATMF-GCBF.

    It keeps the v3 actor/shield behavior, but records how the learned residual
    relates to the nominal controller u_ref at every test step. This is meant
    for comparing the same checkpoint under n=32/64/128.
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
        self._diag_dir = None
        self._diag_path = None
        self._diag_episode = 0
        self._diag_step = 0
        self._diag_header_written = False

    def set_diagnostic_path(self, base_path: str):
        self._diag_dir = os.path.join(base_path, "diagnostics")
        os.makedirs(self._diag_dir, exist_ok=True)
        self._diag_path = os.path.join(
            self._diag_dir,
            f"gatmf_gcbf_v4_test_n{self.num_agents}_residual_diagnostics.csv",
        )
        self._diag_header_written = os.path.exists(self._diag_path) and os.path.getsize(self._diag_path) > 0

    def start_diagnostic_episode(self, episode: int):
        self._diag_episode = int(episode)
        self._diag_step = 0

    def finish_diagnostics(self):
        if self._diag_path is not None:
            print(f"> Residual diagnostics written to: {self._diag_path}")

    def _agent_states(self, data: Data) -> Tensor:
        if hasattr(data, "agent_mask"):
            return data.states[data.agent_mask.bool()]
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

    def _degree(self, data: Data) -> Tensor:
        edge_index = getattr(data, "edge_index", None)
        if edge_index is None or edge_index.numel() == 0:
            return torch.zeros(self.num_agents, device=self.device)

        dst = edge_index[1]
        deg_all = torch.zeros(data.states.shape[0], device=self.device)
        deg_all.scatter_add_(0, dst, torch.ones_like(dst, dtype=deg_all.dtype))
        if hasattr(data, "agent_mask"):
            return deg_all[data.agent_mask.bool()]
        return deg_all

    def _min_distance(self, data: Data) -> Tensor:
        states = self._agent_states(data)
        all_states = data.states
        pos_dim = 3 if states.shape[1] >= 6 else min(2, states.shape[1])
        dist = torch.norm(states[:, None, :pos_dim] - all_states[None, :, :pos_dim], dim=-1)
        if hasattr(data, "agent_mask"):
            agent_idx = torch.nonzero(data.agent_mask.bool(), as_tuple=False).squeeze(-1)
            dist[torch.arange(agent_idx.shape[0], device=dist.device), agent_idx] = 1e6
        else:
            dist.fill_diagonal_(1e6)
        return dist.min(dim=1).values

    def _summary(self, x: Tensor, q: float) -> float:
        if x.numel() == 0:
            return float("nan")
        return float(torch.quantile(x.detach().float().cpu(), q).item())

    def _mean(self, x: Tensor) -> float:
        if x.numel() == 0:
            return float("nan")
        return float(x.detach().float().mean().cpu().item())

    def _max(self, x: Tensor) -> float:
        if x.numel() == 0:
            return float("nan")
        return float(x.detach().float().max().cpu().item())

    def _min(self, x: Tensor) -> float:
        if x.numel() == 0:
            return float("nan")
        return float(x.detach().float().min().cpu().item())

    def _log_diagnostics(self, data: Data, actor_residual: Tensor, applied_residual: Tensor):
        if self._diag_path is None:
            return

        eps = 1e-8
        u_ref = data.u_ref.to(actor_residual.device)
        res_norm = torch.norm(actor_residual, dim=1)
        u_ref_norm = torch.norm(u_ref, dim=1)
        applied_norm = torch.norm(applied_residual, dim=1)

        cos = torch.sum(actor_residual * u_ref, dim=1) / (res_norm * u_ref_norm + eps)
        applied_cos = torch.sum(applied_residual * u_ref, dim=1) / (applied_norm * u_ref_norm + eps)
        ratio = res_norm / (u_ref_norm + eps)
        applied_ratio = applied_norm / (u_ref_norm + eps)

        goal_dist = self._goal_distance(data)
        if goal_dist is None:
            goal_dist = torch.empty(0, device=actor_residual.device)
            near_goal = torch.zeros(self.num_agents, dtype=torch.bool, device=actor_residual.device)
        else:
            dist2goal = float(getattr(self._env, "_params", {}).get("dist2goal", 0.0))
            near_goal_radius = float(self.params.get("diag_near_goal_radius", dist2goal + 0.08))
            near_goal = goal_dist <= near_goal_radius

        deg = self._degree(data)
        min_dist = self._min_distance(data)

        row = {
            "episode": self._diag_episode,
            "step": self._diag_step,
            "num_agents": self.num_agents,
            "res_norm_mean": self._mean(res_norm),
            "res_norm_p90": self._summary(res_norm, 0.90),
            "res_norm_max": self._max(res_norm),
            "u_ref_norm_mean": self._mean(u_ref_norm),
            "u_ref_norm_p90": self._summary(u_ref_norm, 0.90),
            "u_ref_norm_max": self._max(u_ref_norm),
            "res_u_ref_ratio_mean": self._mean(ratio),
            "res_u_ref_ratio_p90": self._summary(ratio, 0.90),
            "res_u_ref_ratio_max": self._max(ratio),
            "cos_mean": self._mean(cos),
            "cos_p10": self._summary(cos, 0.10),
            "cos_min": self._min(cos),
            "anti_frac_cos_lt_neg_0_5": self._mean((cos < -0.5).float()),
            "opposite_frac_cos_lt_0": self._mean((cos < 0.0).float()),
            "orthogonal_frac_abs_cos_lt_0_2": self._mean((torch.abs(cos) < 0.2).float()),
            "same_dir_frac_cos_gt_0_5": self._mean((cos > 0.5).float()),
            "near_goal_frac": self._mean(near_goal.float()),
            "near_goal_anti_frac": self._mean((torch.logical_and(near_goal, cos < 0.0)).float()),
            "near_goal_ratio_mean": self._mean(ratio[near_goal]) if near_goal.any() else float("nan"),
            "goal_dist_mean": self._mean(goal_dist),
            "goal_dist_p90": self._summary(goal_dist, 0.90),
            "goal_dist_max": self._max(goal_dist),
            "degree_mean": self._mean(deg),
            "degree_max": self._max(deg),
            "min_dist_mean": self._mean(min_dist),
            "min_dist_min": self._min(min_dist),
            "applied_res_norm_mean": self._mean(applied_norm),
            "applied_res_u_ref_ratio_mean": self._mean(applied_ratio),
            "applied_cos_mean": self._mean(applied_cos),
        }

        with open(self._diag_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not self._diag_header_written:
                writer.writeheader()
                self._diag_header_written = True
            writer.writerow(row)

        self._diag_step += 1

    def apply(self, data: Data, rand: Optional[float] = 30) -> Tensor:
        data = data.to(self.device)
        with torch.no_grad():
            actor_residual = self.actor(data).detach()

        applied_residual = super().apply(data, rand=rand).detach()
        self._log_diagnostics(data, actor_residual, applied_residual)
        return applied_residual
