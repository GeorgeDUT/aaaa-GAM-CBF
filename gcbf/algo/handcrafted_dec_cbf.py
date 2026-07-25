import os
from typing import Optional, Tuple, List

import cvxpy as cp
import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Data

from .base import Algorithm


class HandcraftedDecCBF(Algorithm):
    """
    Decentralized handcrafted CBF-QP baseline.

    Non-learning baseline.

    It uses analytic pairwise distance CBF:

        h_ij = ||p_i - p_j||^2 - d_safe^2

    In this GCBF-PyTorch project, env.step(action) and env.forward_graph(data, action)
    use residual actions:

        full_action = env.u_ref(data) + residual_action

    Therefore this algorithm solves decentralized QP over residual actions.

    For each agent i:

        min ||r_i||^2 + relax_penalty * sum(slack)

        s.t.
            h_ij(x_next) - h_ij(x)
            + dt * alpha * h_ij(x)
            >= dt * eps

    The constraint is linearized around residual = 0, i.e., around the nominal
    controller u_ref.

    If autograd from next position to residual action is unavailable, this file
    automatically falls back to finite-difference linearization.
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
        )

        self.batch_size = batch_size

        if params is None:
            params = {}

        self.params = params

        self.params.setdefault("alpha", 1.0)
        self.params.setdefault("eps", 0.02)
        self.params.setdefault("relax_penalty", 1e3)

        # For SimpleCar, physical position is usually state[:, 0:2].
        self.params.setdefault("pos_dims", [0, 1])

        # If env has car_radius=0.05, default d_safe = 0.1.
        self.params.setdefault("d_safe", self._infer_default_d_safe())

        # CBF active radius.
        self.params.setdefault("cbf_radius", self._infer_default_cbf_radius())

        # Finite difference step if autograd is unavailable.
        self.params.setdefault("finite_diff_eps", 1e-3)

        # If all constraints are satisfied by residual=0, skip QP.
        self.params.setdefault("skip_qp_if_nominal_safe", True)

        # Solver.
        self.params.setdefault("solver", "OSQP")
        self.params.setdefault("max_iter", 10000)

    def _infer_default_d_safe(self) -> float:
        for name in [
            "car_radius",
            "_car_radius",
            "agent_radius",
            "_agent_radius",
            "radius",
            "_radius",
        ]:
            if hasattr(self._env, name):
                val = getattr(self._env, name)
                try:
                    return float(2.0 * val)
                except Exception:
                    pass

        return 0.10

    def _infer_default_cbf_radius(self) -> float:
        for name in [
            "comm_radius",
            "_comm_radius",
            "communication_radius",
            "_communication_radius",
        ]:
            if hasattr(self._env, name):
                val = getattr(self._env, name)
                try:
                    return float(val)
                except Exception:
                    pass

        return 1.0

    def _get_feature(self, data: Data) -> Tensor:
        """
        Network feature. Used only as fallback.
        """
        if hasattr(data, "x"):
            return data.x
        if hasattr(data, "states"):
            return data.states
        raise AttributeError("Data must have either data.x or data.states.")

    def _get_physical_state(self, data: Data) -> Tensor:
        """
        Physical state used by handcrafted CBF.

        Important:
            Prefer data.states over data.x.

        In GCBF-PyTorch, data.x is usually graph input feature and may not
        preserve differentiability to action after env.forward_graph().
        """
        if hasattr(data, "states"):
            return data.states
        if hasattr(data, "x"):
            return data.x
        raise AttributeError("Data must have either data.states or data.x.")

    def _get_agent_mask(self, data: Data, num_nodes: int) -> Tensor:
        if hasattr(data, "agent_mask"):
            return data.agent_mask.bool()

        return torch.ones(
            num_nodes,
            dtype=torch.bool,
            device=self._get_physical_state(data).device,
        )

    def _get_agent_positions(self, data: Data) -> Tensor:
        """
        Return agent positions [N, 2].

        Prefer physical states.
        """
        state = self._get_physical_state(data)
        num_nodes = state.shape[0]
        agent_mask = self._get_agent_mask(data, num_nodes)

        pos_dims = self.params["pos_dims"]
        pos = state[agent_mask][:, pos_dims]

        if pos.shape[0] != self.num_agents:
            pos = state[: self.num_agents, pos_dims]

        return pos

    def _as_action_limit_tensor(self, value, dtype: torch.dtype) -> Tensor:
        if torch.is_tensor(value):
            out = value.to(device=self.device, dtype=dtype)
        else:
            out = torch.as_tensor(value, device=self.device, dtype=dtype)

        if out.numel() == 1:
            out = out.repeat(self.action_dim)

        return out.reshape(1, -1)

    def _get_action_limits(self, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        action_lim = self._env.action_lim

        if callable(action_lim):
            lower_lim, upper_lim = action_lim()
        else:
            lower_lim, upper_lim = action_lim

        lower_lim = self._as_action_limit_tensor(lower_lim, dtype=dtype)
        upper_lim = self._as_action_limit_tensor(upper_lim, dtype=dtype)

        return lower_lim, upper_lim

    def _residual_action_bounds(self, data: Data) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert full-action bounds to residual-action bounds.

        full_action = u_ref + residual
        """
        with torch.no_grad():
            data = data.to(self.device)
            state = self._get_physical_state(data)
            dtype = state.dtype

            u_ref = self._env.u_ref(data)

            lower_lim, upper_lim = self._get_action_limits(dtype=dtype)

            lower_res = lower_lim - u_ref
            upper_res = upper_lim - u_ref

        return (
            lower_res.detach().cpu().numpy(),
            upper_res.detach().cpu().numpy(),
        )

    def _build_neighbor_pairs(self, pos: Tensor) -> List[Tuple[int, int]]:
        """
        Build local neighbor pairs according to cbf_radius.

        Returns undirected pairs (i, j), i < j.
        """
        n = pos.shape[0]
        cbf_radius = float(self.params["cbf_radius"])

        pairs = []

        with torch.no_grad():
            dist = torch.cdist(pos.detach(), pos.detach())

            for i in range(n):
                for j in range(i + 1, n):
                    if dist[i, j] <= cbf_radius:
                        pairs.append((i, j))

        return pairs

    def _maybe_add_communication_links(self, data: Data) -> Data:
        if hasattr(self._env, "add_communication_links"):
            return self._env.add_communication_links(data)
        return data

    def _pair_h_from_pos(self, pos: Tensor, i: int, j: int) -> Tensor:
        d_safe = float(self.params["d_safe"])
        p_ij = pos[i] - pos[j]
        return torch.sum(p_ij * p_ij) - d_safe ** 2

    def _pair_h_next(
        self,
        data: Data,
        residual: Tensor,
        i: int,
        j: int,
        use_new_links: bool = True,
    ) -> Tensor:
        """
        Compute h_ij at next state under residual action.
        """
        next_data = self._env.forward_graph(data, residual)

        if use_new_links:
            next_data = self._maybe_add_communication_links(next_data)

        pos_next = self._get_agent_positions(next_data)
        return self._pair_h_from_pos(pos_next, i, j)

    def _finite_difference_pair_grad(
        self,
        data: Data,
        residual0: Tensor,
        i: int,
        j: int,
    ) -> Tensor:
        """
        Fallback linearization by finite difference.

        Returns:
            grad_all: [N, action_dim]
        """
        fd_eps = float(self.params["finite_diff_eps"])

        with torch.no_grad():
            base = self._pair_h_next(
                data,
                residual0.detach(),
                i,
                j,
                use_new_links=True,
            ).detach()

            grad_all = torch.zeros_like(residual0)

            # Only i and j are relevant for pairwise CBF.
            for agent_id in [i, j]:
                for k in range(self.action_dim):
                    residual_p = residual0.detach().clone()
                    residual_p[agent_id, k] += fd_eps

                    val_p = self._pair_h_next(
                        data,
                        residual_p,
                        i,
                        j,
                        use_new_links=True,
                    ).detach()

                    grad_all[agent_id, k] = (val_p - base) / fd_eps

        return grad_all

    def _linearize_pair_constraints(
        self,
        data: Data,
    ) -> List[List[Tuple[np.ndarray, float]]]:
        """
        Build decentralized linear CBF constraints.

        For each agent i, returns a list of constraints:

            A_i @ r_i >= b_i

        where r_i is the residual action of agent i.

        Neighbor residuals are assumed to be zero. This makes the QP
        decentralized.
        """
        data = data.to(self.device)

        with torch.enable_grad():
            pos = self._get_agent_positions(data)

            n = pos.shape[0]
            a_dim = self.action_dim

            alpha = float(self.params["alpha"])
            eps = float(self.params["eps"])
            dt = float(self._env.dt)

            pairs = self._build_neighbor_pairs(pos)

            constraints_per_agent: List[List[Tuple[np.ndarray, float]]] = [
                [] for _ in range(n)
            ]

            if len(pairs) == 0:
                return constraints_per_agent

            # residual0 = 0 means nominal controller.
            residual0 = torch.zeros(
                n,
                a_dim,
                device=self.device,
                dtype=pos.dtype,
                requires_grad=True,
            )

            for i, j in pairs:
                h_ij = self._pair_h_from_pos(pos, i, j)

                h_ij_next = self._pair_h_next(
                    data,
                    residual0,
                    i,
                    j,
                    use_new_links=True,
                )

                # Try autograd first.
                if h_ij_next.requires_grad:
                    grad_all = torch.autograd.grad(
                        h_ij_next,
                        residual0,
                        retain_graph=True,
                        allow_unused=True,
                    )[0]

                    if grad_all is None:
                        grad_all = self._finite_difference_pair_grad(
                            data,
                            residual0,
                            i,
                            j,
                        )
                else:
                    # Fallback when env.forward_graph or state extraction detaches.
                    grad_all = self._finite_difference_pair_grad(
                        data,
                        residual0,
                        i,
                        j,
                    )

                # Constraint:
                #
                # h_next(0) + grad_i @ r_i - h
                # + dt * alpha * h
                # >= dt * eps
                #
                # grad_i @ r_i >= dt * eps - (h_next(0)-h) - dt*alpha*h
                b = (
                    dt * eps
                    - (h_ij_next.detach() - h_ij.detach())
                    - dt * alpha * h_ij.detach()
                )

                # Decentralized approximation:
                # agent i treats j as nominal,
                # agent j treats i as nominal.
                a_i = grad_all[i].detach().cpu().numpy()
                a_j = grad_all[j].detach().cpu().numpy()

                b_np = float(b.detach().cpu().item())

                constraints_per_agent[i].append((a_i, b_np))
                constraints_per_agent[j].append((a_j, b_np))

            return constraints_per_agent

    def _solve_agent_qp(
        self,
        constraints_i: List[Tuple[np.ndarray, float]],
        lower_i: np.ndarray,
        upper_i: np.ndarray,
        dtype: torch.dtype,
    ) -> Tensor:
        """
        Solve one agent's local CBF-QP.

        Variable:
            r_i: [action_dim]

        Objective:
            min ||r_i||^2 + relax_penalty * sum(slack)

        Constraints:
            A_k @ r_i + slack_k >= b_k
            lower_i <= r_i <= upper_i
        """
        a_dim = self.action_dim

        if len(constraints_i) == 0:
            return torch.zeros(
                a_dim,
                device=self.device,
                dtype=dtype,
            )

        # If residual=0 already satisfies all constraints, skip QP.
        if bool(self.params["skip_qp_if_nominal_safe"]):
            all_satisfied = True

            for _, b_k in constraints_i:
                if b_k > 0.0:
                    all_satisfied = False
                    break

            if all_satisfied:
                return torch.zeros(
                    a_dim,
                    device=self.device,
                    dtype=dtype,
                )

        r = cp.Variable(a_dim)
        slack = cp.Variable(len(constraints_i), nonneg=True)

        qp_constraints = [
            r >= lower_i,
            r <= upper_i,
        ]

        for k, (a_k, b_k) in enumerate(constraints_i):
            qp_constraints.append(a_k @ r + slack[k] >= b_k)

        objective = cp.Minimize(
            cp.sum_squares(r)
            + float(self.params["relax_penalty"]) * cp.sum(slack)
        )

        problem = cp.Problem(objective, qp_constraints)

        try:
            solver_name = str(self.params["solver"]).upper()

            if solver_name == "OSQP":
                problem.solve(
                    solver=cp.OSQP,
                    warm_start=True,
                    verbose=False,
                    max_iter=int(self.params["max_iter"]),
                )
            else:
                problem.solve(
                    warm_start=True,
                    verbose=False,
                )

            if r.value is None:
                raise RuntimeError("local QP failed: r.value is None")

            r_np = np.asarray(r.value, dtype=np.float32)

        except Exception:
            # Fallback:
            # residual = 0 means using nominal controller.
            r_np = np.zeros(a_dim, dtype=np.float32)

        return torch.tensor(
            r_np,
            device=self.device,
            dtype=dtype,
        )

    def apply(self, data: Data, rand: Optional[float] = 30) -> Tensor:
        """
        Return decentralized handcrafted CBF-QP residual action.

        Modes:
            default:
                handcrafted decentralized CBF-QP

            rand < 0:
                nominal only, residual = 0
        """
        data = data.to(self.device)

        state = self._get_physical_state(data)
        dtype = state.dtype

        # Ablation: nominal only.
        if rand is not None and rand < 0:
            return torch.zeros(
                self.num_agents,
                self.action_dim,
                device=self.device,
                dtype=dtype,
            )

        with torch.enable_grad():
            constraints_per_agent = self._linearize_pair_constraints(data)

        lower_res, upper_res = self._residual_action_bounds(data)

        residual_actions = []

        for i in range(self.num_agents):
            r_i = self._solve_agent_qp(
                constraints_i=constraints_per_agent[i],
                lower_i=lower_res[i],
                upper_i=upper_res[i],
                dtype=dtype,
            )
            residual_actions.append(r_i)

        return torch.stack(residual_actions, dim=0).detach()

    def act(self, data: Data) -> Tensor:
        return self.apply(data)

    def step(self, data: Data, prob: float) -> Tensor:
        return self.apply(data)

    def is_update(self, step: int) -> bool:
        return False

    def update(self, step: int, writer=None) -> dict:
        return {
            "acc/safe": 0.0,
            "acc/unsafe": 0.0,
            "acc/derivative": 0.0,
        }

    def save(self, save_dir: str):
        if not os.path.exists(save_dir):
            os.mkdir(save_dir)

    def load(self, load_dir: str):
        return