import copy
import os
from typing import List, Optional, Tuple

import cvxpy as cp
import numpy as np
import torch
from torch import Tensor
from torch.optim import Adam, AdamW
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.data import Batch, Data

from .gcbf import GCBF


class GCBFPlusTorchV2(GCBF):
    """
    Practical PyTorch GCBF+ v2 for MIT-REALM/gcbf-pytorch.

    This version combines:

    1. Original GCBF-PyTorch engineering details:
        - uses original CBFGNN and GNNController from GCBF
        - samples short trajectory segments like original GCBF
        - uses add_communication_links() for next-state h_dot training
        - provides original GCBF-style online gradient shield in apply()

    2. Official GCBF+ ideas:
        - target CBF network cbf_tgt
        - horizon-safe label
        - nominal-centered CBF-QP label
        - actor imitates QP action label

    Important:
        In this GCBF-PyTorch project, env.forward_graph(data, action)
        and env.step(action) internally execute:

            full_action = residual_action + env.u_ref(data)

        Therefore:
            actor(data) returns residual action.
            QP also solves residual action.
            residual = 0 means using nominal controller u_ref.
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

        # ---------------------------------------------------------
        # Hyperparameters
        # ---------------------------------------------------------
        self.params.setdefault("alpha", 1.0)
        self.params.setdefault("eps", 0.02)
        self.params.setdefault("inner_iter", 10)

        # Original GCBF-PyTorch uses larger learning rates and works well.
        # Official GCBF+ uses smaller AdamW rates, but in this PyTorch port
        # larger rates are much more effective for SimpleCar.
        self.params["lr_cbf"] = float(self.params.get("lr_cbf", 3e-4))
        self.params["lr_actor"] = float(self.params.get("lr_actor", 1e-3))

        self.params.setdefault("max_grad_norm", 1e-3)

        self.params.setdefault("loss_unsafe_coef", 1.0)
        self.params.setdefault("loss_safe_coef", 1.0)

        # Original GCBF-PyTorch default is 0.1 and often works better here.
        self.params["loss_h_dot_coef"] = float(self.params.get("loss_h_dot_coef", 0.1))

        # GCBF+ action imitation. This must be stronger than official default
        # because we subsample QP labels for CPU practicality.
        self.params["loss_action_coef"] = float(self.params.get("loss_action_coef", 0.05))

        # Keep a tiny original-GCBF residual regularizer.
        self.params["loss_residual_coef"] = float(self.params.get("loss_residual_coef", 1e-4))

        # Target CBF update.
        self.params["target_tau"] = float(self.params.get("target_tau", 0.5))

        # QP configuration.
        self.params["relax_penalty"] = float(self.params.get("relax_penalty", 1e3))

        # Make QP constraint consistent with training h_dot loss:
        #     h_next - h + dt * alpha * h >= dt * eps
        self.params["qp_alpha_scale"] = float(self.params.get("qp_alpha_scale", 1.0))
        self.params["qp_margin"] = float(self.params.get("qp_margin", self.params["eps"]))

        # Use original-GCBF-like short segments for stable training.
        # If you want a more official GCBF+ horizon, try segment_len=8/horizon=8.
        self.params["segment_len"] = int(self.params.get("segment_len", 3))
        self.params["horizon"] = int(self.params.get("horizon", self.params["segment_len"]))

        # QP label frequency. This is counted by update calls, not env steps.
        self.params["qp_every"] = int(self.params.get("qp_every", 2))
        self.params["max_qp_graphs"] = int(self.params.get("max_qp_graphs", 8))

        # Test-time shield config.
        self.params["shield_lr"] = float(self.params.get("shield_lr", 0.1))
        self.params["shield_max_iter"] = int(self.params.get("shield_max_iter", 30))

        self._update_counter = 0

        # ---------------------------------------------------------
        # Optimizers
        # ---------------------------------------------------------
        # AdamW follows official GCBF+ spirit; the learning rates follow
        # the original PyTorch GCBF scale.
        self.optim_cbf = AdamW(
            self.cbf.parameters(),
            lr=self.params["lr_cbf"],
            weight_decay=1e-3,
        )
        self.optim_actor = AdamW(
            self.actor.parameters(),
            lr=self.params["lr_actor"],
            weight_decay=1e-3,
        )

        # ---------------------------------------------------------
        # Target CBF network
        # ---------------------------------------------------------
        self.cbf_tgt = copy.deepcopy(self.cbf).to(device)
        self.cbf_tgt.eval()

        for p in self.cbf_tgt.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def _soft_update_target(self):
        tau = float(self.params["target_tau"])
        for p_tgt, p in zip(self.cbf_tgt.parameters(), self.cbf.parameters()):
            p_tgt.data.mul_(1.0 - tau)
            p_tgt.data.add_(tau * p.data)

    def _sample_graphs_like_original_gcbf(self) -> List[Data]:
        """
        Use original GCBF-PyTorch sampling style.

        Original GCBF uses:
            seg_len = 3
            if no memory:
                buffer.sample(batch_size // 5, seg_len)
            else:
                current + memory samples
        """
        seg_len = int(self.params["segment_len"])

        if self.memory.size == 0:
            graph_list = self.buffer.sample(self.batch_size // 5, seg_len)
        else:
            curr_graphs = self.buffer.sample(
                self.batch_size // 10,
                seg_len,
                True,
            )
            prev_graphs = self.memory.sample(
                self.batch_size // 5 - self.batch_size // 10,
                seg_len,
                True,
            )
            graph_list = curr_graphs + prev_graphs

        return graph_list

    def _horizon_safe_mask_from_flat_unsafe(
        self,
        unsafe_flat: Tensor,
        num_graphs: int,
    ) -> Tensor:
        """
        Compute horizon-safe mask from flat unsafe mask.

        unsafe_flat: [num_graphs * N]
        return: [num_graphs * N]

        This assumes graph_list is a concatenation of trajectory segments with
        length self.params["segment_len"], which matches Buffer.sample(..., seg_len).
        """
        seg_len = int(self.params["segment_len"])
        horizon = int(self.params["horizon"])

        if num_graphs % seg_len != 0:
            # Fallback: if grouping is uncertain, use current safe labels only.
            return torch.logical_not(unsafe_flat)

        num_segments = num_graphs // seg_len

        unsafe_seq = unsafe_flat.reshape(
            num_segments,
            seg_len,
            self.num_agents,
        )

        safe_seq = torch.ones_like(unsafe_seq, dtype=torch.bool)

        for t in range(seg_len):
            end = min(seg_len, t + horizon)
            future_unsafe = unsafe_seq[:, t:end, :].any(dim=1)
            safe_seq[:, t, :] = ~future_unsafe

        # Avoid safe/unsafe conflict.
        safe_seq = torch.logical_and(safe_seq, ~unsafe_seq)

        return safe_seq.reshape(-1)

    def _as_action_limit_tensor(self, value, dtype: torch.dtype) -> Tensor:
        if torch.is_tensor(value):
            return value.to(device=self.device, dtype=dtype)
        return torch.as_tensor(value, device=self.device, dtype=dtype)

    def _get_action_limits(self, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        action_lim = self._env.action_lim

        if callable(action_lim):
            lower_lim, upper_lim = action_lim()
        else:
            lower_lim, upper_lim = action_lim

        lower_lim = self._as_action_limit_tensor(
            lower_lim,
            dtype=dtype,
        ).reshape(1, -1)

        upper_lim = self._as_action_limit_tensor(
            upper_lim,
            dtype=dtype,
        ).reshape(1, -1)

        return lower_lim, upper_lim

    def _residual_action_bounds(self, graph: Data) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert full-action bounds to residual-action bounds.

        full_action = u_ref + residual
        """
        with torch.no_grad():
            graph = graph.to(self.device)
            u_ref = self._env.u_ref(graph)

            lower_lim, upper_lim = self._get_action_limits(
                dtype=graph.x.dtype if hasattr(graph, "x") else graph.states.dtype,
            )

            lower_res = (lower_lim - u_ref).reshape(-1)
            upper_res = (upper_lim - u_ref).reshape(-1)

        return (
            lower_res.detach().cpu().numpy(),
            upper_res.detach().cpu().numpy(),
        )

    def _maybe_add_communication_links(self, graph: Data) -> Data:
        """
        Original GCBF-PyTorch recomputes communication links at next state.
        Keep this as a safe helper.
        """
        if hasattr(self._env, "add_communication_links"):
            return self._env.add_communication_links(graph)
        return graph

    def _next_graph_with_new_links(self, graph: Data, action: Tensor) -> Data:
        graph_next = self._env.forward_graph(graph, action)
        graph_next = self._maybe_add_communication_links(graph_next)
        return graph_next

    def _batch_next_graphs_with_new_links(
        self,
        graph_list: List[Data],
        actions: Tensor,
    ) -> Batch:
        next_graphs = []

        for i_graph, this_graph in enumerate(graph_list):
            this_action = actions[
                i_graph * self.num_agents: (i_graph + 1) * self.num_agents
            ]
            this_graph = this_graph.to(self.device)
            this_graph_next = self._next_graph_with_new_links(
                this_graph,
                this_action,
            )
            next_graphs.append(this_graph_next)

        return Batch.from_data_list(next_graphs).to(self.device)

    def _cbf_without_param_grad(self, data: Data) -> Tensor:
        old_flags = [p.requires_grad for p in self.cbf.parameters()]

        for p in self.cbf.parameters():
            p.requires_grad_(False)

        h = self.cbf(data)

        for p, flag in zip(self.cbf.parameters(), old_flags):
            p.requires_grad_(flag)

        return h

    def _qp_residual_one_graph(
        self,
        graph: Data,
        use_target_cbf: bool = True,
    ) -> Tensor:
        """
        Nominal-centered discrete CBF-QP.

        Since this project uses residual actions:
            full_action = u_ref + residual

        QP is centered at residual = 0, which means centered at u_ref.

        Constraint:
            h_next - h + dt * alpha * h >= dt * eps

        Linearized at residual = 0:
            h_next(0) + A @ residual - h
            + dt * alpha * h
            >= dt * eps
        """
        graph = graph.to(self.device)

        n = self.num_agents
        a_dim = self.action_dim
        dt = float(self._env.dt)

        dtype = graph.x.dtype if hasattr(graph, "x") else graph.states.dtype

        alpha = float(self.params["alpha"])
        qp_alpha_scale = float(self.params["qp_alpha_scale"])
        qp_margin = float(self.params["qp_margin"])

        cbf_net = self.cbf_tgt if use_target_cbf else self.cbf

        residual0 = torch.zeros(
            n,
            a_dim,
            device=self.device,
            dtype=dtype,
            requires_grad=True,
        )

        with torch.no_grad():
            h0 = cbf_net(graph).reshape(-1).detach()

        next_graph = self._env.forward_graph(graph, residual0)
        next_graph = self._maybe_add_communication_links(next_graph)
        h_next = cbf_net(next_graph).reshape(-1)

        if not h_next.requires_grad:
            raise RuntimeError(
                "h_next does not require grad. "
                "Do not call _qp_residual_one_graph under torch.no_grad()."
            )

        a_rows = []

        for i in range(n):
            grad_i = torch.autograd.grad(
                h_next[i],
                residual0,
                retain_graph=True,
                allow_unused=True,
            )[0]

            if grad_i is None:
                grad_i = torch.zeros_like(residual0)

            a_rows.append(grad_i.reshape(-1).detach().cpu().numpy())

        a_mat = np.stack(a_rows, axis=0)

        h_next0 = h_next.detach()

        # A @ r >= dt * qp_margin
        #          - (h_next0 - h0)
        #          - dt * alpha * qp_alpha_scale * h0
        b_vec = (
            dt * qp_margin
            - (h_next0 - h0)
            - dt * alpha * qp_alpha_scale * h0
        ).detach().cpu().numpy()

        lower_res_np, upper_res_np = self._residual_action_bounds(graph)

        x = cp.Variable(n * a_dim)
        slack = cp.Variable(n, nonneg=True)

        constraints = [
            a_mat @ x + slack >= b_vec,
            x >= lower_res_np,
            x <= upper_res_np,
        ]

        objective = cp.Minimize(
            cp.sum_squares(x)
            + float(self.params["relax_penalty"]) * cp.sum(slack)
        )

        problem = cp.Problem(objective, constraints)

        try:
            problem.solve(
                solver=cp.OSQP,
                warm_start=True,
                verbose=False,
                max_iter=10000,
            )

            if x.value is None:
                raise RuntimeError("QP failed: x.value is None")

            residual_qp = torch.tensor(
                x.value,
                device=self.device,
                dtype=dtype,
            ).reshape(n, a_dim)

        except Exception:
            # Fallback: residual = 0 means nominal controller.
            residual_qp = torch.zeros(
                n,
                a_dim,
                device=self.device,
                dtype=dtype,
            )

        return residual_qp.detach()

    def _compute_qp_targets(
        self,
        graph_list: List[Data],
    ) -> Tuple[Tensor, Tensor]:
        """
        Compute QP residual labels for a subset of graphs.

        Returns:
            targets: [len(graph_list) * N, action_dim]
            action_mask: [len(graph_list) * N]
        """
        num_graphs = len(graph_list)
        total_agents = num_graphs * self.num_agents

        dtype = graph_list[0].x.dtype if hasattr(graph_list[0], "x") else graph_list[0].states.dtype

        targets = torch.zeros(
            total_agents,
            self.action_dim,
            device=self.device,
            dtype=dtype,
        )

        action_mask = torch.zeros(
            total_agents,
            device=self.device,
            dtype=torch.bool,
        )

        max_qp_graphs = min(
            int(self.params["max_qp_graphs"]),
            num_graphs,
        )

        selected_graph_ids = np.random.choice(
            num_graphs,
            size=max_qp_graphs,
            replace=False,
        )

        with torch.enable_grad():
            for graph_id in selected_graph_ids:
                graph = graph_list[graph_id].to(self.device)

                residual_qp = self._qp_residual_one_graph(
                    graph,
                    use_target_cbf=True,
                )

                start = graph_id * self.num_agents
                end = (graph_id + 1) * self.num_agents

                targets[start:end] = residual_qp.detach()
                action_mask[start:end] = True

        return targets.detach(), action_mask

    def update(self, step: int, writer: SummaryWriter = None) -> dict:
        if self.buffer.size < max(2, int(self.params["segment_len"])):
            return {
                "acc/safe": 0.0,
                "acc/unsafe": 0.0,
                "acc/derivative": 0.0,
            }

        self._update_counter += 1

        acc_safe = torch.zeros((), dtype=torch.float, device=self.device)
        acc_unsafe = torch.zeros((), dtype=torch.float, device=self.device)
        acc_h_dot = torch.zeros((), dtype=torch.float, device=self.device)

        for i_inner in range(int(self.params["inner_iter"])):
            graph_list = self._sample_graphs_like_original_gcbf()

            graphs = Batch.from_data_list(graph_list).to(self.device)

            if hasattr(graphs, "edge_attr") and graphs.edge_attr is not None:
                graphs.edge_attr.requires_grad_(True)

            h = self.cbf(graphs).reshape(-1)
            actions = self.actor(graphs)

            eps = float(self.params["eps"])

            # -----------------------------------------------------
            # Unsafe mask: current analytic unsafe label.
            # -----------------------------------------------------
            unsafe_mask = self._env.unsafe_mask(graphs).reshape(-1)

            h_unsafe = h[unsafe_mask]
            if h_unsafe.numel() > 0:
                loss_unsafe = torch.relu(h_unsafe + eps).mean()
                acc_unsafe = torch.less(h_unsafe, 0).float().mean()
            else:
                loss_unsafe = torch.zeros((), device=self.device)
                acc_unsafe = torch.ones((), device=self.device)

            # -----------------------------------------------------
            # Safe mask: GCBF+ horizon-safe if possible.
            # Fallback to env.safe_mask if horizon grouping is unavailable.
            # -----------------------------------------------------
            safe_mask = self._horizon_safe_mask_from_flat_unsafe(
                unsafe_mask,
                num_graphs=len(graph_list),
            )

            # Intersect with analytic safe mask when available.
            if hasattr(self._env, "safe_mask"):
                analytic_safe_mask = self._env.safe_mask(graphs).reshape(-1)
                safe_mask = torch.logical_and(safe_mask, analytic_safe_mask)

            h_safe = h[safe_mask]
            if h_safe.numel() > 0:
                loss_safe = torch.relu(-h_safe + eps).mean()
                acc_safe = torch.greater_equal(h_safe, 0).float().mean()
            else:
                loss_safe = torch.zeros((), device=self.device)
                acc_safe = torch.ones((), device=self.device)

            # -----------------------------------------------------
            # h_dot loss with original GCBF dynamic graph compensation.
            # -----------------------------------------------------
            graphs_next = self._env.forward_graph(graphs, actions)
            h_next = self.cbf(graphs_next).reshape(-1)

            graphs_next_new_link = self._batch_next_graphs_with_new_links(
                graph_list,
                actions,
            )
            h_next_new_link = self.cbf(graphs_next_new_link).reshape(-1)

            h_dot = (h_next - h) / float(self._env.dt)
            h_dot_new_link = (h_next_new_link - h) / float(self._env.dt)

            # Original GCBF trick:
            # use detached residue so the gradient path stays through h_dot,
            # but the value matches the re-linked graph.
            residue = (h_dot_new_link - h_dot).detach()
            h_dot = residue + h_dot

            # For unlabeled branch, block CBF parameter gradient.
            h_next_no_cbf_grad = self._cbf_without_param_grad(graphs_next_new_link).reshape(-1)
            h_dot_no_cbf_grad = (h_next_no_cbf_grad - h.detach()) / float(self._env.dt)

            labeled_mask = torch.logical_or(safe_mask, unsafe_mask)

            max_val_h_dot_labeled = torch.relu(
                -h_dot
                - float(self.params["alpha"]) * h
                + eps
            )

            max_val_h_dot_unlabeled = torch.relu(
                -h_dot_no_cbf_grad
                - float(self.params["alpha"]) * h.detach()
                + eps
            )

            max_val_h_dot = torch.where(
                labeled_mask,
                max_val_h_dot_labeled,
                max_val_h_dot_unlabeled,
            )

            loss_h_dot = max_val_h_dot.mean()

            acc_h_dot = torch.greater_equal(
                h_dot + float(self.params["alpha"]) * h,
                0.0,
            ).float().mean()

            # -----------------------------------------------------
            # GCBF+ QP action label.
            # -----------------------------------------------------
            total_agents = len(graph_list) * self.num_agents

            use_qp_label = (
                (self._update_counter - 1) % int(self.params["qp_every"]) == 0
            )

            if use_qp_label:
                u_qp_residual, action_mask = self._compute_qp_targets(graph_list)
            else:
                u_qp_residual = torch.zeros(
                    total_agents,
                    self.action_dim,
                    device=self.device,
                    dtype=actions.dtype,
                )
                action_mask = torch.zeros(
                    total_agents,
                    device=self.device,
                    dtype=torch.bool,
                )

            if action_mask.any():
                loss_action_qp = torch.square(
                    actions[action_mask] - u_qp_residual[action_mask]
                ).sum(dim=1).mean()
            else:
                loss_action_qp = torch.zeros((), device=self.device)

            # Original GCBF residual regularization.
            loss_residual = torch.square(actions).sum(dim=1).mean()

            loss = (
                float(self.params["loss_unsafe_coef"]) * loss_unsafe
                + float(self.params["loss_safe_coef"]) * loss_safe
                + float(self.params["loss_h_dot_coef"]) * loss_h_dot
                + float(self.params["loss_action_coef"]) * loss_action_qp
                + float(self.params["loss_residual_coef"]) * loss_residual
            )

            self.optim_cbf.zero_grad(set_to_none=True)
            self.optim_actor.zero_grad(set_to_none=True)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.cbf.parameters(),
                float(self.params["max_grad_norm"]),
            )
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(),
                float(self.params["max_grad_norm"]),
            )

            self.optim_cbf.step()
            self.optim_actor.step()

            if writer is not None:
                global_step = step * int(self.params["inner_iter"]) + i_inner

                writer.add_scalar("loss/unsafe", loss_unsafe.item(), global_step)
                writer.add_scalar("loss/safe", loss_safe.item(), global_step)
                writer.add_scalar("loss/derivative", loss_h_dot.item(), global_step)
                writer.add_scalar("loss/action_qp", loss_action_qp.item(), global_step)
                writer.add_scalar("loss/residual", loss_residual.item(), global_step)
                writer.add_scalar("loss/total", loss.item(), global_step)

                writer.add_scalar("acc/unsafe", acc_unsafe.item(), global_step)
                writer.add_scalar("acc/safe", acc_safe.item(), global_step)
                writer.add_scalar("acc/derivative", acc_h_dot.item(), global_step)

                writer.add_scalar(
                    "qp/action_mask_ratio",
                    action_mask.float().mean().item(),
                    global_step,
                )

                writer.add_scalar(
                    "action/actor_norm",
                    actions.norm(dim=1).mean().item(),
                    global_step,
                )

                if action_mask.any():
                    writer.add_scalar(
                        "action/qp_norm",
                        u_qp_residual[action_mask].norm(dim=1).mean().item(),
                        global_step,
                    )
                    writer.add_scalar(
                        "action/actor_qp_diff",
                        (
                            actions[action_mask]
                            - u_qp_residual[action_mask]
                        ).norm(dim=1).mean().item(),
                        global_step,
                    )
                else:
                    writer.add_scalar("action/qp_norm", 0.0, global_step)
                    writer.add_scalar("action/actor_qp_diff", 0.0, global_step)

        self._soft_update_target()

        self.memory.merge(self.buffer)
        self.buffer.clear()

        return {
            "acc/safe": acc_safe.item(),
            "acc/unsafe": acc_unsafe.item(),
            "acc/derivative": acc_h_dot.item(),
        }

    def _apply_actor_only(self, data: Data) -> Tensor:
        with torch.no_grad():
            return self.actor(data.to(self.device)).detach()

    def _apply_qp_shield(self, data: Data) -> Tensor:
        data = data.to(self.device)
        with torch.enable_grad():
            return self._qp_residual_one_graph(
                data,
                use_target_cbf=False,
            )

    def _apply_gradient_shield(
        self,
        data: Data,
        rand: Optional[float] = 30,
    ) -> Tensor:
        """
        Original GCBF-style online gradient shield.

        This is much closer to the original gcbf-pytorch apply().
        """
        data = data.to(self.device)

        lr = float(self.params["shield_lr"])
        max_iter = int(self.params["shield_max_iter"])
        noise_scale = 0.0 if rand is None else max(float(rand), 0.0)

        h = self.cbf(data).detach()
        action = self.actor(data).detach()
        nominal = torch.zeros_like(action)

        # If nominal already satisfies CBF condition for an agent,
        # use nominal residual for that agent.
        data_next_nominal = self._env.forward_graph(data, nominal)
        data_next_nominal = self._maybe_add_communication_links(data_next_nominal)
        h_next_nominal = self.cbf(data_next_nominal)
        h_dot_nominal = (h_next_nominal - h) / float(self._env.dt)
        max_val_nominal = torch.relu(
            -h_dot_nominal
            - float(self.params["alpha"]) * h
        )

        for i_agent in range(self.num_agents):
            if max_val_nominal[i_agent] <= 0:
                action[i_agent, :] = nominal[i_agent, :]

        actions = list(torch.split(action, 1, dim=0))
        optimizers = []

        for i in range(self.num_agents):
            actions[i].requires_grad_(True)
            optimizers.append(Adam((actions[i],), lr=lr))

        i_iter = 0

        while True:
            action_cat = torch.cat(actions, dim=0)

            data_next = self._env.forward_graph(data, action_cat)
            data_next = self._maybe_add_communication_links(data_next)

            h_next = self.cbf(data_next)
            h_dot = (h_next - h) / float(self._env.dt)

            max_val_h_dot = torch.relu(
                -h_dot
                - float(self.params["alpha"]) * h
            )

            loss_h_dot = torch.mean(max_val_h_dot)

            if loss_h_dot <= 0 or i_iter > max_iter:
                break

            val_agent = torch.nonzero(max_val_h_dot)[:, 0]

            for i in val_agent:
                optimizers[i].zero_grad(set_to_none=True)

            loss_h_dot.backward()

            for i in val_agent:
                optimizers[i].step()

                if actions[i].grad is not None and noise_scale > 0:
                    actions[i].requires_grad_(False)
                    actions[i] -= (
                        noise_scale
                        * lr
                        * torch.randn_like(actions[i].grad)
                        * actions[i].grad
                    )
                    actions[i].requires_grad_(True)

            i_iter += 1

        return torch.cat(actions, dim=0).detach()

    def apply(self, data: Data, rand: Optional[float] = 30) -> Tensor:
        """
        Test-time behavior.

        Default:
            original GCBF-style gradient shield.

        rand < 0 and rand > -2:
            actor only. Example:
                python test.py --path ... --rand -1

        rand <= -2:
            QP shield. Example:
                python test.py --path ... --rand -2
        """
        if rand is not None and rand <= -2:
            return self._apply_qp_shield(data)

        if rand is not None and rand < 0:
            return self._apply_actor_only(data)

        return self._apply_gradient_shield(data, rand=rand)

    def save(self, save_dir: str):
        if not os.path.exists(save_dir):
            os.mkdir(save_dir)

        torch.save(self.cbf.state_dict(), os.path.join(save_dir, "cbf.pkl"))
        torch.save(self.actor.state_dict(), os.path.join(save_dir, "actor.pkl"))
        torch.save(self.cbf_tgt.state_dict(), os.path.join(save_dir, "cbf_tgt.pkl"))

    def load(self, load_dir: str):
        assert os.path.exists(load_dir)

        self.cbf.load_state_dict(
            torch.load(
                os.path.join(load_dir, "cbf.pkl"),
                map_location=self.device,
            )
        )

        self.actor.load_state_dict(
            torch.load(
                os.path.join(load_dir, "actor.pkl"),
                map_location=self.device,
            )
        )

        cbf_tgt_path = os.path.join(load_dir, "cbf_tgt.pkl")

        if os.path.exists(cbf_tgt_path):
            self.cbf_tgt.load_state_dict(
                torch.load(
                    cbf_tgt_path,
                    map_location=self.device,
                )
            )
        else:
            self.cbf_tgt.load_state_dict(self.cbf.state_dict())