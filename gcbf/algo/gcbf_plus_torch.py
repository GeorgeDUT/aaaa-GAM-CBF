# 这个代码的和v2版本是gcbf+的不同实现，v2版本增加了一些动态图的处理。
import copy
import os
from typing import List, Optional, Tuple

import cvxpy as cp
import numpy as np
import torch
from torch import Tensor
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.data import Batch, Data

from .gcbf import GCBF


class GCBFPlusTorch(GCBF):
    """
    PyTorch-style GCBF+ baseline for MIT-REALM/gcbf-pytorch.

    This is a practical GCBF+-style implementation under the GCBF-PyTorch
    environment and training interface.

    Main design:
        1. Use a target CBF network cbf_tgt.
        2. Use horizon-safe labels.
        3. Generate QP-guided residual-action labels from target CBF.
        4. Train actor to imitate QP residual action.
        5. Train CBF with safe/unsafe/h_dot losses.

    Important:
        In this GCBF-PyTorch project, env.forward_graph(data, action)
        and env.step(action) internally execute:

            full_action = action + env.u_ref(data)

        Therefore:
            actor(data) returns residual action.
            QP solves residual action.
            residual = 0 means using the nominal controller u_ref.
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
        # Base hyperparameters
        # ---------------------------------------------------------
        self.params.setdefault("alpha", 1.0)
        self.params.setdefault("eps", 0.02)
        self.params.setdefault("inner_iter", 10)

        self.params.setdefault("lr_actor", 1e-5)
        self.params.setdefault("lr_cbf", 1e-5)
        self.params.setdefault("max_grad_norm", 2.0)

        self.params.setdefault("loss_unsafe_coef", 1.0)
        self.params.setdefault("loss_safe_coef", 1.0)
        self.params.setdefault("loss_h_dot_coef", 0.2)

        self.params.setdefault("target_tau", 0.5)
        self.params.setdefault("relax_penalty", 1e3)

        # ---------------------------------------------------------
        # Important overrides for this PyTorch GCBF+ baseline
        # ---------------------------------------------------------
        # Horizon 32 is often too strict and slow for SimpleCar.
        self.params["horizon"] = 16

        # In this PyTorch approximation, QP labels are subsampled,
        # so action imitation should not be too weak.
        self.params["loss_action_coef"] = 0.05

        # Make QP constraint consistent with the training h_dot loss:
        #
        #     h_next - h + dt * alpha * h >= dt * eps
        #
        # Therefore:
        #     qp_alpha_scale = 1.0
        #     qp_margin = eps
        self.params["qp_alpha_scale"] = 1.0
        self.params["qp_margin"] = float(self.params["eps"])

        # QP controls.
        # qp_every is counted by update calls, not environment steps.
        self.params["qp_every"] = 4
        self.params["max_qp_graphs"] = 8

        # Count update calls, because using step % qp_every can be misleading
        # when step is always a multiple of batch_size.
        self._update_counter = 0

        # ---------------------------------------------------------
        # Optimizers
        # ---------------------------------------------------------
        self.optim_cbf = AdamW(
            self.cbf.parameters(),
            lr=float(self.params["lr_cbf"]),
            weight_decay=1e-3,
        )

        self.optim_actor = AdamW(
            self.actor.parameters(),
            lr=float(self.params["lr_actor"]),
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

    def _sample_segments_from_buffer(
        self,
        buffer,
        num_segments: int,
        horizon: int,
    ) -> List[List[Data]]:
        """
        Sample contiguous trajectory segments from the replay buffer.
        """
        if buffer.size == 0:
            return []

        h = min(horizon, buffer.size)
        segments = []

        for _ in range(num_segments):
            if buffer.size <= h:
                start = 0
            else:
                start = np.random.randint(0, buffer.size - h + 1)

            segments.append(buffer.data[start:start + h])

        return segments

    def _horizon_safe_mask(self, unsafe_seq: Tensor) -> Tensor:
        """
        Horizon-safe label.

        unsafe_seq: [T, N], bool

        A state is safe-labeled only if the same agent does not become unsafe
        within the look-ahead horizon.

        To avoid conflicting labels, states already unsafe are not marked safe.
        """
        t_len, n_agents = unsafe_seq.shape
        horizon = int(self.params["horizon"])

        safe = torch.ones_like(unsafe_seq, dtype=torch.bool)

        for t in range(t_len):
            end = min(t_len, t + horizon)
            future_unsafe = unsafe_seq[t:end].any(dim=0)
            safe[t] = ~future_unsafe

        # Avoid safe/unsafe conflict.
        safe = torch.logical_and(safe, ~unsafe_seq)

        return safe

    def _make_training_batch(self) -> Tuple[List[Data], Tensor, Tensor]:
        """
        Returns:
            graph_list: list[Data]
            safe_mask: [len(graph_list) * N]
            unsafe_mask: [len(graph_list) * N]
        """
        horizon = int(self.params["horizon"])
        num_segments = max(1, self.batch_size // max(1, horizon))

        segments = []

        if self.memory.size == 0:
            segments.extend(
                self._sample_segments_from_buffer(
                    self.buffer,
                    num_segments=num_segments,
                    horizon=horizon,
                )
            )
        else:
            n_curr = max(1, num_segments // 2)
            n_mem = max(1, num_segments - n_curr)

            segments.extend(
                self._sample_segments_from_buffer(
                    self.buffer,
                    num_segments=n_curr,
                    horizon=horizon,
                )
            )

            segments.extend(
                self._sample_segments_from_buffer(
                    self.memory,
                    num_segments=n_mem,
                    horizon=horizon,
                )
            )

        graph_list = []
        safe_masks = []
        unsafe_masks = []

        for seg in segments:
            if len(seg) == 0:
                continue

            seg_batch = Batch.from_data_list(seg).to(self.device)

            unsafe_seq = self._env.unsafe_mask(seg_batch).reshape(
                len(seg),
                self.num_agents,
            )

            safe_seq = self._horizon_safe_mask(unsafe_seq)

            graph_list.extend(seg)
            safe_masks.append(safe_seq.reshape(-1))
            unsafe_masks.append(unsafe_seq.reshape(-1))

        if len(graph_list) == 0:
            raise RuntimeError("No graphs sampled for GCBFPlusTorch.update().")

        safe_mask = torch.cat(safe_masks, dim=0).to(self.device)
        unsafe_mask = torch.cat(unsafe_masks, dim=0).to(self.device)

        return graph_list, safe_mask, unsafe_mask

    def _cbf_without_param_grad(self, data: Data) -> Tensor:
        """
        Compute CBF value while blocking gradients to CBF parameters,
        but still allowing gradients to states/actions.

        This is used for the unlabeled h_dot branch.
        """
        old_flags = [p.requires_grad for p in self.cbf.parameters()]

        for p in self.cbf.parameters():
            p.requires_grad_(False)

        h = self.cbf(data)

        for p, flag in zip(self.cbf.parameters(), old_flags):
            p.requires_grad_(flag)

        return h

    def _as_action_limit_tensor(self, value, dtype: torch.dtype) -> Tensor:
        if torch.is_tensor(value):
            return value.to(device=self.device, dtype=dtype)

        return torch.as_tensor(value, device=self.device, dtype=dtype)

    def _get_action_limits(self, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        """
        Supports both:
            env.action_lim
        and:
            env.action_lim()
        """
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

        Therefore:
            residual_lower = full_lower - u_ref
            residual_upper = full_upper - u_ref
        """
        with torch.no_grad():
            graph = graph.to(self.device)
            u_ref = self._env.u_ref(graph)

            lower_lim, upper_lim = self._get_action_limits(
                dtype=graph.states.dtype,
            )

            lower_res = (lower_lim - u_ref).reshape(-1)
            upper_res = (upper_lim - u_ref).reshape(-1)

        return (
            lower_res.detach().cpu().numpy(),
            upper_res.detach().cpu().numpy(),
        )

    def _qp_residual_one_graph(
        self,
        graph: Data,
        use_target_cbf: bool = True,
    ) -> Tensor:
        """
        Compute QP-guided residual action for one graph.

        Since this project uses residual actions:
            full_action = u_ref + residual

        QP is centered at residual = 0, which means centered at the nominal
        controller u_ref.

        QP:
            min ||residual||^2 + relax_penalty * sum(slack)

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
        dtype = graph.states.dtype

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
        h_next = cbf_net(next_graph).reshape(-1)

        if not h_next.requires_grad:
            raise RuntimeError(
                "h_next does not require grad. "
                "env.forward_graph may detach action, or this function may be "
                "called under torch.no_grad()."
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

        # Constraint:
        #   h_next0 + A @ r - h0
        #   + dt * alpha * qp_alpha_scale * h0
        #   >= dt * qp_margin
        #
        # Rearranged:
        #   A @ r >= dt * qp_margin
        #            - (h_next0 - h0)
        #            - dt * alpha * qp_alpha_scale * h0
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
            # Fallback:
            # residual = 0 means using nominal controller u_ref.
            residual_qp = torch.zeros(
                n,
                a_dim,
                device=self.device,
                dtype=dtype,
            )

        return residual_qp.detach()

    def _compute_qp_targets(self, graph_list: List[Data]) -> Tuple[Tensor, Tensor]:
        """
        Compute QP residual targets for a subset of graphs.

        Returns:
            targets: [len(graph_list) * N, action_dim]
            action_mask: [len(graph_list) * N], bool

        This function must not be wrapped by torch.no_grad(), because
        _qp_residual_one_graph() needs dh_next / d residual.
        """
        num_graphs = len(graph_list)
        total_agents = num_graphs * self.num_agents

        targets = torch.zeros(
            total_agents,
            self.action_dim,
            device=self.device,
            dtype=graph_list[0].states.dtype,
        )

        action_mask = torch.zeros(
            total_agents,
            device=self.device,
            dtype=torch.bool,
        )

        max_qp_graphs = int(self.params.get("max_qp_graphs", 8))
        max_qp_graphs = min(max_qp_graphs, num_graphs)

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
        """
        GCBF+-style update.
        """
        if self.buffer.size < max(2, int(self.params["horizon"])):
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
            graph_list, safe_mask, unsafe_mask = self._make_training_batch()

            graphs = Batch.from_data_list(graph_list).to(self.device)

            if hasattr(graphs, "edge_attr") and graphs.edge_attr is not None:
                graphs.edge_attr.requires_grad_(True)

            total_agents = graphs.num_graphs * self.num_agents

            # -----------------------------------------------------
            # QP labels from target CBF.
            # Use update counter instead of environment step.
            # -----------------------------------------------------
            qp_every = int(self.params["qp_every"])
            use_qp_label = (self._update_counter - 1) % qp_every == 0

            if use_qp_label:
                u_qp_residual, action_mask = self._compute_qp_targets(graph_list)
            else:
                u_qp_residual = torch.zeros(
                    total_agents,
                    self.action_dim,
                    device=self.device,
                    dtype=graphs.states.dtype,
                )

                action_mask = torch.zeros(
                    total_agents,
                    device=self.device,
                    dtype=torch.bool,
                )

            # -----------------------------------------------------
            # CBF values
            # -----------------------------------------------------
            h = self.cbf(graphs).reshape(-1)
            eps = float(self.params["eps"])

            # -----------------------------------------------------
            # Actor residual actions
            # -----------------------------------------------------
            actions = self.actor(graphs)

            # -----------------------------------------------------
            # Unsafe loss: unsafe state should satisfy h < 0
            # -----------------------------------------------------
            h_unsafe = h[unsafe_mask]

            if h_unsafe.numel() > 0:
                loss_unsafe = torch.relu(h_unsafe + eps).mean()
                acc_unsafe = torch.less(h_unsafe, 0).float().mean()
            else:
                loss_unsafe = torch.zeros((), device=self.device)
                acc_unsafe = torch.ones((), device=self.device)

            # -----------------------------------------------------
            # Safe loss: horizon-safe state should satisfy h > 0
            # -----------------------------------------------------
            h_safe = h[safe_mask]

            if h_safe.numel() > 0:
                loss_safe = torch.relu(-h_safe + eps).mean()
                acc_safe = torch.greater_equal(h_safe, 0).float().mean()
            else:
                loss_safe = torch.zeros((), device=self.device)
                acc_safe = torch.ones((), device=self.device)

            # -----------------------------------------------------
            # h_dot loss using actor residual actions
            # -----------------------------------------------------
            graphs_next = self._env.forward_graph(graphs, actions)

            h_next = self.cbf(graphs_next).reshape(-1)
            h_dot = (h_next - h) / float(self._env.dt)

            # Unlabeled branch:
            # block CBF parameter gradients, keep actor/action gradients.
            h_next_no_cbf_grad = self._cbf_without_param_grad(graphs_next).reshape(-1)
            h_dot_no_cbf_grad = (
                h_next_no_cbf_grad - h.detach()
            ) / float(self._env.dt)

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
            # GCBF+ action imitation loss
            # actor residual imitates QP residual.
            # -----------------------------------------------------
            if action_mask.any():
                loss_action = torch.square(
                    actions[action_mask] - u_qp_residual[action_mask]
                ).sum(dim=1).mean()
            else:
                loss_action = torch.zeros((), device=self.device)

            # -----------------------------------------------------
            # Total loss
            # -----------------------------------------------------
            loss = (
                float(self.params["loss_action_coef"]) * loss_action
                + float(self.params["loss_unsafe_coef"]) * loss_unsafe
                + float(self.params["loss_safe_coef"]) * loss_safe
                + float(self.params["loss_h_dot_coef"]) * loss_h_dot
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

            # -----------------------------------------------------
            # TensorBoard logs
            # -----------------------------------------------------
            if writer is not None:
                global_step = step * int(self.params["inner_iter"]) + i_inner

                writer.add_scalar("loss/action", loss_action.item(), global_step)
                writer.add_scalar("loss/unsafe", loss_unsafe.item(), global_step)
                writer.add_scalar("loss/safe", loss_safe.item(), global_step)
                writer.add_scalar("loss/derivative", loss_h_dot.item(), global_step)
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
                        u_qp_residual[action_mask]
                        .norm(dim=1)
                        .mean()
                        .item(),
                        global_step,
                    )

                    writer.add_scalar(
                        "action/actor_qp_diff",
                        (
                            actions[action_mask]
                            - u_qp_residual[action_mask]
                        )
                        .norm(dim=1)
                        .mean()
                        .item(),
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

    def apply(self, data: Data, rand: Optional[float] = 30) -> Tensor:
        """
        Default test-time behavior: actor only.

        If you want to debug test-time QP shield, use rand < 0:

            python test.py --path ... --rand -1

        Then this function returns CBF-QP-shielded residual action.
        """
        data = data.to(self.device)

        with torch.no_grad():
            actor_residual = self.actor(data).detach()

        # Default: actor only.
        if rand is None or rand >= 0:
            return actor_residual

        # Debug / ablation: test-time QP shield.
        with torch.enable_grad():
            return self._qp_residual_one_graph(
                data,
                use_target_cbf=False,
            )