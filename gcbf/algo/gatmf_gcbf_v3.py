from typing import Optional

import torch
from torch import Tensor
from torch.optim import Adam
from torch_geometric.data import Data

from gcbf.controller import GATMFV3Controller
from gcbf.env import MultiAgentEnv

from .gcbf import GCBF


class GATMFGCBFV3(GCBF):
    """
    GATMF-GCBF v3.

    v3 keeps the GCBF training pipeline and CBF network, but replaces the actor
    with a density-aware multi-head GAT-MF controller and uses a lower-noise
    test-time shield to reduce large-scale deadlock.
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

        self.params.setdefault("gatmf_hidden_dim", 128)
        self.params.setdefault("gatmf_num_heads", 4)
        self.params.setdefault("gatmf_head_dim", 32)
        self.params.setdefault("gatmf_output_scale", 1.0)
        self.params.setdefault("gatmf_attn_temperature", 1.5)
        self.params.setdefault("gatmf_gate_bias", -0.5)
        self.params.setdefault("shield_lr", 0.05)
        self.params.setdefault("shield_max_iter", 20)
        self.params.setdefault("shield_noise", 0.0)
        self.params.setdefault("cap_shield_noise", True)
        self.params["loss_action_coef"] = float(self.params.get("loss_action_coef", 0.003))

        self.actor = GATMFV3Controller(
            num_agents=num_agents,
            node_dim=node_dim,
            edge_dim=edge_dim,
            action_dim=action_dim,
            state_dim=getattr(env, "state_dim", node_dim),
            hidden_dim=int(self.params["gatmf_hidden_dim"]),
            num_heads=int(self.params["gatmf_num_heads"]),
            head_dim=int(self.params["gatmf_head_dim"]),
            output_scale=float(self.params["gatmf_output_scale"]),
            attn_temperature=float(self.params["gatmf_attn_temperature"]),
            gate_bias=float(self.params["gatmf_gate_bias"]),
        ).to(device)
        self.optim_actor = Adam(self.actor.parameters(), lr=1e-3)

    def _maybe_add_communication_links(self, data: Data) -> Data:
        if hasattr(self._env, "add_communication_links"):
            return self._env.add_communication_links(data)
        return data

    def apply(self, data: Data, rand: Optional[float] = 30) -> Tensor:
        data = data.to(self.device)
        if rand is not None and rand < 0:
            with torch.no_grad():
                return self.actor(data).detach()

        lr = float(self.params["shield_lr"])
        max_iter = int(self.params["shield_max_iter"])
        rand_eff = 0.0 if rand is None else float(rand)
        if bool(self.params["cap_shield_noise"]):
            rand_eff = min(max(rand_eff, 0.0), float(self.params["shield_noise"]))

        h = self.cbf(data).detach()
        action = self.actor(data).detach()
        nominal = torch.zeros_like(action)

        data_next_nominal = self._maybe_add_communication_links(self._env.forward_graph(data, nominal))
        h_next_nominal = self.cbf(data_next_nominal)
        h_dot_nominal = (h_next_nominal - h) / self._env.dt
        max_val_nominal = torch.relu(-h_dot_nominal - self.params["alpha"] * h)
        for i_agent in range(self.num_agents):
            if max_val_nominal[i_agent] <= 0:
                action[i_agent, :] = nominal[i_agent, :]

        actions = [a.detach().clone().requires_grad_(True) for a in torch.split(action, 1, dim=0)]
        optimizers = [Adam((actions[i],), lr=lr) for i in range(self.num_agents)]

        i_iter = 0
        while True:
            action_cat = torch.cat(actions, dim=0)
            data_next = self._maybe_add_communication_links(self._env.forward_graph(data, action_cat))
            h_next = self.cbf(data_next)
            h_dot = (h_next - h) / self._env.dt
            max_val_h_dot = torch.relu(-h_dot - self.params["alpha"] * h)
            loss_h_dot = torch.mean(max_val_h_dot)
            if loss_h_dot.item() <= 0.0 or i_iter >= max_iter:
                break

            val_agent = torch.nonzero(max_val_h_dot)[:, 0]
            for i_agent in val_agent:
                optimizers[i_agent].zero_grad(set_to_none=True)
            loss_h_dot.backward()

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

        return torch.cat(actions, dim=0).detach()
