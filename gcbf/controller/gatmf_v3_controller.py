import math

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import softmax
from torch_scatter import scatter_add

from .base import MultiAgentController


class GATMFV3Controller(MultiAgentController):
    """
    Density-aware multi-head GAT-MF residual controller.

    The controller aggregates information on all graph nodes, but returns
    residual actions only for agent nodes. In gcbf-pytorch environments the
    simulator executes env.u_ref(data) + residual_action.
    """

    def __init__(
        self,
        num_agents: int,
        node_dim: int,
        edge_dim: int,
        action_dim: int,
        state_dim: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        head_dim: int = 32,
        output_scale: float = 1.0,
        attn_temperature: float = 1.5,
        gate_bias: float = -0.5,
    ):
        super().__init__(
            num_agents=num_agents,
            node_dim=node_dim,
            edge_dim=edge_dim,
            action_dim=action_dim,
        )
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.output_scale = output_scale
        self.attn_temperature = attn_temperature

        node_input_dim = state_dim + node_dim + action_dim
        self.node_encoder = nn.Sequential(
            nn.Linear(node_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.attn_score = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_heads),
        )
        self.message_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_heads * head_dim),
        )
        self.mf_proj = nn.Sequential(
            nn.Linear(num_heads * head_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.context_proj = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim + 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        actor_in_dim = hidden_dim + hidden_dim + action_dim + 2
        self.action_body = nn.Sequential(
            nn.Linear(actor_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.action_out = nn.Linear(hidden_dim, action_dim)
        self.gate_head = nn.Sequential(
            nn.Linear(actor_in_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

        nn.init.normal_(self.action_out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.action_out.bias)
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.constant_(self.gate_head[-1].bias, gate_bias)

    def _agent_mask(self, data: Data, num_nodes: int) -> Tensor:
        mask = getattr(data, "agent_mask", None)
        if mask is None:
            return torch.ones(num_nodes, dtype=torch.bool, device=data.states.device)
        return mask.bool()

    def _node_input(self, data: Data) -> tuple[Tensor, Tensor, Tensor]:
        states = data.states
        node_type = getattr(data, "x", None)
        if node_type is None:
            node_type = torch.zeros(
                states.shape[0],
                self.node_dim,
                device=states.device,
                dtype=states.dtype,
            )
        agent_mask = self._agent_mask(data, states.shape[0])

        if hasattr(data, "u_ref"):
            u_ref = data.u_ref
        else:
            u_ref = torch.zeros(
                int(agent_mask.sum().item()),
                self.action_dim,
                device=states.device,
                dtype=states.dtype,
            )

        if u_ref.shape[0] == states.shape[0]:
            u_ref_full = u_ref
            u_ref_agents = u_ref[agent_mask]
        else:
            u_ref_full = torch.zeros(
                states.shape[0],
                self.action_dim,
                device=states.device,
                dtype=states.dtype,
            )
            u_ref_full[agent_mask] = u_ref
            u_ref_agents = u_ref

        return torch.cat([states, node_type, u_ref_full], dim=-1), agent_mask, u_ref_agents

    def _edge_distance_risk(self, edge_attr: Tensor) -> Tensor:
        if edge_attr.numel() == 0:
            return edge_attr.new_zeros((0, 1))
        pos_dim = min(3, edge_attr.shape[-1])
        dist = torch.norm(edge_attr[:, :pos_dim], dim=-1, keepdim=True)
        return torch.exp(-dist)

    def forward(self, data: Data) -> Tensor:
        node_input, agent_mask, u_ref_agents = self._node_input(data)
        h = self.node_encoder(node_input)
        num_nodes = h.shape[0]

        edge_index = data.edge_index
        edge_attr = data.edge_attr
        if edge_index.numel() == 0:
            mf = torch.zeros(num_nodes, self.hidden_dim, device=h.device, dtype=h.dtype)
            edge_ctx = torch.zeros_like(mf)
            deg_feat = torch.zeros(num_nodes, 1, device=h.device, dtype=h.dtype)
            risk_feat = torch.zeros(num_nodes, 1, device=h.device, dtype=h.dtype)
        else:
            src = edge_index[0]
            dst = edge_index[1]
            edge_h = self.edge_encoder(edge_attr)

            score_input = torch.cat([h[dst], h[src], edge_h], dim=-1)
            score = self.attn_score(score_input) / float(self.attn_temperature)
            alpha = torch.stack(
                [softmax(score[:, i], dst, num_nodes=num_nodes) for i in range(self.num_heads)],
                dim=-1,
            )

            msg_input = torch.cat([h[src], edge_h], dim=-1)
            msg = self.message_net(msg_input).view(-1, self.num_heads, self.head_dim)
            msg = msg * alpha.unsqueeze(-1)
            mf_heads = scatter_add(msg, dst, dim=0, dim_size=num_nodes)
            mf = self.mf_proj(mf_heads.reshape(num_nodes, self.num_heads * self.head_dim))

            ones = torch.ones(edge_attr.shape[0], 1, device=h.device, dtype=h.dtype)
            deg = scatter_add(ones, dst, dim=0, dim_size=num_nodes)
            deg_feat = torch.log1p(deg) / math.log1p(max(1, self.num_agents))

            edge_sum = scatter_add(edge_h, dst, dim=0, dim_size=num_nodes)
            edge_ctx = edge_sum / (deg + 1e-6)

            risk_sum = scatter_add(self._edge_distance_risk(edge_attr), dst, dim=0, dim_size=num_nodes)
            risk_feat = risk_sum / (deg + 1e-6)

        context = self.context_proj(torch.cat([mf, edge_ctx, deg_feat, risk_feat], dim=-1))
        actor_input = torch.cat(
            [h[agent_mask], context[agent_mask], u_ref_agents, deg_feat[agent_mask], risk_feat[agent_mask]],
            dim=-1,
        )
        raw = self.action_out(self.action_body(actor_input))
        gate = torch.sigmoid(self.gate_head(actor_input))
        return self.output_scale * gate * torch.tanh(raw)
