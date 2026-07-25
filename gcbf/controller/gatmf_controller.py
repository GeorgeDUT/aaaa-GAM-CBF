
'''
import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import softmax
from torch_scatter import scatter_add

from .base import MultiAgentController


class GATMFController(MultiAgentController):
    """
    GAT-MF style residual controller.

    输入:
        data.states: [B*N, state_dim]
        data.edge_index: [2, E]
        data.edge_attr: [E, edge_dim]
        data.u_ref: [B*N, action_dim]

    输出:
        residual action: [B*N, action_dim]

    注意:
        GCBF-PyTorch 的 env.step(action) 内部会执行:
            action_total = action + env.u_ref(data)
        所以这里输出的是 delta_u，而不是最终动作。
    """

    def __init__(
        self,
        num_agents: int,
        node_dim: int,
        edge_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__(
            num_agents=num_agents,
            node_dim=node_dim,
            edge_dim=edge_dim,
            action_dim=action_dim,
        )

        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
        )

        self.attn_score = nn.Sequential(
            nn.Linear(hidden_dim * 2 + hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

        self.message_net = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, data: Data) -> Tensor:
        states = data.states

        if hasattr(data, "u_ref"):
            u_ref = data.u_ref
        else:
            u_ref = torch.zeros(
                states.shape[0],
                self.action_dim,
                device=states.device,
                dtype=states.dtype,
            )

        node_input = torch.cat([states, u_ref], dim=-1)
        h = self.node_encoder(node_input)

        edge_index = data.edge_index
        edge_attr = data.edge_attr

        if edge_index.numel() == 0:
            mf = torch.zeros_like(h)
        else:
            dst = edge_index[0]
            src = edge_index[1]

            edge_h = self.edge_encoder(edge_attr)

            score_input = torch.cat([h[dst], h[src], edge_h], dim=-1)
            score = self.attn_score(score_input).squeeze(-1)

            alpha = softmax(score, dst, num_nodes=h.shape[0]).unsqueeze(-1)

            msg_input = torch.cat([h[src], edge_h], dim=-1)
            msg = self.message_net(msg_input) * alpha

            mf = scatter_add(msg, dst, dim=0, dim_size=h.shape[0])

        out = self.action_head(torch.cat([h, mf, u_ref], dim=-1))

        return out
'''

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import softmax
from torch_scatter import scatter_add

from .base import MultiAgentController


class GATMFController(MultiAgentController):
    """
    GAT-MF style residual controller.

    输入:
        data.x: [num_nodes, node_dim]
        data.edge_index: [2, E]
        data.edge_attr: [E, edge_dim]
        data.u_ref: [num_agents, action_dim]

    输出:
        residual action: [B*N, action_dim]

    注意:
        GCBF-PyTorch 的 env.step(action) 内部会执行:
            action_total = action + env.u_ref(data)
        所以这里输出的是 delta_u，而不是最终动作。
    """

    def __init__(
        self,
        num_agents: int,
        node_dim: int,
        edge_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__(
            num_agents=num_agents,
            node_dim=node_dim,
            edge_dim=edge_dim,
            action_dim=action_dim,
        )

        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
        )

        self.attn_score = nn.Sequential(
            nn.Linear(hidden_dim * 2 + hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

        self.message_net = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, data: Data) -> Tensor:
        nodes = data.x
        if hasattr(data, "agent_mask"):
            agent_mask = data.agent_mask.bool()
        else:
            agent_mask = torch.ones(nodes.shape[0], dtype=torch.bool, device=nodes.device)

        if hasattr(data, "u_ref"):
            u_ref = data.u_ref
        else:
            u_ref = torch.zeros(
                int(agent_mask.sum().item()),
                self.action_dim,
                device=nodes.device,
                dtype=nodes.dtype,
            )

        if u_ref.shape[0] == nodes.shape[0]:
            u_ref_full = u_ref
            u_ref_agents = u_ref[agent_mask]
        else:
            u_ref_full = torch.zeros(
                nodes.shape[0],
                self.action_dim,
                device=nodes.device,
                dtype=nodes.dtype,
            )
            u_ref_full[agent_mask] = u_ref
            u_ref_agents = u_ref

        node_input = torch.cat([nodes, u_ref_full], dim=-1)
        h = self.node_encoder(node_input)

        edge_index = data.edge_index
        edge_attr = data.edge_attr

        if edge_index.numel() == 0:
            mf = torch.zeros_like(h)
        else:
            dst = edge_index[0]
            src = edge_index[1]

            edge_h = self.edge_encoder(edge_attr)

            score_input = torch.cat([h[dst], h[src], edge_h], dim=-1)
            score = self.attn_score(score_input).squeeze(-1)

            alpha = softmax(score, dst, num_nodes=h.shape[0]).unsqueeze(-1)

            msg_input = torch.cat([h[src], edge_h], dim=-1)
            msg = self.message_net(msg_input) * alpha

            mf = scatter_add(msg, dst, dim=0, dim_size=h.shape[0])

        agent_h = h[agent_mask]
        agent_mf = mf[agent_mask]
        out = self.action_head(torch.cat([agent_h, agent_mf, u_ref_agents], dim=-1))

        return out
