import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import softmax
from torch_scatter import scatter_add

from .base import MultiAgentController


class GATMFControllerV2(MultiAgentController):
    """
    GAT-MF style residual controller v2.

    Main changes from the previous version:
        1. Supports both data.x and data.states.
        2. Supports agent_mask, so non-agent nodes are not used as output nodes.
        3. Uses data.u_ref when provided.
        4. Applies tanh output scaling to bound residual actions.
        5. Optionally adds distance-aware attention bias.
        6. Supports both edge_index conventions:
              "dst_src": edge_index[0] = dst, edge_index[1] = src
              "src_dst": edge_index[0] = src, edge_index[1] = dst

    Output:
        residual action delta_u: [num_agents_in_batch, action_dim]

    In GCBF-PyTorch:
        full_action = env.u_ref(data) + residual_action
    """

    def __init__(
        self,
        num_agents: int,
        node_dim: int,
        edge_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        output_scale: float = 1.0,
        edge_index_format: str = "dst_src",
        use_distance_bias: bool = True,
    ):
        super().__init__(
            num_agents=num_agents,
            node_dim=node_dim,
            edge_dim=edge_dim,
            action_dim=action_dim,
        )

        assert edge_index_format in ["dst_src", "src_dst"]

        self.hidden_dim = hidden_dim
        self.output_scale = float(output_scale)
        self.edge_index_format = edge_index_format
        self.use_distance_bias = bool(use_distance_bias)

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

        # Learnable coefficient for distance-aware attention.
        # If edge_attr[:, :2] is relative position, closer neighbors get larger attention.
        self.dist_bias_coef = nn.Parameter(torch.tensor(1.0))

    def _get_nodes(self, data: Data) -> Tensor:
        if hasattr(data, "x"):
            return data.x
        if hasattr(data, "states"):
            return data.states
        raise AttributeError("Data must have either data.x or data.states.")

    def _get_agent_mask(self, data: Data, num_nodes: int, device) -> Tensor:
        if hasattr(data, "agent_mask"):
            return data.agent_mask.bool()
        return torch.ones(num_nodes, dtype=torch.bool, device=device)

    def _get_u_ref(
        self,
        data: Data,
        num_nodes: int,
        agent_mask: Tensor,
        dtype: torch.dtype,
        device,
    ):
        num_agents = int(agent_mask.sum().item())

        if hasattr(data, "u_ref"):
            u_ref = data.u_ref.to(device=device, dtype=dtype)
        else:
            u_ref = torch.zeros(
                num_agents,
                self.action_dim,
                device=device,
                dtype=dtype,
            )

        # Case 1: u_ref is already full-node size.
        if u_ref.shape[0] == num_nodes:
            u_ref_full = u_ref
            u_ref_agents = u_ref[agent_mask]

        # Case 2: u_ref is agent-only size.
        else:
            u_ref_full = torch.zeros(
                num_nodes,
                self.action_dim,
                device=device,
                dtype=dtype,
            )
            u_ref_full[agent_mask] = u_ref
            u_ref_agents = u_ref

        return u_ref_full, u_ref_agents

    def _get_edge_src_dst(self, edge_index: Tensor):
        if self.edge_index_format == "dst_src":
            dst = edge_index[0]
            src = edge_index[1]
        else:
            src = edge_index[0]
            dst = edge_index[1]

        return src, dst

    def forward(self, data: Data) -> Tensor:
        nodes = self._get_nodes(data)
        device = nodes.device
        dtype = nodes.dtype
        num_nodes = nodes.shape[0]

        agent_mask = self._get_agent_mask(data, num_nodes, device)

        u_ref_full, u_ref_agents = self._get_u_ref(
            data=data,
            num_nodes=num_nodes,
            agent_mask=agent_mask,
            dtype=dtype,
            device=device,
        )

        node_input = torch.cat([nodes, u_ref_full], dim=-1)
        h = self.node_encoder(node_input)

        edge_index = data.edge_index

        if edge_index is None or edge_index.numel() == 0:
            mf = torch.zeros_like(h)
        else:
            src, dst = self._get_edge_src_dst(edge_index)

            if hasattr(data, "edge_attr") and data.edge_attr is not None:
                edge_attr = data.edge_attr
            else:
                edge_attr = torch.zeros(
                    edge_index.shape[1],
                    self.edge_dim,
                    device=device,
                    dtype=dtype,
                )

            edge_h = self.edge_encoder(edge_attr)

            score_input = torch.cat([h[dst], h[src], edge_h], dim=-1)
            score = self.attn_score(score_input).squeeze(-1)

            # Optional distance-aware bias.
            # This assumes edge_attr[:, :2] is relative position.
            if self.use_distance_bias and edge_attr.shape[-1] >= 2:
                rel_pos = edge_attr[:, :2]
                dist = torch.norm(rel_pos, dim=-1)
                score = score - torch.relu(self.dist_bias_coef) * dist

            alpha = softmax(score, dst, num_nodes=h.shape[0]).unsqueeze(-1)

            msg_input = torch.cat([h[src], edge_h], dim=-1)
            msg = self.message_net(msg_input) * alpha

            mf = scatter_add(msg, dst, dim=0, dim_size=h.shape[0])

        agent_h = h[agent_mask]
        agent_mf = mf[agent_mask]

        raw_out = self.action_head(
            torch.cat([agent_h, agent_mf, u_ref_agents], dim=-1)
        )

        # Bound residual action.
        out = self.output_scale * torch.tanh(raw_out)

        return out