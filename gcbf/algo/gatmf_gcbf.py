from typing import Optional

import torch
from torch.optim import Adam

from gcbf.env import MultiAgentEnv
from gcbf.controller import GATMFController
from .gcbf import GCBF


class GATMFGCBF(GCBF):
    """
    Same training pipeline as GCBF,
    but replaces the original GNNController with a GAT-MF style controller.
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

        self.actor = GATMFController(
            num_agents=num_agents,
            node_dim=node_dim,
            edge_dim=edge_dim,
            action_dim=action_dim,
            hidden_dim=128,
        ).to(device)

        self.optim_actor = Adam(self.actor.parameters(), lr=1e-3)