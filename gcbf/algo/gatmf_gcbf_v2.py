from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Adam
from torch_geometric.data import Data

from gcbf.env import MultiAgentEnv
from gcbf.controller import GATMFControllerV2
from .gcbf import GCBF


class URefInjectedGATMFActor(nn.Module):
    """
    Wrapper around GATMFControllerV2.

    It automatically attaches data.u_ref before forwarding to the controller.

    This is important because the original GCBF training pipeline calls:
        actions = self.actor(graphs)

    Without this wrapper, GATMFControllerV2 may receive no u_ref during training,
    and then it falls back to u_ref = 0.
    """

    def __init__(
        self,
        env,
        controller: GATMFControllerV2,
        device: torch.device,
    ):
        super().__init__()
        self.env = env
        self.controller = controller
        self.device = device

        self.num_agents = controller.num_agents
        self.node_dim = controller.node_dim
        self.edge_dim = controller.edge_dim
        self.action_dim = controller.action_dim

    def _attach_u_ref(self, data: Data) -> Data:
        data = data.to(self.device)

        with torch.no_grad():
            u_ref = self.env.u_ref(data)

        data.u_ref = u_ref
        return data

    def forward(self, data: Data) -> Tensor:
        data = self._attach_u_ref(data)
        return self.controller(data)


class GATMFGCBFV2(GCBF):
    """
    GATMF-GCBF v2.

    It keeps the original GCBF training pipeline, CBF network, replay buffer,
    safety losses, and test-time shield.

    It only replaces the actor with:
        URefInjectedGATMFActor(GATMFControllerV2)

    Key changes compared with the original GATMFGCBF:
        1. Actor always receives env.u_ref(data) during training and testing.
        2. Actor residual action is bounded by tanh.
        3. Actor-only test mode is enabled by --rand -1.
        4. Optional distance-aware attention bias is added.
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

        if params is None:
            params = {}

        hidden_dim = int(params.get("gatmf_hidden_dim", 128))
        output_scale = float(params.get("gatmf_output_scale", 1.0))
        edge_index_format = str(params.get("gatmf_edge_index_format", "dst_src"))
        use_distance_bias = bool(params.get("gatmf_use_distance_bias", True))

        controller = GATMFControllerV2(
            num_agents=num_agents,
            node_dim=node_dim,
            edge_dim=edge_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            output_scale=output_scale,
            edge_index_format=edge_index_format,
            use_distance_bias=use_distance_bias,
        ).to(device)

        self.actor = URefInjectedGATMFActor(
            env=env,
            controller=controller,
            device=device,
        ).to(device)

        self.optim_actor = Adam(self.actor.parameters(), lr=1e-3)

    def apply(self, data: Data, rand: Optional[float] = 30) -> Tensor:
        """
        Test-time controller.

        rand < 0:
            actor-only mode, no original GCBF online gradient shield.

        rand >= 0:
            use original GCBF.apply(), i.e., actor + GCBF shield/refinement.
        """
        data = data.to(self.device)

        if rand is not None and rand < 0:
            with torch.no_grad():
                return self.actor(data).detach()

        return super().apply(data, rand=rand)