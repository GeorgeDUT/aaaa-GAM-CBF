import torch

from typing import Optional

from .base import Algorithm
from .gcbf import GCBF
from .nominal import Nominal
from .macbf import MACBF
from ..env import MultiAgentEnv
from .gatmf_gcbf import GATMFGCBF
from .gcbf_plus_torch import GCBFPlusTorch
from .gcbf_plus_torch_v2 import GCBFPlusTorchV2
from .handcrafted_dec_cbf import HandcraftedDecCBF
from .mappo_lagrangian import MAPPOLagrangian
from .informarl_lagr import InforMARLLagr
from .dgppo_torch import DGPPOTorch
from .gatmf_gcbf_v2 import GATMFGCBFV2
from .gatmf_gcbf_v3 import GATMFGCBFV3
from .gatmf_gcbf_v4 import GATMFGCBFV4
from .gam_cbf import GAMCBF


def make_algo(
        algo: str,
        env: MultiAgentEnv,
        num_agents: int,
        node_dim: int,
        edge_dim: int,
        action_dim: int,
        device: torch.device,
        batch_size: int = 128,
        hyperparams: Optional[dict] = None
) -> Algorithm:
    if algo == 'nominal':
        return Nominal(
            env, num_agents, node_dim, edge_dim, action_dim, device
        )
    if algo == 'gcbf':
        return GCBF(
            env, num_agents, node_dim, edge_dim, action_dim, device, batch_size, hyperparams
        )
    elif algo == 'macbf':
        return MACBF(
            env, num_agents, node_dim, edge_dim, action_dim, device, batch_size, hyperparams
        )
    elif algo == 'gatmf_gcbf':
        return GATMFGCBF(
            env,
            num_agents,
            node_dim,
            edge_dim,
            action_dim,
            device,
            batch_size,
            hyperparams,
        )
    elif algo == "gcbf_plus_torch":
        return GCBFPlusTorch(
            env,
            num_agents,
            node_dim,
            edge_dim,
            action_dim,
            device,
            batch_size,
            hyperparams,
        )
    elif algo == "gatmf_gcbf_plus_torch":
        return GATMFGCBFPlusTorch(
            env,
            num_agents,
            node_dim,
            edge_dim,
            action_dim,
            device,
            batch_size,
            hyperparams,
        )
    elif algo == "gcbf_plus_torch_v2":
        return GCBFPlusTorchV2(
            env,
            num_agents,
            node_dim,
            edge_dim,
            action_dim,
            device,
            batch_size,
            hyperparams,
        )
    elif algo == "handcrafted_dec_cbf":
        return HandcraftedDecCBF(
            env,
            num_agents,
            node_dim,
            edge_dim,
            action_dim,
            device,
            batch_size,
            hyperparams,
        )
    elif algo == "mappo_lagrangian":
        return MAPPOLagrangian(
            env,
            num_agents,
            node_dim,
            edge_dim,
            action_dim,
            device,
            batch_size,
            hyperparams,
        )
    elif algo == "informarl_lagr":
        return InforMARLLagr(
            env,
            num_agents,
            node_dim,
            edge_dim,
            action_dim,
            device,
            batch_size,
            hyperparams,
        )
    elif algo == "dgppo_torch":
        return DGPPOTorch(
            env,
            num_agents,
            node_dim,
            edge_dim,
            action_dim,
            device,
            batch_size,
            hyperparams,
        )
    elif algo == "gatmf_gcbf_v2":
        return GATMFGCBFV2(
            env,
            num_agents,
            node_dim,
            edge_dim,
            action_dim,
            device,
            batch_size,
            hyperparams,
        )
    elif algo == "gatmf_gcbf_v3":
        return GATMFGCBFV3(
            env,
            num_agents,
            node_dim,
            edge_dim,
            action_dim,
            device,
            batch_size,
            hyperparams,
        )
    elif algo == "gatmf_gcbf_v4":
        return GATMFGCBFV3(
            env,
            num_agents,
            node_dim,
            edge_dim,
            action_dim,
            device,
            batch_size,
            hyperparams,
        )
    elif algo == "gam_cbf":
        return GAMCBF(
            env,
            num_agents,
            node_dim,
            edge_dim,
            action_dim,
            device,
            batch_size,
            hyperparams,
        )
    else:
        raise NotImplementedError('Unknown Algorithm!')
