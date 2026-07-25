# GAM-CBF: Scalable Safe Multi-Agent Control

This repository contains a PyTorch implementation of safe multi-agent control methods built on top of the original GCBF-PyTorch codebase. The main method is **GAM-CBF**, a graph attention mean-field residual control framework with decentralized control barrier functions (CBFs). The code supports training, testing, logging, plotting learning curves, and evaluating scalability across different numbers of agents.

## Video Demos

Add project videos here, near the top of the README, so they appear on the GitHub homepage.

Example with a local GIF stored in the repository:

```markdown
![GAM-CBF SimpleDrone demo](assets/videos/simpledrone_demo.gif)
```

Example with an external video link:

```markdown
[Watch the GAM-CBF demo video](https://your-video-link)
```

Recommended location:

```text
assets/videos/
```

For GitHub README pages, short GIFs are usually the easiest option. If the video is large, upload it to a project website, YouTube, Bilibili, Google Drive, or GitHub release assets, and place the link in this section.

## Methods

The repository includes the following algorithms and baselines:

- `gam_cbf`: Graph Attention Mean-Field CBF with QP-guided residual supervision.
- `gatmf_gcbf_v4`: GAT-MF-GCBF variant with progress-aware test-time shielding.
- `gatmf_gcbf_v3`: GAT-MF-GCBF with density-aware graph attention mean-field residual policy.
- `gcbf`: Neural Graph Control Barrier Function baseline.
- `gcbf_plus_torch_v2`: Practical PyTorch GCBF+ baseline with target CBF and QP residual labels.
- `handcrafted_dec_cbf`: Hand-crafted decentralized CBF baseline.
- `mappo_lagrangian`: MAPPO-Lagrangian baseline with a mean-field global-state feature.
- `informarl_lagr`: MAPPO-Lagrangian with GNN information aggregation and max-over-time cost.
- `dgppo_torch`: PyTorch adaptation of DGPPO-style safe policy optimization.
- `nominal`: Nominal controller without learned safety correction.


![GAM-CBF UAV demo](4drone-2.mp4)

![GAM-CBF UAV demo](4drone.mp4)

## Environments

Three environments are supported:

- `SimpleCar`
- `SimpleDrone`
- `DubinsCar`

The main evaluation metrics are:

- **Success rate**: fraction of agents that both reach their goals and remain collision-free.
- **Safety rate**: fraction of agents that remain collision-free.
- **Reach rate**: fraction of agents that reach their goals.
- **Episode length**: number of simulation steps in an episode.

## Installation

Create a Python environment and install dependencies:

```bash
conda create -n safe-rl python=3.9
conda activate safe-rl
pip install -r requirements.txt
pip install -e .
```

Install PyTorch Geometric packages following the official instructions for your PyTorch and CUDA version:

```text
https://pytorch-geometric.readthedocs.io/
```

Some baselines that use QP targets or QP shielding require `cvxpy`.

## Training

Train GAM-CBF on SimpleDrone:

```bash
python train.py --algo gam_cbf --env SimpleDrone -n 32 --steps 50000
```

Train on other environments:

```bash
python train.py --algo gam_cbf --env SimpleCar -n 16 --steps 50000
python train.py --algo gam_cbf --env DubinsCar -n 16 --steps 50000
```

Common arguments:

- `--algo`: algorithm name.
- `--env`: environment name.
- `-n`, `--num-agents`: number of agents.
- `--steps`: number of training steps.
- `--seed`: random seed.
- `--gpu`: GPU id.
- `--cpu`: force CPU training.
- `--area-size`: environment area size.
- `--obs`: number of obstacles.
- `--batch-size`: training batch size.
- `--log-path`: log directory.

Training outputs are saved under:

```text
logs/<env>/<algo>/seed<seed>_<timestamp>/
```

Each run stores:

- `run_config.yaml`: reproducibility configuration.
- `train_eval_log.csv`: checkpoint evaluation metrics.
- `summary/`: TensorBoard scalar logs.
- `models/`: checkpoints, including final and best checkpoints.

## Testing

Test a trained checkpoint:

```bash
python test.py --path logs/SimpleDrone/gam_cbf/seed0_xxx --epi 20 --no-video -n 64
```

Test with video generation:

```bash
python test.py --path logs/SimpleDrone/gam_cbf/seed0_xxx --epi 5 -n 64
```

The generated videos are saved to:

```text
<run_dir>/videos/
```

GAM-CBF supports different test-time modes:

```bash
# Default: progress-aware gradient shield
python test.py --path <run_dir> --epi 20 --no-video -n 64

# Actor only
python test.py --path <run_dir> --epi 20 --no-video -n 64 --rand -1

# QP shield
python test.py --path <run_dir> --epi 20 --no-video -n 64 --rand -2
```

Testing outputs include:

- `test_summary.csv`: aggregate metrics.
- `test_episode_log.csv`: raw per-episode results.
- `test_agent_log.csv`: per-agent results.
- `test_config.yaml`: test configuration.

## Plotting Learning Curves

Plot training curves from `train_eval_log.csv`:

```bash
python plot_training_curves.py --task SimpleDrone
```

This generates separate figures for reward, safety rate, reach rate, success rate, and episode length.

Set algorithm colors:

```bash
python plot_training_curves.py --task SimpleDrone \
  --algo-color gam_cbf=red,gcbf_plus_torch_v2=blue,gcbf=green
```

Hide the legend:

```bash
python plot_training_curves.py --task SimpleDrone --no-legend
```

Figures are saved to:

```text
figures/training_curves/
```

## Filtering Runs

Filter seeds whose final metrics outperform a baseline:

```bash
python filter_better_than_baseline.py --baseline-algo gatmf_gcbf
```

The script compares the final reward, safety rate, and success rate in `train_eval_log.csv`, and saves selected runs to:

```text
figures/better_than_gatmf_baseline.csv
```

## Hyperparameters

Default hyperparameters are stored in:

```text
gcbf/trainer/hyperparams.yaml
```

To add or tune a method, add a section under each environment name, for example:

```yaml
SimpleDrone:
  gam_cbf:
    alpha: 1.0
    eps: 0.02
    inner_iter: 10
```

## Adding GAM-CBF to the Algorithm Registry

If `gam_cbf.py` has been added but `--algo gam_cbf` is not recognized, register it in:

```text
gcbf/algo/__init__.py
```

Add:

```python
from .gam_cbf import GAMCBF
```

Then add a branch in `make_algo()`:

```python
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
```

## Reproducibility

We recommend running each experiment with five independent random seeds:

```text
0, 1, 2, 3, 4
```

Report the mean and variance across seeds. For large-scale evaluation, use multiple agent counts such as:

```text
64, 128, 256, 512, 1024, 2048
```

Clearly distinguish scalability tests, where the environment size grows with the number of agents, from crowded-robustness tests, where the area size is fixed.


## Acknowledgement

This repository is developed based on the original GCBF-PyTorch codebase and includes additional safe MARL baselines and GAM-CBF variants for large-scale safe multi-agent control.
