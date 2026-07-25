import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 16,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "legend.fontsize": 16,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
})

TASK_ALIASES = {
    "simplecar": "SimpleCar",
    "simple_car": "SimpleCar",
    "car": "SimpleCar",
    "simpledrone": "SimpleDrone",
    "simple_drone": "SimpleDrone",
    "drone": "SimpleDrone",
    "dubinscar": "DubinsCar",
    "dubincar": "DubinsCar",
    "dubins_car": "DubinsCar",
    "dubins": "DubinsCar",
}

METRICS = {
    "reward": "reward_mean",
    "safe": "safe_mean",
    "success": "success_mean",
    "length": "length_mean",
    "reach": "reach_mean",
}


def resolve_task(task: str) -> str:
    key = task.replace("-", "_").lower()
    return TASK_ALIASES.get(key, task)


def find_eval_logs(logs_dir: Path, task: str):
    task_dir = logs_dir / task
    if not task_dir.exists():
        raise FileNotFoundError(f"Task log directory not found: {task_dir}")
    for path in task_dir.rglob("train_eval_log.csv"):
        parts = [part.lower() for part in path.parts]
        if any("onhold" in part for part in parts):
            continue
        yield path


def infer_algo(log_path: Path, task: str) -> str:
    parts = log_path.parts
    try:
        idx = parts.index(task)
        return parts[idx + 1]
    except (ValueError, IndexError):
        return log_path.parent.parent.name


def load_runs(logs_dir: Path, task: str):
    runs = {}
    for log_path in find_eval_logs(logs_dir, task):
        try:
            df = pd.read_csv(log_path)
        except Exception as exc:
            print(f"[skip] cannot read {log_path}: {exc}")
            continue
        if "step" not in df.columns:
            print(f"[skip] no step column: {log_path}")
            continue
        df = df.sort_values("step")
        algo = infer_algo(log_path, task)
        runs.setdefault(algo, []).append((log_path, df))
    return runs


def parse_algo_colors(color_items):
    colors = {}
    for item in color_items or []:
        for pair in item.split(","):
            pair = pair.strip()
            if not pair:
                continue
            if "=" not in pair:
                raise ValueError(f"Invalid color item '{pair}'. Use algo=color, e.g. gatmf_gcbf=#1f77b4")
            algo, color = pair.split("=", 1)
            colors[algo.strip()] = color.strip()
    return colors


def aggregate_runs(run_dfs, metric: str):
    series = []
    for _, df in run_dfs:
        if metric not in df.columns:
            continue
        s = df[["step", metric]].dropna().drop_duplicates("step", keep="last")
        if not s.empty:
            series.append(s.set_index("step")[metric])
    if not series:
        return None

    all_steps = sorted(set().union(*[set(s.index.tolist()) for s in series]))
    aligned = []
    for s in series:
        aligned.append(s.reindex(all_steps).interpolate(method="index").ffill().bfill())
    arr = np.vstack([s.to_numpy(dtype=float) for s in aligned])
    return {
        "steps": np.asarray(all_steps, dtype=float),
        "mean": arr.mean(axis=0),
        "min": arr.min(axis=0),
        "max": arr.max(axis=0),
        "num_runs": len(aligned),
    }


def plot_panel(ax, runs, metric_key: str, title: str, algo_colors: dict):
    metric = METRICS[metric_key]
    plotted = False
    for algo in sorted(runs.keys()):
        agg = aggregate_runs(runs[algo], metric)
        if agg is None:
            continue
        color = algo_colors.get(algo)
        line, = ax.plot(agg["steps"], agg["mean"], label=algo, linewidth=2, color=color)
        ax.fill_between(agg["steps"], agg["min"], agg["max"], color=line.get_color(), alpha=0.18, linewidth=0)
        plotted = True
    ax.set_title(title)
    ax.set_xlabel("Training steps")
    ax.grid(True, alpha=0.25)
    if metric_key in {"safe", "reach", "success"}:
        ax.set_ylim(-0.03, 1.03)
    return plotted


def make_plots(runs, task: str, output_dir: Path, show: bool, algo_colors: dict, legend: bool):
    output_dir.mkdir(parents=True, exist_ok=True)

    figures = [
        ("reward", "Reward"),
        ("safe", "Safe Rate"),
        ("success", "Success Rate"),
        ("length", "Episode Length"),
        ("reach", "Reach Rate"),
    ]

    for metric_key, title in figures:
        fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.5))
        plotted = plot_panel(ax, runs, metric_key, title, algo_colors)
        if not plotted:
            plt.close(fig)
            continue
        handles, labels = ax.get_legend_handles_labels()
        if legend and handles:
            ax.legend(loc="best", frameon=False)
        # fig.suptitle(f"{task} {title}")
        fig.tight_layout()
        out_path = output_dir / f"{task}_{metric_key}.png"
        fig.savefig(out_path, dpi=300)
        print(f"saved: {out_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot training evaluation curves from train_eval_log.csv files.")
    parser.add_argument("--task", "--env", default="SimpleDrone",
                        help="Task/env name: SimpleCar, SimpleDrone, DubinsCar. Aliases like simplecar/dubincar are accepted.")
    parser.add_argument("--logs-dir", default="logs", help="Root logs directory.")
    parser.add_argument("--output-dir", default="figures/training_curves", help="Directory to save figures.")
    parser.add_argument("--algo-color", action="append", default=[],
                        help="Set algorithm colors. Use repeated args or comma list, e.g. --algo-color gatmf_gcbf=#1f77b4,mappo_lagrangian=#ff7f0e")
    legend_group = parser.add_mutually_exclusive_group()
    legend_group.add_argument("--legend", dest="legend", action="store_true", help="Show legend.")
    legend_group.add_argument("--no-legend", dest="legend", action="store_false", help="Hide legend.")
    parser.set_defaults(legend=True)
    parser.add_argument("--show", action="store_true", help="Show figures interactively.")
    args = parser.parse_args()

    task = resolve_task(args.task)
    logs_dir = Path(args.logs_dir)
    output_dir = Path(args.output_dir)
    algo_colors = parse_algo_colors(args.algo_color)
    runs = load_runs(logs_dir, task)
    if not runs:
        raise RuntimeError(f"No train_eval_log.csv found for {task} under {logs_dir}.")

    print("loaded runs:")
    for algo, algo_runs in sorted(runs.items()):
        print(f"  {algo}: {len(algo_runs)}")
    make_plots(runs, task, output_dir, args.show, algo_colors, args.legend)


if __name__ == "__main__":
    main()
