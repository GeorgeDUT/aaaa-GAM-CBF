import argparse
from pathlib import Path

import numpy as np
import pandas as pd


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

DEFAULT_TASKS = ["SimpleDrone", "DubinsCar", "SimpleCar"]
METRICS = {
    "reward": "reward_mean",
    "safe": "safe_mean",
    "success": "success_mean",
}


def resolve_task(task: str) -> str:
    key = task.replace("-", "_").lower()
    return TASK_ALIASES.get(key, task)


def parse_tasks(tasks):
    if not tasks:
        return DEFAULT_TASKS
    if len(tasks) == 1 and tasks[0].lower() == "all":
        return DEFAULT_TASKS
    return [resolve_task(task) for task in tasks]


def path_has_onhold(path: Path) -> bool:
    return any("onhold" in part.lower() for part in path.parts)


def infer_algo(log_path: Path, task: str) -> str:
    parts = log_path.parts
    try:
        idx = parts.index(task)
        return parts[idx + 1]
    except (ValueError, IndexError):
        return log_path.parent.parent.name


def infer_seed(log_path: Path) -> str:
    return log_path.parent.name


def read_final_row(log_path: Path):
    try:
        df = pd.read_csv(log_path)
    except Exception as exc:
        print(f"[skip] cannot read {log_path}: {exc}")
        return None
    if "step" not in df.columns:
        print(f"[skip] no step column: {log_path}")
        return None
    required = [col for col in METRICS.values() if col in df.columns]
    if not required:
        print(f"[skip] no comparable metric columns: {log_path}")
        return None
    df = df.sort_values("step").dropna(subset=["step"])
    if df.empty:
        return None
    return df.iloc[-1]


def collect_runs(logs_dir: Path, task: str):
    task_dir = logs_dir / task
    if not task_dir.exists():
        print(f"[skip] task log directory not found: {task_dir}")
        return []

    rows = []
    for log_path in task_dir.rglob("train_eval_log.csv"):
        if path_has_onhold(log_path):
            continue
        final = read_final_row(log_path)
        if final is None:
            continue
        row = {
            "task": task,
            "algo": infer_algo(log_path, task),
            "seed": infer_seed(log_path),
            "step": final.get("step", np.nan),
            "log_path": str(log_path),
        }
        for short_name, col in METRICS.items():
            row[short_name] = final.get(col, np.nan)
        rows.append(row)
    return rows


def choose_baseline_algo(df: pd.DataFrame, requested: str) -> str:
    algos = set(df["algo"].unique())
    if requested in algos:
        return requested
    aliases = {
        "gatmf_cbf": ["gatmf_gcbf", "gatmf_gcbf_v4", "gatmf_gcbf_v3", "gatmf_gcbf_plus_torch"],
        "gatmf_gcbf": ["gatmf_cbf", "gatmf_gcbf_v4", "gatmf_gcbf_v3", "gatmf_gcbf_plus_torch"],
    }
    for candidate in aliases.get(requested, []):
        if candidate in algos:
            print(f"[info] baseline '{requested}' not found; use '{candidate}' instead.")
            return candidate
    return requested


def baseline_values(base_df: pd.DataFrame, mode: str):
    values = {}
    for metric in METRICS.keys():
        series = base_df[metric].dropna()
        if series.empty:
            values[metric] = np.nan
        elif mode == "max":
            values[metric] = series.max()
        elif mode == "min":
            values[metric] = series.min()
        else:
            values[metric] = series.mean()
    return values


def compare_task(df: pd.DataFrame, task: str, baseline_algo: str, baseline_mode: str):
    task_df = df[df["task"] == task].copy()
    if task_df.empty:
        return pd.DataFrame(), None

    actual_baseline = choose_baseline_algo(task_df, baseline_algo)
    base_df = task_df[task_df["algo"] == actual_baseline]
    if base_df.empty:
        print(f"[skip] {task}: baseline algo not found: {baseline_algo}")
        return pd.DataFrame(), None

    base = baseline_values(base_df, baseline_mode)
    candidates = task_df[task_df["algo"] != actual_baseline].copy()
    if candidates.empty:
        return pd.DataFrame(), {"task": task, "baseline_algo": actual_baseline, **base}

    for metric, value in base.items():
        candidates[f"baseline_{metric}"] = value
        candidates[f"delta_{metric}"] = candidates[metric] - value
        candidates[f"better_{metric}"] = candidates[f"delta_{metric}"] > 0

    better_cols = [f"better_{metric}" for metric in METRICS.keys()]
    candidates["better_any"] = candidates[better_cols].any(axis=1)
    candidates["better_reason"] = candidates.apply(
        lambda row: ",".join(metric for metric in METRICS.keys() if bool(row[f"better_{metric}"])),
        axis=1,
    )
    selected = candidates[candidates["better_any"]].copy()
    selected = selected.sort_values(["task", "algo", "seed"])
    return selected, {"task": task, "baseline_algo": actual_baseline, **base}


def main():
    parser = argparse.ArgumentParser(
        description="Filter seeds whose final training-eval metrics beat a GATMF baseline."
    )
    parser.add_argument("--logs-dir", default="logs", help="Root logs directory.")
    parser.add_argument("--tasks", nargs="*", default=DEFAULT_TASKS,
                        help="Tasks to scan. Use 'all' or names like SimpleDrone SimpleCar DubinsCar.")
    parser.add_argument("--baseline-algo", default="gatmf_gcbf",
                        help="Baseline algorithm folder name. If gatmf_cbf is requested but absent, gatmf_gcbf is used when available.")
    parser.add_argument("--baseline-mode", choices=["mean", "max", "min"], default="mean",
                        help="How to combine multiple baseline runs before comparison.")
    parser.add_argument("--output", default="figures/better_than_gatmf_baseline.csv",
                        help="CSV file for selected seeds.")
    parser.add_argument("--all-runs-output", default="figures/final_train_eval_all_runs.csv",
                        help="CSV file for all parsed final metrics.")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    tasks = parse_tasks(args.tasks)

    rows = []
    for task in tasks:
        rows.extend(collect_runs(logs_dir, task))
    if not rows:
        raise RuntimeError(f"No train_eval_log.csv found under {logs_dir} for tasks: {tasks}")

    all_df = pd.DataFrame(rows)
    all_runs_output = Path(args.all_runs_output)
    all_runs_output.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(all_runs_output, index=False)

    selected_parts = []
    baseline_rows = []
    for task in tasks:
        selected, base = compare_task(all_df, task, args.baseline_algo, args.baseline_mode)
        if base is not None:
            baseline_rows.append(base)
        if not selected.empty:
            selected_parts.append(selected)

    if selected_parts:
        selected_df = pd.concat(selected_parts, ignore_index=True)
    else:
        selected_df = pd.DataFrame()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    selected_df.to_csv(output, index=False)

    print("baseline final metrics:")
    for row in baseline_rows:
        print(
            f"  {row['task']} / {row['baseline_algo']}: "
            f"reward={row['reward']:.4f}, safe={row['safe']:.4f}, success={row['success']:.4f}"
        )
    print(f"all runs saved: {all_runs_output}")
    print(f"selected seeds saved: {output}")
    print(f"selected count: {len(selected_df)}")

    if not selected_df.empty:
        cols = ["task", "algo", "seed", "better_reason", "reward", "safe", "success",
                "delta_reward", "delta_safe", "delta_success", "log_path"]
        print(selected_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
