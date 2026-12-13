#!/usr/bin/env python3
"""Backfill hasil training JointMatch baseline yang sudah selesai ke Weights & Biases.

Tidak menjalankan training. Sumber data: CSV/JSON/PNG di folder results notebook.
"""

import argparse
import ast
import json
from pathlib import Path

import pandas as pd
import wandb

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RUN_DIR = SCRIPT_DIR / "JointMatch_TubesDL" / "results" / "baseline_jointmatch_agnews"
IMAGE_KEYS = (
    ("learning_curves.png", "plots/learning_curves"),
    ("pseudo_label_quantity_quality.png", "plots/pseudo_label_quantity_quality"),
    ("classwise_pseudo_labels.png", "plots/classwise_pseudo_labels"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill metrik run JointMatch ke W&B tanpa training ulang."
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--project", default="deep-tubes")
    parser.add_argument("--entity", default=None)
    parser.add_argument("--group", default="jointmatch-baseline")
    parser.add_argument("--offline", action="store_true")
    return parser.parse_args()


def parse_list(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def init_run(args: argparse.Namespace, name: str, job_type: str, config: dict):
    kwargs = {
        "project": args.project,
        "entity": args.entity,
        "name": name,
        "group": args.group,
        "job_type": job_type,
        "tags": ["ag_news", "backfill"],
        "config": config,
        "reinit": True,
    }
    if args.offline:
        kwargs["mode"] = "offline"
    return wandb.init(**kwargs)


def log_seed_run(args, run_dir, config, seed, hist_path, summary_row, class_names, image_seed):
    run = init_run(args, f"jointmatch-baseline-seed{seed}", "seed", config)
    print(f"W&B run seed {seed}: {run.url}")

    hist = pd.read_csv(hist_path).sort_values("step")
    for _, row in hist.iterrows():
        metrics = {
            "val/acc": float(row["acc_val"]),
            "val/f1": float(row["f1_val"]),
            "psl/ratio": float(row["psl_ratio"]),
            "psl/correct": int(row["psl_correct"]),
            "psl/total": int(row["psl_total"]),
        }
        if pd.notna(row.get("acc_psl")):
            metrics["psl/acc"] = float(row["acc_psl"])
        for idx, acc in enumerate(parse_list(row["cw_acc_val"])):
            metrics[f"val/acc_{class_names[idx].replace('/', '_')}"] = float(acc)
        for idx in range(len(class_names)):
            metrics[f"psl/count_class_{idx}"] = int(row[f"cw_psl_c{idx}"])
        for idx, threshold in enumerate(parse_list(row["local_threshold"])):
            metrics[f"threshold/class_{idx}"] = float(threshold)
        for idx, prob in enumerate(parse_list(row["cw_avg_prob"])):
            metrics[f"prob_ema/class_{idx}"] = float(prob)
        wandb.log(metrics, step=int(row["step"]))

    classwise = parse_list(summary_row["classwise_test_acc"])
    run.summary.update(
        {
            "test/acc": float(summary_row["test_acc"]),
            "test/f1": float(summary_row["test_f1"]),
            "best_step": int(summary_row["best_step"]),
            "best_val_acc": float(summary_row["best_val_acc"]),
            "duration_min": float(summary_row["duration_min"]),
            **{
                f"test/acc_{class_names[idx].replace('/', '_')}": float(acc)
                for idx, acc in enumerate(classwise)
            },
        }
    )

    if seed == image_seed:
        for filename, key in IMAGE_KEYS:
            path = run_dir / filename
            if path.exists():
                wandb.log(
                    {key: wandb.Image(str(path), caption=f"jointmatch baseline, seed {seed}")}
                )

    wandb.finish()


def log_aggregate_run(args, run_dir, config):
    avg_path = run_dir / "summary_avgrun.csv"
    if not avg_path.exists():
        print("Lewati run agregat: summary_avgrun.csv tidak ditemukan")
        return

    avg = pd.read_csv(avg_path).iloc[0]
    acc_mean, acc_std = (float(part.strip()) for part in avg["Mean_std_acc"].split("±"))
    f1_mean, f1_std = (float(part.strip()) for part in avg["Mean_std_f1"].split("±"))

    run = init_run(args, "jointmatch-baseline-aggregate", "aggregate", config)
    print(f"W&B run agregat: {run.url}")
    run.summary.update(
        {
            "mean_test_acc": acc_mean,
            "std_test_acc": acc_std,
            "mean_test_f1": f1_mean,
            "std_test_f1": f1_std,
            "paper_acc": float(avg["paper_acc"]),
            "paper_f1": float(avg["paper_f1"]),
            "capaian_acc_pct": float(avg["capaian_acc_pct"]),
            "capaian_f1_pct": float(avg["capaian_f1_pct"]),
            "status": str(avg["status"]),
        }
    )

    confmat = run_dir / "confmat_norm.png"
    if confmat.exists():
        wandb.log(
            {"plots/confmat_norm": wandb.Image(str(confmat), caption="confusion matrix rata-rata 5 seed")}
        )

    wandb.finish()


def main():
    args = parse_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"Folder hasil tidak ditemukan: {run_dir}")

    config = json.loads((run_dir / "config_used.json").read_text(encoding="utf-8"))
    class_names = config["class_names"]
    summary = pd.read_csv(run_dir / "summary_per_seed.csv").set_index("seed")

    hist_files = sorted(run_dir.glob("training_statistics_seed*.csv"))
    if not hist_files:
        raise SystemExit(f"Tidak ada training_statistics_seed*.csv di {run_dir}")
    seeds = [int(path.stem.replace("training_statistics_seed", "")) for path in hist_files]
    image_seed = min(seeds)

    print(f"Backfill {len(seeds)} seed dari {run_dir}")
    for path, seed in zip(hist_files, seeds):
        log_seed_run(args, run_dir, config, seed, path, summary.loc[seed], class_names, image_seed)
    log_aggregate_run(args, run_dir, config)
    print("Selesai.")


if __name__ == "__main__":
    main()
