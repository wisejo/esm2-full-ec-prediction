import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


CANDIDATES = [
    {"name": "bce", "loss_mode": "bce", "pos_weight_cap": 0.0},
    {"name": "pos_weight_cap20", "loss_mode": "pos_weight", "pos_weight_cap": 20.0},
    {"name": "pos_weight_cap100", "loss_mode": "pos_weight", "pos_weight_cap": 100.0},
]


def parse_args():
    parser = argparse.ArgumentParser(description="Validation-only level-4 loss screening.")
    parser.add_argument(
        "--output_dir",
        default="outputs/loss_screen_v1",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train_samples", type=int, default=8192)
    parser.add_argument("--valid_samples", type=int, default=4096)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_script = Path(__file__).resolve().parent / "train.py"
    rows = []
    commands = []
    for candidate in CANDIDATES:
        run_name = f"screen_{candidate['name']}_s1234"
        candidate_dir = output_dir / candidate["name"]
        log_path = output_dir / f"{run_name}.log"
        command = [
            sys.executable,
            str(train_script),
            "--output_dir",
            str(candidate_dir),
            "--run_name",
            run_name,
            "--epochs",
            str(args.epochs),
            "--min_epochs",
            str(args.epochs),
            "--patience",
            "1",
            "--batch_size",
            "16",
            "--eval_batch_size",
            "16",
            "--head_lr",
            "1e-4",
            "--transformer_dim",
            "256",
            "--transformer_layers",
            "1",
            "--transformer_heads",
            "8",
            "--transformer_ff_dim",
            "512",
            "--pooling",
            "mean",
            "--loss_mode",
            candidate["loss_mode"],
            "--pos_weight_cap",
            str(candidate["pos_weight_cap"]),
            "--max_train_samples",
            str(args.train_samples),
            "--max_valid_samples",
            str(args.valid_samples),
            "--validation_only",
            "--seed",
            "1234",
            "--log_interval",
            "250",
        ]
        commands.append(command)
        print({"candidate": candidate["name"], "command": command}, flush=True)
        if args.dry_run:
            continue
        with log_path.open("w", encoding="utf-8") as log_handle:
            subprocess.run(command, check=True, stdout=log_handle, stderr=subprocess.STDOUT)
        metrics_path = candidate_dir / "results" / f"{run_name}_final_metrics.json"
        with metrics_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        known = payload["validation"]["known_vocabulary"]
        full = payload["validation"]["full_labels"]
        rows.append(
            {
                "candidate": candidate["name"],
                "loss_mode": candidate["loss_mode"],
                "pos_weight_cap": candidate["pos_weight_cap"],
                "best_epoch": payload["best_epoch"],
                "known_micro_f1": known["micro_f1"],
                "known_macro_f1": known["macro_f1_supported_labels"],
                "full_micro_f1": full["micro_f1"],
                "full_macro_f1": full["macro_f1_truth_labels"],
                "full_sample_f1": full["sample_f1"],
                "full_exact_match": full["exact_match"],
                "threshold_policy": payload["selected_threshold_policy"]["policy"],
                "global_threshold": payload["selected_threshold_policy"]["global_threshold"],
                "metrics_path": str(metrics_path),
            }
        )

    manifest = {
        "status": "dry_run" if args.dry_run else "complete",
        "selection_split": "validation only",
        "test_loaded": False,
        "fixed_parameters": {
            "head_lr": 1e-4,
            "transformer_dim": 256,
            "transformer_layers": 1,
            "transformer_heads": 8,
            "transformer_ff_dim": 512,
            "pooling": "mean",
            "seed": 1234,
            "epochs": args.epochs,
            "train_samples": args.train_samples,
            "valid_samples": args.valid_samples,
        },
        "candidates": CANDIDATES,
        "commands": commands,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    if rows:
        rows.sort(key=lambda row: row["known_micro_f1"], reverse=True)
        with (output_dir / "screen_summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (output_dir / "screen_ranking.json").write_text(
            json.dumps(rows, indent=2), encoding="utf-8"
        )
        print({"winner": rows[0], "summary": str(output_dir / "screen_summary.csv")})


if __name__ == "__main__":
    main()
