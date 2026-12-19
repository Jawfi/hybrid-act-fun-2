"""One training run with validation-based checkpoint selection.

Output files per run (folder ``<dataset>_<method>_seed<k>``):
history.csv, summary.json, diagnostics_initial.json, diagnostics_selected.json, selected_model.pt,
training_state.pt, learning_curves.png/.pdf, protocol_config.json.

NOTE: this driver re-implements the run loop used for the reported runs from the training/evaluation/
diagnostic functions of the original notebook; use ``scripts/compare_history.py`` to compare a short
re-run against a saved ``history.csv``.
"""

import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .config import CONFIG
from .data import make_evaluation_loader, make_train_loader
from .diagnostics import collect_diagnostics
from .models import build_model, make_initial_affine_state
from .training import (
    TRAIN_DEVICE,
    evaluate_model,
    make_optimizer,
    require_finite_parameters,
    train_one_epoch,
)

HISTORY_FIELDS = [
    "epoch",
    "train_loss",
    "train_accuracy_percent",
    "validation_loss",
    "validation_accuracy_percent",
    "training_seconds",
    "validation_seconds",
]


def _write_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _plot_curves(history, run_dir, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, [r["train_loss"] for r in history], label="Training")
    axes[0].plot(epochs, [r["validation_loss"] for r in history], label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Loss")

    axes[1].plot(epochs, [r["train_accuracy_percent"] for r in history], label="Training")
    axes[1].plot(epochs, [r["validation_accuracy_percent"] for r in history], label="Validation")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy")

    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.25)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(run_dir / "learning_curves.png", dpi=200, bbox_inches="tight")
    fig.savefig(run_dir / "learning_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def run_training(datasets, dataset_name, method, seed, out_root, cfg=CONFIG, epochs=None,
                 device=TRAIN_DEVICE, verbose=True):
    assert cfg["test_evaluation_enabled"] is False
    assert cfg["training_dtype"] == "float32"

    epochs = int(cfg["epochs"] if epochs is None else epochs)

    run_dir = Path(out_root) / f"{dataset_name}_{method}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    affine_state = make_initial_affine_state(seed, cfg)
    model = build_model(method, affine_state, device=device, cfg=cfg)

    train_loader, train_sampler = make_train_loader(datasets, dataset_name, seed, cfg)
    validation_loader = make_evaluation_loader(datasets, dataset_name, "validation", cfg)
    optimizer = make_optimizer(model, cfg)

    _write_json(run_dir / "protocol_config.json", cfg)

    _write_json(
        run_dir / "diagnostics_initial.json",
        collect_diagnostics(model, datasets, dataset_name, device=device, cfg=cfg),
    )
    require_finite_parameters(model)

    history = []
    best = {"validation_loss": float("inf")}

    with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        f.flush()

        for epoch_index in range(epochs):
            training = train_one_epoch(
                model, train_loader, train_sampler, optimizer, epoch_index, device=device
            )

            validation_start = time.perf_counter()
            validation = evaluate_model(model, validation_loader, device=device)
            validation_seconds = time.perf_counter() - validation_start

            row = {
                "epoch": epoch_index + 1,
                "train_loss": training["loss"],
                "train_accuracy_percent": training["accuracy_percent"],
                "validation_loss": validation["loss"],
                "validation_accuracy_percent": validation["accuracy_percent"],
                "training_seconds": training["training_seconds"],
                "validation_seconds": validation_seconds,
            }

            # Strict inequality keeps the earliest epoch on ties.
            if row["validation_loss"] < best["validation_loss"]:
                best = {
                    "epoch": row["epoch"],
                    "validation_loss": row["validation_loss"],
                    "validation_accuracy_percent": row["validation_accuracy_percent"],
                    "state_dict": copy.deepcopy(model.state_dict()),
                }

            history.append(row)
            writer.writerow(row)
            f.flush()

            if verbose:
                print(
                    f"Epoch {row['epoch']:02d}/{epochs} | "
                    f"train loss={row['train_loss']:.4f} acc={row['train_accuracy_percent']:.2f}% | "
                    f"val loss={row['validation_loss']:.4f} acc={row['validation_accuracy_percent']:.2f}%",
                    flush=True,
                )

    selected_model = build_model(method, affine_state, device=device, cfg=cfg)
    selected_model.load_state_dict(best["state_dict"])

    _write_json(
        run_dir / "diagnostics_selected.json",
        collect_diagnostics(selected_model, datasets, dataset_name, device=device, cfg=cfg),
    )

    torch.save(
        {
            "epoch": best["epoch"],
            "method": method,
            "dataset": dataset_name,
            "seed": seed,
            "model_state_dict": best["state_dict"],
        },
        run_dir / "selected_model.pt",
    )

    torch.save(
        {
            "epoch": epochs,
            "method": method,
            "dataset": dataset_name,
            "seed": seed,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg,
        },
        run_dir / "training_state.pt",
    )

    summary = {
        "method": method,
        "dataset": dataset_name,
        "seed": seed,
        "completed_epochs": epochs,
        "selection_rule": "minimum validation cross-entropy; earliest epoch on ties",
        "selected_epoch": best["epoch"],
        "selected_validation_loss": best["validation_loss"],
        "selected_validation_accuracy_percent": best["validation_accuracy_percent"],
        "test_evaluated": False,
    }
    _write_json(run_dir / "summary.json", summary)

    _plot_curves(history, run_dir, f"{dataset_name} | {method} | seed={seed}")

    return run_dir, summary
