import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from src.metrics_and_eval import EMOTION_DIM_NAMES


CONFIG_PATH = os.path.join("configs", "subject_day_contrastive.yaml")

LOSS_FIELDS: Sequence[Tuple[str, str]] = (
    ("train_total_loss", "train_total_loss"),
    ("train_contrastive_loss", "train_contrastive_loss"),
    ("train_reg_loss", "train_reg_loss"),
)

DISTANCE_FIELDS: Sequence[Tuple[str, str]] = (
    ("top1", "top1"),
    ("top5", "top5"),
)

REGRESSION_FIELDS: Sequence[Tuple[str, str]] = (
    ("train_r2", "train_r2"),
    ("train_r", "train_avg_r"),
    ("train_mae", "train_mae"),
    ("train_rmse", "train_rmse"),
    ("val_r2", "val_r2"),
    ("val_r", "val_avg_r"),
    ("val_mae", "val_mae"),
    ("val_rmse", "val_rmse"),
)

SUMMARY_FIELDS: Sequence[Tuple[str, str]] = (
    ("test_mse", "test_mse"),
    ("test_mae", "test_mae"),
    ("test_rmse", "test_rmse"),
    ("test_r2", "test_r2"),
    ("test_r", "test_avg_r"),
    ("test_top1", "test_top1"),
    ("test_top5", "test_top5"),
)


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_history(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_metric_cache_path(cfg: Dict[str, Any]) -> str:
    cache_dir = str(cfg["visualization"]["cache_dir"])
    ckpt_tag = os.path.basename(os.path.normpath(str(cfg["train"]["ckpt_dir"])))
    return os.path.join(cache_dir, f"{ckpt_tag}_metric_history.json")


def fmt_metric(name: str, value: Any) -> str:
    return f"{name}={float(value):.6f}"


def epoch_prefix(epoch_value: Any) -> str:
    return f"Epoch {int(float(epoch_value))}"


def build_epoch_metric_fields(history: Dict[str, Any]) -> List[Tuple[str, str]]:
    fields: List[Tuple[str, str]] = []
    for key, label in LOSS_FIELDS:
        if key in history:
            fields.append((key, label))
    for key, label in DISTANCE_FIELDS:
        if key in history:
            fields.append((key, label))
    for key, label in REGRESSION_FIELDS:
        if key in history:
            fields.append((key, label))
    return fields


def print_epoch_lines(history: Dict[str, Any]) -> None:
    epoch_fields = build_epoch_metric_fields(history)
    epochs = history["epochs"]

    for idx, epoch_value in enumerate(epochs):
        parts = [epoch_prefix(epoch_value)]
        for key, label in epoch_fields:
            parts.append(fmt_metric(label, history[key][idx]))
        print(" | ".join(parts))


def best_epoch_str(history: Dict[str, Any]) -> Optional[str]:
    if "best_epoch" not in history:
        return None
    return str(int(float(history["best_epoch"])))


def best_metric_part(history: Dict[str, Any]) -> Optional[str]:
    if "best_metric_name" not in history or "best_metric_value" not in history:
        return None
    metric_name = str(history["best_metric_name"])
    return fmt_metric(f"best_{metric_name}", history["best_metric_value"])


def test_max_r_part(history: Dict[str, Any]) -> Optional[str]:
    if "test_r_per_dim" not in history:
        return None
    values = [float(value) for value in history["test_r_per_dim"]]
    max_idx = max(range(len(values)), key=lambda idx: values[idx])
    dim_name = EMOTION_DIM_NAMES[max_idx] if max_idx < len(EMOTION_DIM_NAMES) else str(max_idx)
    return f"test_max_r={values[max_idx]:.6f}({dim_name})"


def print_summary(history: Dict[str, Any]) -> None:
    best_epoch = best_epoch_str(history)
    best_part = best_metric_part(history)

    if best_epoch is not None or best_part is not None:
        parts: List[str] = []
        if best_epoch is not None:
            parts.append(f"Best epoch={best_epoch}")
        if best_part is not None:
            parts.append(best_part)
        print(" | ".join(parts))

    summary_parts: List[str] = []
    for key, label in SUMMARY_FIELDS:
        if key in history:
            summary_parts.append(fmt_metric(label, history[key]))

    max_r_part = test_max_r_part(history)
    if max_r_part is not None:
        summary_parts.append(max_r_part)

    if summary_parts:
        print("Test summary | " + " | ".join(summary_parts))


def main() -> None:
    cfg = load_config(CONFIG_PATH)
    history_path = get_metric_cache_path(cfg)
    history = load_history(history_path)

    print(f"Config: {CONFIG_PATH}")
    print(f"Cache: {history_path}")
    print_epoch_lines(history)
    print_summary(history)


if __name__ == "__main__":
    main()
