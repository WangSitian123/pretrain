import glob
import json
import os
import re
from typing import Any, Dict, List, Optional

import yaml

from src.metrics_and_eval import EMOTION_DIM_NAMES


CKPT_TAG = "6l_7tf_norm"
CONFIG_PATH = os.path.join("configs", "subject_day_contrastive.yaml")


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_history(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def append_fold_suffix(path: str, subject_id: int) -> str:
    return f"{path}_le_sub{subject_id}"


def cache_path_for_subject(cache_dir: str, ckpt_tag: str, subject_id: int) -> str:
    fold_cache_dir = append_fold_suffix(cache_dir, subject_id)
    fold_ckpt_tag = append_fold_suffix(ckpt_tag, subject_id)
    return os.path.join(fold_cache_dir, f"{fold_ckpt_tag}_metric_history.json")


def scan_subject_ids(cache_dir: str, ckpt_tag: str) -> List[int]:
    pattern = os.path.join(
        f"{cache_dir}_le_sub*",
        f"{ckpt_tag}_le_sub*_metric_history.json",
    )
    subject_ids = []
    for path in glob.glob(pattern):
        match = re.search(r"_le_sub(\d+)_metric_history\.json$", os.path.basename(path))
        if match:
            subject_ids.append(int(match.group(1)))
    return sorted(set(subject_ids))


def resolve_subject_ids(cfg: Dict[str, Any], cache_dir: str, ckpt_tag: str) -> List[int]:
    leave_subject_ids = cfg["split"]["leave_subject_ids"]
    if leave_subject_ids == "all":
        return scan_subject_ids(cache_dir, ckpt_tag)
    return [int(subject_id) for subject_id in leave_subject_ids]


def fmt_metric(name: str, value: Any) -> str:
    return f"{name}={float(value):.6f}"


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
    if not values:
        return None
    max_idx = max(range(len(values)), key=lambda idx: values[idx])
    dim_name = EMOTION_DIM_NAMES[max_idx] if max_idx < len(EMOTION_DIM_NAMES) else str(max_idx)
    return f"test_max_r={values[max_idx]:.6f}({dim_name})"


def build_regression_line(history: Dict[str, Any]) -> Optional[str]:
    best_epoch = best_epoch_str(history)
    if best_epoch is None:
        return None

    parts = [f"Best epoch={best_epoch}"]
    best_part = best_metric_part(history)
    if best_part is not None:
        parts.append(best_part)

    for key, label in [
        ("test_mse", "test_mse"),
        ("test_mae", "test_mae"),
        ("test_rmse", "test_rmse"),
        ("test_r2", "test_r2"),
        ("test_r", "test_avg_r"),
    ]:
        if key in history:
            parts.append(fmt_metric(label, history[key]))

    max_r_part = test_max_r_part(history)
    if max_r_part is not None:
        parts.append(max_r_part)

    if len(parts) == 1:
        return None
    return " | ".join(parts)


def build_distance_line(history: Dict[str, Any]) -> Optional[str]:
    best_epoch = best_epoch_str(history)
    if best_epoch is None:
        return None

    parts = [f"Best epoch={best_epoch}"]
    if "test_top1" in history:
        parts.append(fmt_metric("test_top1", history["test_top1"]))
    if "test_top5" in history:
        parts.append(fmt_metric("test_top5", history["test_top5"]))

    if len(parts) == 1:
        return None
    return " | ".join(parts)


def print_subject_summary(subject_id: int, history: Dict[str, Any]) -> None:
    print(f"[LOSO]sub{subject_id}")

    regression_line = build_regression_line(history)
    if regression_line is not None:
        print(regression_line)

    distance_line = build_distance_line(history)
    if distance_line is not None:
        print(distance_line)


def main() -> None:
    cfg = load_config(CONFIG_PATH)
    cache_dir = str(cfg["visualization"]["cache_dir"])
    subject_ids = resolve_subject_ids(cfg, cache_dir, CKPT_TAG)

    for subject_id in subject_ids:
        history_path = cache_path_for_subject(cache_dir, CKPT_TAG, subject_id)
        history = load_history(history_path)
        print_subject_summary(subject_id, history)


if __name__ == "__main__":
    main()
