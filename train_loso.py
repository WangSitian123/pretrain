import copy
import os
import sys
from typing import Dict, List

from src.data_pipeline import PreparedData, prepare_data_context
from src.engine import (
    load_config,
    run_training_from_config,
)


LOSO_AVERAGE_METRIC_NAMES = (
    "test_mse",
    "test_mae",
    "test_rmse",
    "test_r2",
    "test_avg_r",
    "test_max_r",
    "test_top1",
    "test_top5",
)


class TeeStream:
    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def append_fold_suffix(path: str, subject_id: int) -> str:
    return f"{path}_le_sub{subject_id}"


def build_fold_config(base_cfg: Dict, subject_id: int) -> Dict:
    cfg = copy.deepcopy(base_cfg)
    split_cfg = cfg["split"]
    split_cfg["strategy"] = "cross_subject"
    split_cfg["leave_subject_id"] = subject_id
    split_cfg["is_loso_fold"] = True

    cfg["train"]["ckpt_dir"] = append_fold_suffix(str(cfg["train"]["ckpt_dir"]), subject_id)
    cfg["visualization"]["cache_dir"] = append_fold_suffix(str(cfg["visualization"]["cache_dir"]), subject_id)
    cfg["visualization"]["heatmap"]["output_dir"] = append_fold_suffix(
        str(cfg["visualization"]["heatmap"]["output_dir"]),
        subject_id,
    )
    cfg["visualization"]["metric_curve"]["output_dir"] = append_fold_suffix(
        str(cfg["visualization"]["metric_curve"]["output_dir"]),
        subject_id,
    )
    return cfg


def resolve_loso_subject_ids(cfg: Dict, data_context: PreparedData) -> List[int]:
    leave_subject_ids = cfg["split"]["leave_subject_ids"]
    if leave_subject_ids == "all":
        return data_context.raw_subject_ids
    return [int(subject_id) for subject_id in leave_subject_ids]


def get_terminal_log_path(base_cfg: Dict) -> str:
    ckpt_dir = str(base_cfg["train"]["ckpt_dir"])
    ckpt_tag = os.path.basename(os.path.normpath(ckpt_dir))
    return os.path.join(os.path.dirname(__file__), "vis", "output", f"{ckpt_tag}.txt")


def get_ckpt_dir_name(cfg: Dict) -> str:
    return os.path.basename(os.path.normpath(str(cfg["train"]["ckpt_dir"])))


def average_loso_summary_metrics(metric_sets: List[Dict[str, float]]) -> Dict[str, float]:
    if not metric_sets:
        raise ValueError("No LOSO fold metrics were collected.")

    averaged_metrics: Dict[str, float] = {}
    for metric_name in LOSO_AVERAGE_METRIC_NAMES:
        missing_fold_indices = [idx for idx, metrics in enumerate(metric_sets) if metric_name not in metrics]
        if missing_fold_indices:
            raise KeyError(
                f"Missing LOSO metric {metric_name} in fold indices: {missing_fold_indices}"
            )
        values = [float(metrics[metric_name]) for metrics in metric_sets]
        averaged_metrics[metric_name] = sum(values) / len(values)
    return averaged_metrics


def main() -> None:
    config_path = os.path.join(
        os.path.dirname(__file__),
        "configs",
        "subject_day_contrastive.yaml",
    )
    base_cfg = load_config(config_path)
    terminal_log_path = get_terminal_log_path(base_cfg)
    os.makedirs(os.path.dirname(terminal_log_path), exist_ok=True)

    with open(terminal_log_path, "w", encoding="utf-8") as log_file:
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        sys.stdout = TeeStream(original_stdout, log_file)
        sys.stderr = TeeStream(original_stderr, log_file)
        try:
            print(get_ckpt_dir_name(base_cfg))
            data_context = prepare_data_context(base_cfg)
            subject_ids = resolve_loso_subject_ids(base_cfg, data_context)
            summary_metric_sets: List[Dict[str, float]] = []
            for subject_id in subject_ids:
                print(f"[LOSO] leave subject {subject_id}")
                fold_cfg = build_fold_config(base_cfg, subject_id)
                summary = run_training_from_config(fold_cfg, data_context=data_context)
                summary_metric_sets.append(summary["summary_metrics"])
            averaged_metrics = average_loso_summary_metrics(summary_metric_sets)
            metric_text = ", ".join(
                f"{metric_name}={averaged_metrics[metric_name]:.6f}"
                for metric_name in LOSO_AVERAGE_METRIC_NAMES
            )
            print(f"[LOSO Average] {metric_text}")
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


if __name__ == "__main__":
    main()
