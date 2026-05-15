import copy
import os
import sys
from typing import Dict, List

from src.data_pipeline import PreparedData, prepare_data_context
from src.engine import load_config, run_training_from_config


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


def get_loso_summary_path(base_cfg: Dict) -> str:
    ckpt_dir = str(base_cfg["train"]["ckpt_dir"])
    ckpt_tag = os.path.basename(os.path.normpath(ckpt_dir))
    metric_curve_dir = str(base_cfg["visualization"]["metric_curve"]["output_dir"])
    vis_dir = os.path.dirname(os.path.normpath(metric_curve_dir))
    summary_dir = os.path.join(vis_dir, "metric")
    return os.path.join(summary_dir, f"{ckpt_tag}_train_loso_test_summary.txt")


def get_terminal_log_path(base_cfg: Dict) -> str:
    ckpt_dir = str(base_cfg["train"]["ckpt_dir"])
    ckpt_tag = os.path.basename(os.path.normpath(ckpt_dir))
    return os.path.join(os.path.dirname(__file__), "vis", "output", f"{ckpt_tag}.txt")


def append_loso_summary(summary_path: str, subject_id: int, ckpt_dir: str, summary_lines: List[str]) -> None:
    with open(summary_path, "a", encoding="utf-8") as f:
        f.write(f"[LOSO] leave subject {subject_id}\n")
        f.write(f"ckpt_dir={ckpt_dir}\n")
        for line in summary_lines:
            f.write(f"{line}\n")
        f.write("\n")


def average_summary_metrics(metric_sets: List[Dict[str, float]]) -> Dict[str, float]:
    metric_names: List[str] = []
    for metrics in metric_sets:
        for name in metrics:
            if name not in metric_names:
                metric_names.append(name)

    averages: Dict[str, float] = {}
    for name in metric_names:
        values = [metrics[name] for metrics in metric_sets if name in metrics]
        if values:
            averages[name] = sum(values) / len(values)
    return averages


def format_metric_parts(metrics: Dict[str, float], names: List[str]) -> str:
    return " | ".join(f"{name}={metrics[name]:.6f}" for name in names if name in metrics)


def append_loso_average(summary_path: str, metric_sets: List[Dict[str, float]]) -> None:
    averages = average_summary_metrics(metric_sets)
    best_metric_names = [name for name in averages if name.startswith("best_")]
    regression_names = best_metric_names + [
        "test_mse",
        "test_mae",
        "test_rmse",
        "test_r2",
        "test_avg_r",
    ]
    distance_names = ["test_top1", "test_top5"]
    regression_line = format_metric_parts(averages, regression_names)
    distance_line = format_metric_parts(averages, distance_names)

    with open(summary_path, "a", encoding="utf-8") as f:
        f.write("[LOSO] average\n")
        if regression_line:
            f.write(f"{regression_line}\n")
        if distance_line:
            f.write(f"{distance_line}\n")
        f.write("\n")


def main() -> None:
    config_path = os.path.join(
        os.path.dirname(__file__),
        "configs",
        "subject_day_contrastive.yaml",
    )
    base_cfg = load_config(config_path)
    data_context = prepare_data_context(base_cfg)
    subject_ids = resolve_loso_subject_ids(base_cfg, data_context)
    summary_path = get_loso_summary_path(base_cfg)
    terminal_log_path = get_terminal_log_path(base_cfg)
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    os.makedirs(os.path.dirname(terminal_log_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8"):
        pass

    with open(terminal_log_path, "w", encoding="utf-8") as log_file:
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        sys.stdout = TeeStream(original_stdout, log_file)
        sys.stderr = TeeStream(original_stderr, log_file)
        try:
            summary_metric_sets: List[Dict[str, float]] = []
            for subject_id in subject_ids:
                print(f"[LOSO] leave subject {subject_id}")
                fold_cfg = build_fold_config(base_cfg, subject_id)
                summary = run_training_from_config(fold_cfg, data_context=data_context)
                summary_lines = summary["summary_lines"]
                summary_metrics = summary["summary_metrics"]
                summary_metric_sets.append(summary_metrics)
                append_loso_summary(
                    summary_path=summary_path,
                    subject_id=subject_id,
                    ckpt_dir=str(fold_cfg["train"]["ckpt_dir"]),
                    summary_lines=summary_lines,
                )

            append_loso_average(summary_path, summary_metric_sets)
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


if __name__ == "__main__":
    main()
