import copy
import os
import sys
from typing import Dict, List, Literal

from src.config_validator import validate_config_options
from src.data_pipeline import PreparedData, prepare_data_context
from src.engine import run_training_from_config


RunStrategy = Literal["within_subject", "loso"]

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


class TerminalLog:
    def __init__(self, log_path: str) -> None:
        self.log_path = log_path
        self.log_file = None
        self.original_stdout = None
        self.original_stderr = None

    def __enter__(self) -> None:
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        self.log_file = open(self.log_path, "w", encoding="utf-8")
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        sys.stdout = TeeStream(self.original_stdout, self.log_file)
        sys.stderr = TeeStream(self.original_stderr, self.log_file)

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        sys.stdout = self.original_stdout
        sys.stderr = self.original_stderr
        self.log_file.close()
        return False


def get_ckpt_dir_name(cfg: Dict) -> str:
    return os.path.basename(os.path.normpath(str(cfg["train"]["ckpt_dir"])))


def get_terminal_log_path(cfg: Dict) -> str:
    ckpt_tag = get_ckpt_dir_name(cfg)
    return os.path.join(os.path.dirname(__file__), "vis", "output", f"{ckpt_tag}.txt")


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


def print_summary_metrics(summary_metrics: Dict[str, float]) -> None:
    if not summary_metrics:
        print("[Summary Metrics] no summary metrics")
        return
    metric_text = ", ".join(
        f"{metric_name}={float(metric_value):.6f}"
        for metric_name, metric_value in summary_metrics.items()
    )
    print(f"[Summary Metrics] {metric_text}")


def run_within_subject_training(cfg: Dict) -> None:
    with TerminalLog(get_terminal_log_path(cfg)):
        print(get_ckpt_dir_name(cfg))
        data_context = prepare_data_context(cfg)
        summary = run_training_from_config(cfg, data_context)
        print_summary_metrics(summary["summary_metrics"])


def run_loso_training(base_cfg: Dict) -> None:
    with TerminalLog(get_terminal_log_path(base_cfg)):
        print(get_ckpt_dir_name(base_cfg))
        data_context = prepare_data_context(base_cfg)
        subject_ids = resolve_loso_subject_ids(base_cfg, data_context)
        summary_metric_sets: List[Dict[str, float]] = []
        for subject_id in subject_ids:
            print(f"[LOSO] leave subject {subject_id}")
            fold_cfg = build_fold_config(base_cfg, subject_id)
            summary = run_training_from_config(fold_cfg, data_context)
            summary_metric_sets.append(summary["summary_metrics"])
        if str(base_cfg["train"]["mode"]).strip().lower() == "eval" and all(
            not metrics for metrics in summary_metric_sets
        ):
            print("[LOSO Average] no summary metrics")
            return
        averaged_metrics = average_loso_summary_metrics(summary_metric_sets)
        metric_text = ", ".join(
            f"{metric_name}={averaged_metrics[metric_name]:.6f}"
            for metric_name in LOSO_AVERAGE_METRIC_NAMES
        )
        print(f"[LOSO Average] {metric_text}")


def run_training_pipeline(cfg: Dict, run_strategy: RunStrategy) -> None:
    validate_config_options(cfg)
    if run_strategy == "within_subject":
        run_within_subject_training(cfg)
        return
    if run_strategy == "loso":
        run_loso_training(cfg)
        return
    raise ValueError(f"Unsupported run_strategy: {run_strategy}")
