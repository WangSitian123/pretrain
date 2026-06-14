from typing import Any, Dict, List, Tuple


def _normalize_config_option(section: Dict[str, Any], key: str, allowed_values: Tuple[str, ...], path: str) -> None:
    raw_value = section[key]
    if not isinstance(raw_value, str):
        raise ValueError(f"{path} must be a string, got {type(raw_value).__name__}")
    value = raw_value.strip().lower()
    if value not in allowed_values:
        allowed_text = ", ".join(allowed_values)
        raise ValueError(f"Unsupported {path}: {value}. Expected one of: {allowed_text}")
    section[key] = value


def _normalize_optional_config_option(
    section: Dict[str, Any],
    key: str,
    allowed_values: Tuple[str, ...],
    default_value: str,
    path: str,
) -> None:
    if key not in section:
        section[key] = default_value
        return
    _normalize_config_option(section, key, allowed_values, path)


def _normalize_nonempty_string(section: Dict[str, Any], key: str, path: str) -> None:
    raw_value = section[key]
    if not isinstance(raw_value, str):
        raise ValueError(f"{path} must be a string, got {type(raw_value).__name__}")
    value = raw_value.strip()
    if value == "":
        raise ValueError(f"{path} must be a non-empty string")
    section[key] = value


def _normalize_string(section: Dict[str, Any], key: str, path: str) -> None:
    raw_value = section[key]
    if not isinstance(raw_value, str):
        raise ValueError(f"{path} must be a string, got {type(raw_value).__name__}")
    section[key] = raw_value.strip()


def _normalize_train_device(cfg: Dict) -> None:
    raw_device = cfg["train"]["device"]
    if not isinstance(raw_device, str):
        raise ValueError(f"train.device must be a string, got {type(raw_device).__name__}")
    device = raw_device.strip().lower().replace(" ", "")
    if device == "cpu":
        cfg["train"]["device"] = device
        return
    if device.startswith("cuda:"):
        cuda_suffix = device.split(":", 1)[1]
        if cuda_suffix.isdigit():
            cfg["train"]["device"] = f"cuda:{int(cuda_suffix)}"
            return
    raise ValueError(f"Unsupported train.device: {device}. Expected cpu or cuda:<non-negative integer>")


def _validate_leave_subject_ids(cfg: Dict) -> None:
    leave_subject_ids = cfg["split"]["leave_subject_ids"]
    if isinstance(leave_subject_ids, str):
        value = leave_subject_ids.strip().lower()
        if value != "all":
            raise ValueError(
                "Unsupported split.leave_subject_ids string: "
                f"{value}. Expected all or a list of subject ids"
            )
        cfg["split"]["leave_subject_ids"] = value
        return
    if not isinstance(leave_subject_ids, list):
        raise ValueError(
            "split.leave_subject_ids must be 'all' or a list of subject ids, "
            f"got {type(leave_subject_ids).__name__}"
        )
    normalized_subject_ids: List[int] = []
    for idx, subject_id in enumerate(leave_subject_ids):
        if isinstance(subject_id, bool):
            raise ValueError(
                f"split.leave_subject_ids[{idx}] must be convertible to int, got {subject_id!r}"
            )
        if isinstance(subject_id, int):
            normalized_subject_ids.append(subject_id)
            continue
        if isinstance(subject_id, str):
            text = subject_id.strip()
            digits = text[1:] if text.startswith(("+", "-")) else text
            if digits.isdigit():
                normalized_subject_ids.append(int(text))
                continue
        raise ValueError(
            f"split.leave_subject_ids[{idx}] must be convertible to int, got {subject_id!r}"
        )
    cfg["split"]["leave_subject_ids"] = normalized_subject_ids


def validate_config_options(cfg: Dict) -> None:
    _normalize_nonempty_string(cfg["data"], "h5_dir", "data.h5_dir")
    _normalize_nonempty_string(cfg["data"], "h5_glob", "data.h5_glob")
    _normalize_config_option(cfg["train"], "mode", ("train", "eval"), "train.mode")
    _normalize_train_device(cfg)
    _normalize_nonempty_string(cfg["train"], "ckpt_dir", "train.ckpt_dir")
    _normalize_config_option(
        cfg["split"],
        "strategy",
        ("within_subject", "cross_subject"),
        "split.strategy",
    )
    _normalize_config_option(
        cfg["split"],
        "split_mode",
        ("train_val", "train_val_test"),
        "split.split_mode",
    )
    _validate_leave_subject_ids(cfg)
    _normalize_config_option(
        cfg["model"],
        "condition_q_mode",
        ("subject_day_specific", "shared_subject_day", "token_self"),
        "model.condition_q_mode",
    )
    _normalize_config_option(cfg["loss"], "reg_type", ("mse",), "loss.reg_type")
    _normalize_optional_config_option(
        cfg["val"],
        "head",
        ("distance", "regression", "both"),
        "distance",
        "val.head",
    )
    _normalize_config_option(cfg["val"], "best_metric", ("avg_r", "mae", "rmse"), "val.best_metric")
    _normalize_config_option(
        cfg["val"],
        "r_aggregation",
        ("pooled", "per_subject_mean"),
        "val.r_aggregation",
    )
    _normalize_nonempty_string(cfg["visualization"], "cache_dir", "visualization.cache_dir")
    _normalize_nonempty_string(
        cfg["visualization"]["heatmap"],
        "output_dir",
        "visualization.heatmap.output_dir",
    )
    _normalize_string(
        cfg["visualization"]["heatmap"],
        "cache_file",
        "visualization.heatmap.cache_file",
    )
    _normalize_nonempty_string(cfg["visualization"]["heatmap"], "cmap", "visualization.heatmap.cmap")
    _normalize_nonempty_string(
        cfg["visualization"]["heatmap"],
        "subject_bar_palette",
        "visualization.heatmap.subject_bar_palette",
    )
    _normalize_config_option(
        cfg["visualization"]["heatmap"],
        "sampling",
        ("stratified_by_trial", "random"),
        "visualization.heatmap.sampling",
    )
    _normalize_nonempty_string(
        cfg["visualization"]["metric_curve"],
        "output_dir",
        "visualization.metric_curve.output_dir",
    )
