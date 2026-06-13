import json
import os
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, cast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch

from .data_pipeline import build_dataloaders_and_pairs, build_valid_mask_from_trial_uid
from .metrics_and_eval import EMOTION_DIM_NAMES
from .modeling import SubjectDayConditionedContrastiveModel


# 线粗细（line width）
CURVE_LINE_WIDTH = 1
# 点大小（marker size）
CURVE_MARKER_SIZE = 1.0
# 纵轴上下边界扩展比例（相对当前 min-max）
CURVE_Y_PAD_RATIO = 0.08
CURVE_FIG_WIDTH = 10
CURVE_FIG_PANEL_HEIGHT = 4
CURVE_TITLE_FONT_SIZE = 14
CURVE_AXIS_LABEL_FONT_SIZE = 11
CURVE_TICK_LABEL_FONT_SIZE = 10
CURVE_LEGEND_FONT_SIZE = 9
NONFINITE_PREVIEW_LIMIT = 16


@dataclass
class HeatmapStaticContext:
    train_bank_loader: Any
    val_loader: Any
    train_order: torch.Tensor
    val_order: torch.Tensor
    train_idx: torch.Tensor
    val_idx: torch.Tensor
    train_t_sorted: torch.Tensor
    val_t_sorted: torch.Tensor
    train_sub_sorted: torch.Tensor
    val_sub_sorted: torch.Tensor
    train_label_dist: np.ndarray
    val_label_dist: np.ndarray


def get_vis_cfg(cfg: Dict) -> Dict[str, Any]:
    vis = cast(Dict[str, Any], cfg.get("visualization", {}))
    heat = cast(Dict[str, Any], vis.get("heatmap", {}))
    curve = cast(Dict[str, Any], vis.get("metric_curve", {}))
    return {
        "cache_dir": str(vis.get("cache_dir", os.path.join("vis", "cache"))),
        "heatmap": {
            "enabled": bool(heat.get("enabled", False)),
            "output_dir": str(heat.get("output_dir", os.path.join("vis", "dis_hmap"))),
            "max_samples": int(heat.get("max_samples", 512)),
            "sampling": str(heat.get("sampling", "stratified_by_trial")),
            "cmap": str(heat.get("cmap", "viridis")),
            "dpi": int(heat.get("dpi", 300)),
            "use_cache": bool(heat.get("use_cache", True)),
            "cache_file": str(heat.get("cache_file", "")),
            "mark_subjects": bool(heat.get("mark_subjects", True)),
            "subject_bar_palette": str(heat.get("subject_bar_palette", "tab20")),
            "subject_bar_thickness": float(heat.get("subject_bar_thickness", 0.02)),
            "subject_bar_pad": float(heat.get("subject_bar_pad", 0.01)),
        },
        "metric_curve": {
            "enabled": bool(curve.get("enabled", False)),
            "output_dir": str(curve.get("output_dir", os.path.join("vis", "metric_curve"))),
            "dpi": int(curve.get("dpi", 300)),
            "use_cache": bool(curve.get("use_cache", False)),
            "plot_avg_regression_curve": bool(curve.get("plot_avg_regression_curve", True)),
            "plot_per_dim_regression_curve": bool(curve.get("plot_per_dim_regression_curve", True)),
        },
    }


def collect_labels_from_loader(data_loader) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    y_all: List[torch.Tensor] = []
    sub_id_all: List[torch.Tensor] = []
    trial_uid_all: List[torch.Tensor] = []
    local_idx_all: List[torch.Tensor] = []
    for batch in data_loader:
        y_all.append(batch["y"].to(torch.float32))
        sub_id_all.append(batch["sub_id"].to(torch.long))
        trial_uid_all.append(batch["trial_uid"].to(torch.long))
        local_idx_all.append(batch["local_index"].to(torch.long))
    return (
        torch.cat(y_all, dim=0),
        torch.cat(sub_id_all, dim=0),
        torch.cat(trial_uid_all, dim=0),
        torch.cat(local_idx_all, dim=0),
    )


@torch.no_grad()
def collect_embeddings_labels_trial(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    z_all: List[torch.Tensor] = []
    y_all: List[torch.Tensor] = []
    sub_id_all: List[torch.Tensor] = []
    trial_uid_all: List[torch.Tensor] = []
    local_idx_all: List[torch.Tensor] = []

    for batch in data_loader:
        x = batch["x"].to(device)
        sub_id = batch["sub_id"].to(device)
        day_id = batch["day_id"].to(device)

        out = model(x=x, sub_id=sub_id, day_id=day_id)
        z_all.append(out["z"].detach().to(torch.float32).cpu())
        y_all.append(batch["y"].to(torch.float32).cpu())
        sub_id_all.append(batch["sub_id"].to(torch.long).cpu())
        trial_uid_all.append(batch["trial_uid"].to(torch.long).cpu())
        local_idx_all.append(batch["local_index"].to(torch.long).cpu())

    return (
        torch.cat(z_all, dim=0),
        torch.cat(y_all, dim=0),
        torch.cat(sub_id_all, dim=0),
        torch.cat(trial_uid_all, dim=0),
        torch.cat(local_idx_all, dim=0),
    )


def subsample_indices_by_trial(
    trial_uid: torch.Tensor,
    max_samples: int,
    seed: int,
    sampling: str,
) -> torch.Tensor:
    n = int(trial_uid.shape[0])

    rng = np.random.default_rng(seed)
    if sampling == "random": # 无放回随机选 max_samples 个索引
        chosen = rng.choice(n, size=max_samples, replace=False)
        return torch.tensor(chosen, dtype=torch.long)

    uid_np = trial_uid.cpu().numpy()
    unique_trials = np.unique(uid_np)
    trial_to_indices: Dict[int, np.ndarray] = {}
    ptr: Dict[int, int] = {}
    for t in unique_trials:
        idx = np.where(uid_np == t)[0]
        idx = rng.permutation(idx)
        trial_to_indices[int(t)] = idx
        ptr[int(t)] = 0

    order = rng.permutation(unique_trials).tolist()
    selected: List[int] = []

    while len(selected) < max_samples:
        for t in order:
            tid = int(t)
            p = ptr[tid]
            arr = trial_to_indices[tid]
            if p < len(arr):
                selected.append(int(arr[p]))
                ptr[tid] = p + 1
                if len(selected) >= max_samples:
                    break

    return torch.tensor(selected[:max_samples], dtype=torch.long)


def build_sort_order(sub_id: torch.Tensor, trial_uid: torch.Tensor, local_idx: torch.Tensor) -> torch.Tensor:
    order = np.lexsort(
        (
            local_idx.cpu().numpy(),
            trial_uid.cpu().numpy(),
            sub_id.cpu().numpy(),
        )
    )
    return torch.from_numpy(order).to(torch.long)


def masked_pairwise_distance(feats: torch.Tensor, trial_uid: torch.Tensor) -> np.ndarray:
    dist = torch.cdist(feats, feats, p=2)
    valid_mask = build_valid_mask_from_trial_uid(trial_uid)
    dist[~valid_mask] = float("inf")
    n = dist.shape[0]
    dist[torch.arange(n), torch.arange(n)] = float("inf")
    return dist.numpy()


def finite_range(mats: List[np.ndarray]) -> Tuple[float, float]:
    finite_chunks = [m[np.isfinite(m)] for m in mats if np.any(np.isfinite(m))]
    if not finite_chunks:
        raise ValueError("No finite values found while computing visualization range.")
    vals = np.concatenate(finite_chunks, axis=0)
    return float(np.quantile(vals, 0.01)), float(np.quantile(vals, 0.99))


def _format_nonfinite_positions(mask: np.ndarray, max_items: int = NONFINITE_PREVIEW_LIMIT) -> str:
    positions = np.argwhere(mask)
    if positions.size == 0:
        return "[]"
    preview = positions[:max_items].tolist()
    suffix = "" if positions.shape[0] <= max_items else f" ... total={positions.shape[0]}"
    return f"{preview}{suffix}"


def _build_expected_nonfinite_mask(trial_uid_sorted: Any) -> np.ndarray:
    trial_uid_tensor = trial_uid_sorted if isinstance(trial_uid_sorted, torch.Tensor) else torch.as_tensor(trial_uid_sorted)
    valid_mask = build_valid_mask_from_trial_uid(trial_uid_tensor.to(torch.long))
    expected_invalid_mask = (~valid_mask).cpu().numpy()
    n = expected_invalid_mask.shape[0]
    diag_idx = np.arange(n)
    expected_invalid_mask[diag_idx, diag_idx] = True
    return expected_invalid_mask


def _warn_nonfinite_matrix(
    name: str,
    matrix: np.ndarray,
    expected_invalid_mask: Optional[np.ndarray] = None,
) -> None:
    invalid_mask = ~np.isfinite(matrix)
    if not np.any(invalid_mask):
        return
    unexpected_invalid_mask = invalid_mask.copy()
    if expected_invalid_mask is not None:
        unexpected_invalid_mask &= ~expected_invalid_mask
    if not np.any(unexpected_invalid_mask):
        return
    warnings.warn(
        f"[Vis] unexpected non-finite values in {name}: count={int(np.count_nonzero(unexpected_invalid_mask))}",
        stacklevel=2,
    )


def _warn_nonfinite_series(name: str, values: np.ndarray) -> None:
    invalid_mask = ~np.isfinite(values)
    if not np.any(invalid_mask):
        return
    bad_indices = np.flatnonzero(invalid_mask)
    preview_idx = bad_indices[:NONFINITE_PREVIEW_LIMIT].tolist()
    preview_values = values[bad_indices][:NONFINITE_PREVIEW_LIMIT].tolist()
    suffix = "" if bad_indices.shape[0] <= NONFINITE_PREVIEW_LIMIT else f" ... total={bad_indices.shape[0]}"
    warnings.warn(
        f"[Vis] non-finite values in series '{name}': indices={preview_idx}, values={preview_values}{suffix}",
        stacklevel=2,
    )


def save_single_heatmap(
    matrix: np.ndarray,
    title: str,
    out_path: str,
    cmap: str,
    dpi: int,
    vmin: float,
    vmax: float,
    sub_id_sorted: Any,
    mark_subjects: bool,
    subject_bar_palette: str,
    subject_bar_thickness: float,
    subject_bar_pad: float,
    trial_uid_sorted: Any,
) -> None:
    expected_invalid_mask = _build_expected_nonfinite_mask(trial_uid_sorted)
    _warn_nonfinite_matrix(title, matrix, expected_invalid_mask=expected_invalid_mask)
    m = matrix.copy()
    m[~np.isfinite(m)] = np.nan
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(m, cmap=cmap, aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Euclidean distance")
    ax.set_title(title)
    ax.set_xlabel("Sample index (subset)")
    ax.set_ylabel("Sample index (subset)")
    fig.tight_layout()

    if mark_subjects:
        sub_id_np = sub_id_sorted.cpu().numpy() if isinstance(sub_id_sorted, torch.Tensor) else np.asarray(sub_id_sorted)
        unique_sub, encoded = np.unique(sub_id_np, return_inverse=True)
        n_sub = int(unique_sub.shape[0])
        if n_sub <= 1:
            bar_colors = np.array([[0.3, 0.3, 0.3, 1.0]], dtype=np.float32)
        else:
            bar_colors = plt.get_cmap(subject_bar_palette)(np.linspace(0.0, 1.0, n_sub))
        sub_cmap = ListedColormap(bar_colors)

        pos = ax.get_position()
        bar_left = pos.x0 - subject_bar_pad - subject_bar_thickness
        bar_ax = fig.add_axes((bar_left, pos.y0, subject_bar_thickness, pos.height))
        bar_ax.imshow(
            encoded.reshape(-1, 1),
            aspect="auto",
            interpolation="nearest",
            cmap=sub_cmap,
            vmin=0,
            vmax=max(n_sub - 1, 1),
        )
        bar_ax.set_xticks([])
        bar_ax.set_yticks([])
        bar_ax.set_title("Sub", fontsize=8, pad=2)
        for spine in bar_ax.spines.values():
            spine.set_visible(False)

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def build_heatmap_static_context(cfg: Dict, train_bank_loader: Any, val_loader: Any) -> HeatmapStaticContext:
    vis_cfg = get_vis_cfg(cfg)
    heat_cfg = cast(Dict[str, Any], vis_cfg["heatmap"])
    global_seed = int(cfg["split"]["seed"])

    y_train, sub_train, trial_train, local_train = collect_labels_from_loader(train_bank_loader)
    y_val, sub_val, trial_val, local_val = collect_labels_from_loader(val_loader)

    idx_train = subsample_indices_by_trial(trial_train, int(heat_cfg["max_samples"]), global_seed, str(heat_cfg["sampling"]))
    idx_val = subsample_indices_by_trial(trial_val, int(heat_cfg["max_samples"]), global_seed + 1, str(heat_cfg["sampling"]))

    train_order = build_sort_order(sub_train[idx_train], trial_train[idx_train], local_train[idx_train])
    val_order = build_sort_order(sub_val[idx_val], trial_val[idx_val], local_val[idx_val])

    train_y_sorted = y_train[idx_train][train_order]
    train_t_sorted = trial_train[idx_train][train_order]
    val_y_sorted = y_val[idx_val][val_order]
    val_t_sorted = trial_val[idx_val][val_order]
    train_sub_sorted = sub_train[idx_train][train_order]
    val_sub_sorted = sub_val[idx_val][val_order]

    train_label_dist = masked_pairwise_distance(train_y_sorted, train_t_sorted)
    val_label_dist = masked_pairwise_distance(val_y_sorted, val_t_sorted)

    return HeatmapStaticContext(
        train_bank_loader=train_bank_loader,
        val_loader=val_loader,
        train_order=train_order,
        val_order=val_order,
        train_idx=idx_train,
        val_idx=idx_val,
        train_t_sorted=train_t_sorted,
        val_t_sorted=val_t_sorted,
        train_sub_sorted=train_sub_sorted,
        val_sub_sorted=val_sub_sorted,
        train_label_dist=train_label_dist,
        val_label_dist=val_label_dist,
    )


def get_metric_cache_path(cfg: Dict) -> str:
    vis_cfg = get_vis_cfg(cfg)
    cache_dir = str(vis_cfg["cache_dir"])
    _ensure_dir(cache_dir)
    ckpt_tag = os.path.basename(os.path.normpath(cfg["train"]["ckpt_dir"]))
    return os.path.join(cache_dir, f"{ckpt_tag}_metric_history.json")


def _to_float_history_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_to_float_history_value(v) for v in value]
    if isinstance(value, str):
        return value
    if value is None:
        return None
    return float(value)


def save_metric_history(cache_path: str, history: Dict[str, Any]) -> None:
    payload: Dict[str, Any] = {}
    for k, v in history.items():
        payload[k] = _to_float_history_value(v)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_metric_history(cache_path: str) -> Dict[str, Any]:
    with open(cache_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return cast(Dict[str, Any], data)


def _padded_ylim_from_series(series: List[Tuple[str, np.ndarray]]) -> Optional[Tuple[float, float]]:
    finite_vals: List[np.ndarray] = []
    for _, values in series:
        valid = np.isfinite(values)
        if np.any(valid):
            finite_vals.append(values[valid])

    if not finite_vals:
        return None

    merged = np.concatenate(finite_vals)
    vmin = float(np.min(merged))
    vmax = float(np.max(merged))

    if vmin == vmax:
        base = abs(vmin) if vmin != 0.0 else 1.0
        pad = base * CURVE_Y_PAD_RATIO
        return vmin - pad, vmax + pad

    span = vmax - vmin
    pad = span * CURVE_Y_PAD_RATIO
    return vmin - pad, vmax + pad


def _plot_lines(ax: Any, epochs: np.ndarray, series: List[Tuple[str, np.ndarray]]) -> List[str]:
    plotted: List[str] = []
    for name, values in series:
        _warn_nonfinite_series(name, values)
        valid = np.isfinite(values)
        if np.any(valid):
            ax.plot(
                epochs[valid],
                values[valid],
                marker="o",
                markersize=CURVE_MARKER_SIZE,
                linewidth=CURVE_LINE_WIDTH,
                label=name,
            )
            plotted.append(name)
    if plotted:
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            borderaxespad=0.0,
            fontsize=CURVE_LEGEND_FONT_SIZE,
        )
    return plotted


def _build_curve_filename(ckpt_tag: str, n_epochs: int, suffix: str) -> str:
    return f"{ckpt_tag}_epochs_{n_epochs}_{suffix}.png"


def _as_2d_history(history: Dict[str, Any], key: str) -> np.ndarray:
    values = history.get(key, [])
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, len(EMOTION_DIM_NAMES)), dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape[0] == len(EMOTION_DIM_NAMES):
            return arr.reshape(1, -1)
        return np.empty((0, len(EMOTION_DIM_NAMES)), dtype=np.float32)
    return arr


def _style_curve_axes(axes: List[Any], title: str) -> None:
    for ax in axes:
        ax.tick_params(axis="both", labelsize=CURVE_TICK_LABEL_FONT_SIZE)
    axes[-1].set_xlabel("Epoch", fontsize=CURVE_AXIS_LABEL_FONT_SIZE)
    axes[0].figure.suptitle(title, fontsize=CURVE_TITLE_FONT_SIZE)
    axes[0].figure.tight_layout(rect=(0.0, 0.0, 0.8, 0.95))


def _plot_regression_avg_curves(
    out_dir: str,
    ckpt_tag: str,
    ckpt_name: str,
    epochs: np.ndarray,
    n_epochs: int,
    history: Dict[str, Any],
    dpi: int,
) -> Optional[str]:
    reg_panels: List[Tuple[str, List[Tuple[str, np.ndarray]]]] = [
        (
            "R2",
            [
                ("train_r2", np.asarray(history.get("train_r2", []), dtype=np.float32)),
                ("val_r2", np.asarray(history.get("val_r2", []), dtype=np.float32)),
            ],
        ),
        (
            "R",
            [
                ("train_r", np.asarray(history.get("train_r", []), dtype=np.float32)),
                ("val_r", np.asarray(history.get("val_r", []), dtype=np.float32)),
            ],
        ),
    ]

    reg_used: List[Tuple[str, List[Tuple[str, np.ndarray]]]] = []
    for title, series in reg_panels:
        if any(np.any(np.isfinite(vals)) for _, vals in series):
            reg_used.append((title, series))

    if not reg_used:
        return None

    fig, axes = plt.subplots(
        len(reg_used),
        1,
        figsize=(CURVE_FIG_WIDTH, CURVE_FIG_PANEL_HEIGHT * len(reg_used)),
        sharex=True,
    )
    if len(reg_used) == 1:
        axes = [axes]
    for ax, (panel_title, panel_series) in zip(axes, reg_used):
        _plot_lines(ax, epochs, panel_series)
        ax.set_ylabel(panel_title, fontsize=CURVE_AXIS_LABEL_FONT_SIZE)
        auto_ylim = _padded_ylim_from_series(panel_series)
        if auto_ylim is not None:
            ax.set_ylim(*auto_ylim)
        ax.grid(alpha=0.25)
    _style_curve_axes(cast(List[Any], axes), f"Regression Head Avg | ckpt={ckpt_name}")

    out_path = os.path.join(out_dir, _build_curve_filename(ckpt_tag, n_epochs, "avg_regression_curves"))
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_loss_curves(
    out_dir: str,
    ckpt_tag: str,
    ckpt_name: str,
    epochs: np.ndarray,
    n_epochs: int,
    history: Dict[str, Any],
    dpi: int,
) -> str:
    loss_panels: List[Tuple[str, List[Tuple[str, np.ndarray]]]] = [
        (
            "Train Loss",
            [
                ("train_total_loss", np.asarray(history["train_total_loss"], dtype=np.float32)),
                ("train_contrastive_loss", np.asarray(history["train_contrastive_loss"], dtype=np.float32)),
                ("train_reg_loss", np.asarray(history["train_reg_loss"], dtype=np.float32)),
            ],
        ),
        (
            "Accuracy",
            [
                ("top1", np.asarray(history.get("top1", []), dtype=np.float32)),
                ("top5", np.asarray(history.get("top5", []), dtype=np.float32)),
            ],
        ),
    ]

    fig, axes = plt.subplots(
        len(loss_panels),
        1,
        figsize=(CURVE_FIG_WIDTH, CURVE_FIG_PANEL_HEIGHT * len(loss_panels)),
        sharex=True,
    )
    if len(loss_panels) == 1:
        axes = [axes]
    for ax, (panel_title, panel_series) in zip(axes, loss_panels):
        _plot_lines(ax, epochs, panel_series)
        ax.set_ylabel(panel_title, fontsize=CURVE_AXIS_LABEL_FONT_SIZE)
        ax.grid(alpha=0.25)
        auto_ylim = _padded_ylim_from_series(panel_series)
        if auto_ylim is not None:
            ax.set_ylim(*auto_ylim)
    _style_curve_axes(cast(List[Any], axes), f"Distance Head | ckpt={ckpt_name}")

    out_path = os.path.join(out_dir, _build_curve_filename(ckpt_tag, n_epochs, "distance_curves"))
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_regression_per_dim_curves(
    out_dir: str,
    ckpt_tag: str,
    ckpt_name: str,
    epochs: np.ndarray,
    n_epochs: int,
    history: Dict[str, Any],
    dpi: int,
) -> Optional[str]:
    train_r2_per_dim = _as_2d_history(history, "train_r2_per_dim")
    val_r2_per_dim = _as_2d_history(history, "val_r2_per_dim")
    train_r_per_dim = _as_2d_history(history, "train_r_per_dim")
    val_r_per_dim = _as_2d_history(history, "val_r_per_dim")
    if (
        train_r2_per_dim.shape[0] == 0
        and val_r2_per_dim.shape[0] == 0
        and train_r_per_dim.shape[0] == 0
        and val_r_per_dim.shape[0] == 0
    ):
        return None

    color_map = plt.get_cmap("tab20")
    dim_colors = [color_map(idx / max(len(EMOTION_DIM_NAMES) - 1, 1)) for idx in range(len(EMOTION_DIM_NAMES))]
    fig, axes = plt.subplots(2, 1, figsize=(CURVE_FIG_WIDTH, CURVE_FIG_PANEL_HEIGHT * 2), sharex=True)

    panel_specs = [
        ("R2", train_r2_per_dim, val_r2_per_dim),
        ("R", train_r_per_dim, val_r_per_dim),
    ]
    for ax, (panel_title, train_arr, val_arr) in zip(axes, panel_specs):
        panel_series: List[Tuple[str, np.ndarray]] = []
        for dim_idx, dim_name in enumerate(EMOTION_DIM_NAMES):
            if train_arr.shape[0] == epochs.size:
                train_values = train_arr[:, dim_idx]
                _warn_nonfinite_series(f"train_{dim_name}", train_values)
                panel_series.append((f"train_{dim_name}", train_values))
                valid = np.isfinite(train_values)
                if np.any(valid):
                    ax.plot(
                        epochs[valid],
                        train_values[valid],
                        color=dim_colors[dim_idx],
                        linestyle="-",
                        marker="o",
                        markersize=CURVE_MARKER_SIZE,
                        linewidth=CURVE_LINE_WIDTH,
                        label=f"train_{dim_name}",
                    )
            if val_arr.shape[0] == epochs.size:
                val_values = val_arr[:, dim_idx]
                _warn_nonfinite_series(f"val_{dim_name}", val_values)
                panel_series.append((f"val_{dim_name}", val_values))
                valid = np.isfinite(val_values)
                if np.any(valid):
                    ax.plot(
                        epochs[valid],
                        val_values[valid],
                        color=dim_colors[dim_idx],
                        linestyle="--",
                        marker="o",
                        markersize=CURVE_MARKER_SIZE,
                        linewidth=CURVE_LINE_WIDTH,
                        label=f"val_{dim_name}",
                    )
        auto_ylim = _padded_ylim_from_series(panel_series)
        if auto_ylim is not None:
            ax.set_ylim(*auto_ylim)
        ax.set_ylabel(panel_title, fontsize=CURVE_AXIS_LABEL_FONT_SIZE)
        ax.grid(alpha=0.25)
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            borderaxespad=0.0,
            fontsize=CURVE_LEGEND_FONT_SIZE,
            ncol=2,
        )

    _style_curve_axes(cast(List[Any], list(axes)), f"Regression Head Per-Dim | ckpt={ckpt_name}")
    out_path = os.path.join(out_dir, _build_curve_filename(ckpt_tag, n_epochs, "per_dim_regression_curves"))
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_metric_curves(
    cfg: Dict,
    history: Dict[str, Any],
    mode: str,
    ckpt_name: str,
) -> List[str]:
    vis_cfg = get_vis_cfg(cfg)
    curve_cfg = cast(Dict[str, Any], vis_cfg["metric_curve"])
    out_dir = str(curve_cfg["output_dir"])
    _ensure_dir(out_dir)

    epochs = np.asarray(history.get("epochs", []), dtype=np.float32)
    if epochs.size == 0:
        return []

    n_epochs = int(epochs.size)
    ckpt_tag = os.path.basename(os.path.normpath(cfg["train"]["ckpt_dir"]))
    saved_paths: List[str] = []
    dist_path = _plot_loss_curves(
        out_dir=out_dir,
        ckpt_tag=ckpt_tag,
        ckpt_name=ckpt_name,
        epochs=epochs,
        n_epochs=n_epochs,
        history=history,
        dpi=int(curve_cfg["dpi"]),
    )
    saved_paths.append(dist_path)

    if bool(curve_cfg["plot_avg_regression_curve"]):
        avg_reg_path = _plot_regression_avg_curves(
            out_dir=out_dir,
            ckpt_tag=ckpt_tag,
            ckpt_name=ckpt_name,
            epochs=epochs,
            n_epochs=n_epochs,
            history=history,
            dpi=int(curve_cfg["dpi"]),
        )
        if avg_reg_path is not None:
            saved_paths.append(avg_reg_path)

    if bool(curve_cfg["plot_per_dim_regression_curve"]):
        per_dim_reg_path = _plot_regression_per_dim_curves(
            out_dir=out_dir,
            ckpt_tag=ckpt_tag,
            ckpt_name=ckpt_name,
            epochs=epochs,
            n_epochs=n_epochs,
            history=history,
            dpi=int(curve_cfg["dpi"]),
        )
        if per_dim_reg_path is not None:
            saved_paths.append(per_dim_reg_path)

    return saved_paths


def run_heatmap_visualization(
    cfg: Dict,
    epoch: int,
    context: Optional[HeatmapStaticContext] = None,
    model: Optional[torch.nn.Module] = None,
) -> List[str]:
    vis_cfg = get_vis_cfg(cfg)
    heat_cfg = cast(Dict[str, Any], vis_cfg["heatmap"])
    out_dir = str(heat_cfg["output_dir"])
    os.makedirs(out_dir, exist_ok=True)
    ckpt_dir = str(cfg["train"]["ckpt_dir"])
    ckpt_tag = os.path.basename(os.path.normpath(ckpt_dir))

    cache_path = str(heat_cfg["cache_file"])
    if cache_path == "":
        cache_path = os.path.join(str(vis_cfg["cache_dir"]), f"{ckpt_tag}_epoch_{epoch}_dist_cache.npz")
    _ensure_dir(os.path.dirname(cache_path))

    p1 = os.path.join(out_dir, f"{ckpt_tag}_epoch_{epoch}_train_label_dist.png")
    p2 = os.path.join(out_dir, f"{ckpt_tag}_epoch_{epoch}_val_label_dist.png")
    p3 = os.path.join(out_dir, f"{ckpt_tag}_epoch_{epoch}_train_embedding_dist.png")
    p4 = os.path.join(out_dir, f"{ckpt_tag}_epoch_{epoch}_val_embedding_dist.png")

    cache_hit = bool(heat_cfg["use_cache"]) and os.path.exists(cache_path)

    if context is None:
        _, train_bank_loader, val_loader, _, _, _, _, _ = build_dataloaders_and_pairs(cfg, build_pairs=False)
        context = build_heatmap_static_context(cfg, train_bank_loader, val_loader)

    if bool(heat_cfg["mark_subjects"]):
        train_sub_s: Any = context.train_sub_sorted
        val_sub_s: Any = context.val_sub_sorted
    else:
        train_sub_s = None
        val_sub_s = None

    train_label_dist = context.train_label_dist
    val_label_dist = context.val_label_dist

    if cache_hit: # 加载缓存的距离矩阵
        cached = np.load(cache_path)
        train_emb_dist = cached["train_emb_dist"]
        val_emb_dist = cached["val_emb_dist"]
        
    else: # 直接计算
        device = torch.device(cfg["train"]["device"])

        model_for_vis = model if model is not None else SubjectDayConditionedContrastiveModel(cfg).to(device)
        if model is None:
            ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch}.pt")
            ckpt = torch.load(ckpt_path, map_location=device)
            model_for_vis.load_state_dict(ckpt["model_state"], strict=False)

        z_train, _, _, _, _ = collect_embeddings_labels_trial(model_for_vis, context.train_bank_loader, device)
        z_val, _, _, _, _ = collect_embeddings_labels_trial(model_for_vis, context.val_loader, device)
        train_z_s = z_train[context.train_idx][context.train_order]
        val_z_s = z_val[context.val_idx][context.val_order]

        # 计算成对欧氏距离（并用 trial mask 屏蔽无效对）
        train_emb_dist = masked_pairwise_distance(train_z_s, context.train_t_sorted)
        val_emb_dist = masked_pairwise_distance(val_z_s, context.val_t_sorted)

        np.savez_compressed(
            cache_path,
            train_label_dist=train_label_dist,
            val_label_dist=val_label_dist,
            train_emb_dist=train_emb_dist,
            val_emb_dist=val_emb_dist,
        )

    label_vmin, label_vmax = finite_range([train_label_dist, val_label_dist])
    emb_vmin, emb_vmax = finite_range([train_emb_dist, val_emb_dist])

    save_single_heatmap(
        train_label_dist,
        "Train Label Distance",
        p1,
        str(heat_cfg["cmap"]),
        int(heat_cfg["dpi"]),
        label_vmin,
        label_vmax,
        train_sub_s,
        bool(heat_cfg["mark_subjects"]),
        str(heat_cfg["subject_bar_palette"]),
        float(heat_cfg["subject_bar_thickness"]),
        float(heat_cfg["subject_bar_pad"]),
        context.train_t_sorted,
    )
    save_single_heatmap(
        val_label_dist,
        "Val Label Distance",
        p2,
        str(heat_cfg["cmap"]),
        int(heat_cfg["dpi"]),
        label_vmin,
        label_vmax,
        val_sub_s,
        bool(heat_cfg["mark_subjects"]),
        str(heat_cfg["subject_bar_palette"]),
        float(heat_cfg["subject_bar_thickness"]),
        float(heat_cfg["subject_bar_pad"]),
        context.val_t_sorted,
    )
    save_single_heatmap(
        train_emb_dist,
        "Train Embedding Distance",
        p3,
        str(heat_cfg["cmap"]),
        int(heat_cfg["dpi"]),
        emb_vmin,
        emb_vmax,
        train_sub_s,
        bool(heat_cfg["mark_subjects"]),
        str(heat_cfg["subject_bar_palette"]),
        float(heat_cfg["subject_bar_thickness"]),
        float(heat_cfg["subject_bar_pad"]),
        context.train_t_sorted,
    )
    save_single_heatmap(
        val_emb_dist,
        "Val Embedding Distance",
        p4,
        str(heat_cfg["cmap"]),
        int(heat_cfg["dpi"]),
        emb_vmin,
        emb_vmax,
        val_sub_s,
        bool(heat_cfg["mark_subjects"]),
        str(heat_cfg["subject_bar_palette"]),
        float(heat_cfg["subject_bar_thickness"]),
        float(heat_cfg["subject_bar_pad"]),
        context.val_t_sorted,
    )

    print(f"[Vis] cache: {cache_path}")
    print(f"[Vis] saved: {p1}")
    print(f"[Vis] saved: {p2}")
    print(f"[Vis] saved: {p3}")
    print(f"[Vis] saved: {p4}")
    return [p1, p2, p3, p4]
