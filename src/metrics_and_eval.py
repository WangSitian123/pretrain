from typing import Any, Dict, List, Literal, Tuple, cast

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data_pipeline import build_valid_mask_from_trial_uid


EMOTION_DIM_NAMES: List[str] = [
    "Inspired",
    "Determined",
    "Attentive",
    "Active",
    "Upset",
    "Hostile",
    "Ashamed",
    "Nervous",
    "Afraid",
    "Alert",
    "Fatigue",
]


@torch.no_grad()
def collect_regression_outputs(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()

    y_all: List[torch.Tensor] = []
    y_hat_all: List[torch.Tensor] = []
    sub_id_all: List[torch.Tensor] = []

    for batch in data_loader:
        x = batch["x"].to(device)
        sub_id = batch["sub_id"].to(device)
        day_id = batch["day_id"].to(device)
        y = batch["y"].to(device)

        out = model(x=x, sub_id=sub_id, day_id=day_id)
        y_hat = out["y_hat"]

        y_all.append(y)
        y_hat_all.append(y_hat)
        sub_id_all.append(sub_id)

    return torch.cat(y_all, dim=0), torch.cat(y_hat_all, dim=0), torch.cat(sub_id_all, dim=0)


def _compute_pearson_r_per_dim(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
) -> torch.Tensor:
    y_true_centered = y_true - torch.mean(y_true, dim=0, keepdim=True)
    y_pred_centered = y_pred - torch.mean(y_pred, dim=0, keepdim=True)
    cov = torch.sum(y_true_centered * y_pred_centered, dim=0)
    std_prod = torch.sqrt(
        torch.sum(y_true_centered ** 2, dim=0) * torch.sum(y_pred_centered ** 2, dim=0)
    )
    return cov / std_prod


def _find_subjects_with_invalid_y_true(
    y_true: torch.Tensor,
    invalid_mask: torch.Tensor,
    sub_id: torch.Tensor,
) -> Dict[int, List[str]]:
    subject_map: Dict[int, List[str]] = {}
    invalid_indices = torch.nonzero(invalid_mask, as_tuple=False).flatten().tolist()
    for idx in invalid_indices:
        culprit_subjects: List[str] = []
        for one_subject_id in torch.unique(sub_id, sorted=True):
            subject_mask = sub_id == one_subject_id
            y_true_sub = y_true[subject_mask, idx]
            y_true_sub_centered = y_true_sub - torch.mean(y_true_sub)
            y_true_energy = torch.sum(y_true_sub_centered ** 2)
            if (not torch.isfinite(y_true_energy)) or bool((y_true_energy <= 0).item()):
                culprit_subjects.append(f"sub{int(one_subject_id.item())}")
        subject_map[idx] = culprit_subjects
    return subject_map


def _print_grouped_eval_message(
    title: str,
    dim_to_subjects: Dict[int, List[str]],
) -> None:
    if not dim_to_subjects:
        return
    emotion_label = "情绪类别"
    subject_label = "被试编号"
    lines: List[str] = [title]
    for dim_idx in sorted(dim_to_subjects):
        lines.append(f"{emotion_label}: {EMOTION_DIM_NAMES[dim_idx]}")
        subjects = dim_to_subjects[dim_idx]
        if subjects:
            lines.append(f"{subject_label}:")
            for subject_name in subjects:
                lines.append(f"  {subject_name}")
    print("\n".join(lines))


def _warn_invalid_dims(
    metric_name: str,
    invalid_mask: torch.Tensor,
    y_true: torch.Tensor,
    sub_id: torch.Tensor,
) -> None:
    invalid_indices = torch.nonzero(invalid_mask, as_tuple=False).flatten().tolist()
    if not invalid_indices:
        return
    dim_to_subjects = _find_subjects_with_invalid_y_true(y_true, invalid_mask, sub_id)
    _print_grouped_eval_message(
        f"[Eval] invalid y_true dimensions for {metric_name}",
        dim_to_subjects,
    )


def _warn_nonfinite_metric_dims(
    metric_name: str,
    nonfinite_mask: torch.Tensor,
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    sub_id: torch.Tensor,
    r_aggregation: str,
) -> None:
    nonfinite_indices = torch.nonzero(nonfinite_mask, as_tuple=False).flatten().tolist()
    if not nonfinite_indices:
        return
    dim_to_subjects: Dict[int, List[str]] = {}
    for idx in nonfinite_indices:
        culprit_subjects: List[str] = []
        if r_aggregation == "per_subject_mean":
            for one_subject_id in torch.unique(sub_id, sorted=True):
                subject_mask = sub_id == one_subject_id
                y_true_sub = y_true[subject_mask, idx]
                y_pred_sub = y_pred[subject_mask, idx]
                y_true_sub_centered = y_true_sub - torch.mean(y_true_sub)
                y_pred_sub_centered = y_pred_sub - torch.mean(y_pred_sub)
                cov_sub = torch.sum(y_true_sub_centered * y_pred_sub_centered)
                std_prod_sub = torch.sqrt(
                    torch.sum(y_true_sub_centered ** 2) * torch.sum(y_pred_sub_centered ** 2)
                )
                if torch.isfinite(std_prod_sub) and bool((std_prod_sub > 0).item()):
                    r_sub = cov_sub / std_prod_sub
                else:
                    r_sub = cov_sub.new_tensor(float("nan"))
                if not torch.isfinite(r_sub):
                    culprit_subjects.append(f"sub{int(one_subject_id.item())}")
        dim_to_subjects[idx] = culprit_subjects
    _print_grouped_eval_message(
        f"[Eval] non-finite {metric_name} dimensions",
        dim_to_subjects,
    )


def _warn_undefined_aggregate(metric_name: str) -> None:
    print(f"[Eval] aggregate {metric_name} is undefined because there are no valid dimensions.")


def _masked_mean(values: torch.Tensor, valid_mask: torch.Tensor, metric_name: str) -> torch.Tensor:
    if torch.any(valid_mask):
        return values[valid_mask].mean()
    _warn_undefined_aggregate(metric_name)
    return values.new_tensor(float("nan"))


def _masked_max(values: torch.Tensor, valid_mask: torch.Tensor, metric_name: str) -> Tuple[torch.Tensor, int]:
    if torch.any(valid_mask):
        valid_indices = torch.nonzero(valid_mask, as_tuple=False).flatten()
        valid_values = values[valid_mask]
        local_max_idx = int(torch.argmax(valid_values).item())
        global_max_idx = int(valid_indices[local_max_idx].item())
        return valid_values[local_max_idx], global_max_idx
    _warn_undefined_aggregate(metric_name)
    return values.new_tensor(float("nan")), -1


def _compute_subject_mean_pearson_r_per_dim(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    sub_id: torch.Tensor,
) -> torch.Tensor:
    subject_r_per_dim: List[torch.Tensor] = []
    for subject_id in torch.unique(sub_id, sorted=True):
        subject_mask = sub_id == subject_id
        subject_r_per_dim.append(
            _compute_pearson_r_per_dim(
                y_true=y_true[subject_mask],
                y_pred=y_pred[subject_mask],
            )
        )
    return torch.stack(subject_r_per_dim, dim=0).mean(dim=0)


def _compute_constant_dim_mask(values: torch.Tensor) -> torch.Tensor:
    finite_dim_mask = torch.all(torch.isfinite(values), dim=0)
    dim_min = torch.min(values, dim=0).values
    dim_max = torch.max(values, dim=0).values
    return finite_dim_mask & (dim_min == dim_max)


def compute_regression_metrics_from_outputs(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    sub_id: torch.Tensor,
    r_aggregation: str = "pooled",
) -> Dict[str, Any]:
    diff = y_pred - y_true
    mse = torch.mean(diff ** 2)
    mae = torch.mean(torch.abs(diff))

    ss_res_total = torch.sum((y_true - y_pred) ** 2)
    y_mean = torch.mean(y_true, dim=0, keepdim=True)
    ss_tot_total = torch.sum((y_true - y_mean) ** 2)
    if torch.isfinite(ss_tot_total) and ss_tot_total > 0:
        r2 = 1.0 - (ss_res_total / ss_tot_total)
    else:
        _warn_undefined_aggregate("r2")
        r2 = ss_res_total.new_tensor(float("nan"))

    ss_res_per_dim = torch.sum((y_true - y_pred) ** 2, dim=0)
    ss_tot_per_dim = torch.sum((y_true - y_mean) ** 2, dim=0)
    constant_y_true_mask = _compute_constant_dim_mask(y_true)
    constant_y_pred_mask = _compute_constant_dim_mask(y_pred)
    constant_dim_mask = constant_y_true_mask | constant_y_pred_mask

    r2_denominator_invalid_mask = (~constant_dim_mask) & (
        (~torch.isfinite(ss_tot_per_dim)) | (ss_tot_per_dim <= 0)
    )
    valid_r2_mask = (~constant_dim_mask) & torch.isfinite(ss_tot_per_dim) & (ss_tot_per_dim > 0)
    invalid_r2_mask = constant_dim_mask | r2_denominator_invalid_mask
    _warn_invalid_dims("r2", r2_denominator_invalid_mask | constant_y_true_mask, y_true, sub_id)
    r2_per_dim = torch.full_like(ss_res_per_dim, float("nan"))
    r2_per_dim[valid_r2_mask] = 1.0 - (ss_res_per_dim[valid_r2_mask] / ss_tot_per_dim[valid_r2_mask])

    if r_aggregation == "pooled":
        r_per_dim = _compute_pearson_r_per_dim(y_true=y_true, y_pred=y_pred)
    elif r_aggregation == "per_subject_mean":
        r_per_dim = _compute_subject_mean_pearson_r_per_dim(
            y_true=y_true,
            y_pred=y_pred,
            sub_id=sub_id,
        )
    else:
        raise ValueError(f"Unsupported val.r_aggregation: {r_aggregation}")

    y_true_centered = y_true - y_mean
    y_true_energy = torch.sum(y_true_centered ** 2, dim=0)
    y_true_r_invalid_mask = (~constant_dim_mask) & (
        (~torch.isfinite(y_true_energy)) | (y_true_energy <= 0)
    )
    valid_y_true_r_mask = (~constant_dim_mask) & torch.isfinite(y_true_energy) & (y_true_energy > 0)
    invalid_r_mask = constant_dim_mask | y_true_r_invalid_mask
    _warn_invalid_dims("pearson_r", y_true_r_invalid_mask | constant_y_true_mask, y_true, sub_id)
    nonfinite_r_mask = valid_y_true_r_mask & (~torch.isfinite(r_per_dim))
    _warn_nonfinite_metric_dims("pearson_r", nonfinite_r_mask, y_true, y_pred, sub_id, r_aggregation)
    valid_r_mask = valid_y_true_r_mask & torch.isfinite(r_per_dim)
    r_per_dim = r_per_dim.clone()
    r_per_dim[~valid_r_mask] = float("nan")

    avg_r = _masked_mean(r_per_dim, valid_r_mask, "avg_r")
    avg_r2 = _masked_mean(r2_per_dim, valid_r2_mask, "avg_r2")
    max_r, max_dim_idx = _masked_max(r_per_dim, valid_r_mask, "max_r")

    invalid_r_dim_indices = torch.nonzero(invalid_r_mask, as_tuple=False).flatten().tolist()
    invalid_r2_dim_indices = torch.nonzero(invalid_r2_mask, as_tuple=False).flatten().tolist()
    invalid_pearson_dim_indices = torch.nonzero(nonfinite_r_mask, as_tuple=False).flatten().tolist()
    invalid_r_dim_names = [EMOTION_DIM_NAMES[idx] for idx in invalid_r_dim_indices]
    invalid_r2_dim_names = [EMOTION_DIM_NAMES[idx] for idx in invalid_r2_dim_indices]
    invalid_pearson_dim_names = [EMOTION_DIM_NAMES[idx] for idx in invalid_pearson_dim_indices]

    return {
        "mse": float(mse.item()),
        "mae": float(mae.item()),
        "r2": float(r2.item()),
        "avg_r": float(avg_r.item()),
        "avg_r2": float(avg_r2.item()),
        "max_r": float(max_r.item()),
        "max_dim_idx": max_dim_idx,
        "r_per_dim": r_per_dim.detach().to(torch.float32).cpu(),
        "r2_per_dim": r2_per_dim.detach().to(torch.float32).cpu(),
        "valid_r_mask": valid_r_mask.detach().to(torch.bool).cpu(),
        "valid_r2_mask": valid_r2_mask.detach().to(torch.bool).cpu(),
        "invalid_r_dim_indices": invalid_r_dim_indices,
        "invalid_r2_dim_indices": invalid_r2_dim_indices,
        "invalid_pearson_dim_indices": invalid_pearson_dim_indices,
        "invalid_r_dim_names": invalid_r_dim_names,
        "invalid_r2_dim_names": invalid_r2_dim_names,
        "invalid_pearson_dim_names": invalid_pearson_dim_names,
        "num_valid_r_dims": int(valid_r_mask.sum().item()),
        "num_valid_r2_dims": int(valid_r2_mask.sum().item()),
        "num_finite_r_dims": int(valid_r_mask.sum().item()),
    }


@torch.no_grad()
def validate_nn_consistency(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, int, int, int]:
    model.eval()

    z_all: List[torch.Tensor] = []
    y_all: List[torch.Tensor] = []
    trial_uid_all: List[torch.Tensor] = []

    for batch in val_loader:
        x = batch["x"].to(device)
        sub_id = batch["sub_id"].to(device)
        day_id = batch["day_id"].to(device)
        y = batch["y"].to(device)
        trial_uid = batch["trial_uid"].to(device)

        out = model(x=x, sub_id=sub_id, day_id=day_id)
        z_all.append(out["z"])
        y_all.append(y)
        trial_uid_all.append(trial_uid)

    z_val = torch.cat(z_all, dim=0)
    y_val = torch.cat(y_all, dim=0)
    trial_uid_val = torch.cat(trial_uid_all, dim=0)
    valid_mask = build_valid_mask_from_trial_uid(trial_uid_val)

    emb_dist = torch.cdist(z_val, z_val, p=2)
    emb_dist[~valid_mask] = float("inf")
    emb_dist[torch.arange(emb_dist.shape[0]), torch.arange(emb_dist.shape[0])] = float("inf")
    min_emb = emb_dist.min(dim=1, keepdim=True).values
    nn_emb_mask = torch.isclose(emb_dist, min_emb, rtol=0.0, atol=1e-8)

    lab_dist = torch.cdist(y_val, y_val, p=2)
    lab_dist[~valid_mask] = float("inf")
    lab_dist[torch.arange(lab_dist.shape[0]), torch.arange(lab_dist.shape[0])] = float("inf")
    min_lab = lab_dist.min(dim=1, keepdim=True).values
    nn_lab_mask = torch.isclose(lab_dist, min_lab, rtol=0.0, atol=1e-6)

    hit = (nn_emb_mask & nn_lab_mask).any(dim=1)
    acc_top1 = hit.float().mean().item()
    top1_count = int(hit.sum().item())

    k = min(5, emb_dist.shape[1])
    topk_vals = torch.topk(emb_dist, k=k, largest=False, dim=1).values
    kth_val = topk_vals[:, -1:].clone()
    top5_emb_mask = (emb_dist <= (kth_val + 1e-6)) & torch.isfinite(emb_dist)

    hit_top5 = (top5_emb_mask & nn_lab_mask).any(dim=1)
    acc_top5 = hit_top5.float().mean().item()

    top5_count = int(hit_top5.sum().item())

    return (
        float(acc_top1),
        float(acc_top5),
        top1_count,
        top5_count,
        int(hit.numel()),
    )


@torch.no_grad()
def evaluate_regression_metrics(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    r_aggregation: str = "pooled",
) -> Tuple[float, float, float, float, float, int]:
    y_true, y_pred, sub_id = collect_regression_outputs(model=model, data_loader=data_loader, device=device)
    metrics = compute_regression_metrics_from_outputs(
        y_true=y_true,
        y_pred=y_pred,
        sub_id=sub_id,
        r_aggregation=r_aggregation,
    )

    return (
        float(cast(float, metrics["mse"])),
        float(cast(float, metrics["mae"])),
        float(cast(float, metrics["r2"])),
        float(cast(float, metrics["avg_r"])),
        float(cast(float, metrics["max_r"])),
        int(cast(int, metrics["max_dim_idx"])),
    )


@torch.no_grad()
def evaluate_regression_metrics_with_per_dim(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    r_aggregation: str = "pooled",
) -> Dict[str, Any]:
    y_true, y_pred, sub_id = collect_regression_outputs(model=model, data_loader=data_loader, device=device)
    return compute_regression_metrics_from_outputs(
        y_true=y_true,
        y_pred=y_pred,
        sub_id=sub_id,
        r_aggregation=r_aggregation,
    )


def get_val_heads(cfg: Dict) -> List[Literal["distance", "regression"]]:
    val_head = str(cfg.get("val", {}).get("head", "distance")).lower()
    if val_head == "both":
        return ["distance", "regression"]
    if val_head == "regression":
        return ["regression"]
    return ["distance"]


def get_val_head(cfg: Dict) -> Literal["distance", "regression"]:
    return cast(Literal["distance", "regression"], get_val_heads(cfg)[0])


@torch.no_grad()
def collect_labels_from_loader(val_loader: DataLoader) -> Tuple[torch.Tensor, torch.Tensor]:
    y_all: List[torch.Tensor] = []
    trial_uid_all: List[torch.Tensor] = []
    for batch in val_loader:
        y_all.append(batch["y"].to(torch.float32))
        trial_uid_all.append(batch["trial_uid"].to(torch.long))
    return torch.cat(y_all, dim=0), torch.cat(trial_uid_all, dim=0)


def compute_random_nn_baseline(y_val: torch.Tensor, trial_uid_val: torch.Tensor) -> float:
    n_val = int(y_val.shape[0])
    valid_mask = build_valid_mask_from_trial_uid(trial_uid_val)

    lab_dist = torch.cdist(y_val, y_val, p=2)
    lab_dist[~valid_mask] = float("inf")
    lab_dist[torch.arange(n_val), torch.arange(n_val)] = float("inf")

    min_lab = lab_dist.min(dim=1, keepdim=True).values
    nn_lab_mask = torch.isclose(lab_dist, min_lab, rtol=0.0, atol=1e-6)
    k = nn_lab_mask.sum(dim=1).to(torch.float32)

    valid_count = valid_mask.sum(dim=1).to(torch.float32)
    return float((k / valid_count).mean().item())
