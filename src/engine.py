import os
import random
import time
from dataclasses import dataclass
from glob import glob
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar, cast

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from .data_pipeline import PairSets, PreparedData, build_dataloaders_and_pairs
from .metrics_and_eval import (
    EMOTION_DIM_NAMES,
    collect_labels_from_loader,
    compute_random_nn_baseline,
    evaluate_regression_metrics,
    evaluate_regression_metrics_with_per_dim,
    get_val_heads,
    validate_nn_consistency,
)
from .modeling import SubjectDayConditionedContrastiveModel, SupervisedContrastiveEuclideanLoss
from .vis import (
    build_heatmap_static_context,
    get_metric_cache_path,
    load_metric_history,
    plot_metric_curves,
    run_heatmap_visualization,
    save_metric_history,
)

RESULT_CONFIG_COLUMN = 16
RESULT_RETRY_TIMEOUT_SECONDS = 1800.0
RESULT_RETRY_INTERVAL_SECONDS = 5.0
RESULT_METRIC_COLUMNS: Dict[str, int] = {
    "test_avg_r": 7,
    "test_r2": 8,
    "test_max_r": 9,
    "test_mse": 10,
    "test_rmse": 11,
    "test_mae": 12,
    "best_epoch": 13,
    "test_top1": 14,
    "test_top5": 15,
}
RESULT_REQUIRED_METRICS = tuple(RESULT_METRIC_COLUMNS.keys()) + ("test_max_dim_idx",)
T = TypeVar("T")


@dataclass
class TrainObjects:
    model: nn.Module
    optimizer: torch.optim.Optimizer
    contrastive_loss_fn: nn.Module
    regression_loss_fn: nn.Module
    reg_weight: float
    use_contrastive: bool
    train_loader: DataLoader
    train_bank_loader: DataLoader
    val_loader: DataLoader
    loso_support_loader: Optional[DataLoader]
    test_loader: Optional[DataLoader]
    pair_sets: Optional[PairSets]


@dataclass
class EpochLosses:
    total: float
    contrastive: float
    regression: float


def load_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_result_xlsx_path() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "result.xlsx")


def get_result_config_name(cfg: Dict) -> str:
    return os.path.basename(os.path.normpath(str(cfg["train"]["ckpt_dir"])))


def _is_result_workbook_busy_error(exc: OSError) -> bool:
    winerror = getattr(exc, "winerror", None)
    if winerror in {5, 32, 33}:
        return True
    errno_value = getattr(exc, "errno", None)
    return errno_value in {13, 16}


def _run_result_workbook_with_retry(
    action_name: str,
    fn: Callable[[], T],
    timeout_seconds: float = RESULT_RETRY_TIMEOUT_SECONDS,
    retry_interval_seconds: float = RESULT_RETRY_INTERVAL_SECONDS,
) -> T:
    start_time = time.monotonic()
    while True:
        try:
            return fn()
        except PermissionError as exc:
            busy_error = True
            last_error = exc
        except OSError as exc:
            busy_error = _is_result_workbook_busy_error(exc)
            last_error = exc

        if not busy_error:
            raise last_error

        elapsed = time.monotonic() - start_time
        if elapsed >= timeout_seconds:
            raise TimeoutError(
                f"Timed out after {timeout_seconds:.0f}s while waiting to {action_name}. "
                "Close result.xlsx in Excel or wait for other training processes to finish."
            ) from last_error
        time.sleep(retry_interval_seconds)


def _find_result_row(ws: Any, config_name: str) -> int:
    matched_rows: List[int] = []
    for row_idx in range(1, ws.max_row + 1):
        cell_value = ws.cell(row_idx, RESULT_CONFIG_COLUMN).value
        if cell_value == config_name:
            matched_rows.append(row_idx)
    if not matched_rows:
        raise ValueError(f"result.xlsx column P has no row for config name: {config_name}")
    if len(matched_rows) > 1:
        raise ValueError(f"result.xlsx column P has duplicate rows for config name: {config_name}")
    return matched_rows[0]


def validate_result_workbook(cfg: Dict, result_path: Optional[str] = None) -> int:
    from openpyxl import load_workbook

    xlsx_path = result_path if result_path is not None else get_result_xlsx_path()
    if not os.path.exists(xlsx_path):
        raise FileNotFoundError(f"result.xlsx not found: {xlsx_path}")

    config_name = get_result_config_name(cfg)

    def validate_once() -> int:
        wb = load_workbook(xlsx_path)
        try:
            ws = wb.active
            row_idx = _find_result_row(ws, config_name)
            wb.save(xlsx_path)
            return row_idx
        finally:
            wb.close()

    return _run_result_workbook_with_retry(f"validate result.xlsx at {xlsx_path}", validate_once)


def write_result_workbook(
    cfg: Dict,
    summary_metrics: Dict[str, float],
    result_path: Optional[str] = None,
) -> None:
    from openpyxl import load_workbook

    missing_metrics = [name for name in RESULT_REQUIRED_METRICS if name not in summary_metrics]
    if missing_metrics:
        raise KeyError(f"Missing summary metrics for result.xlsx: {missing_metrics}")

    xlsx_path = result_path if result_path is not None else get_result_xlsx_path()
    config_name = get_result_config_name(cfg)

    def write_once() -> int:
        wb = load_workbook(xlsx_path)
        try:
            ws = wb.active
            row_idx = _find_result_row(ws, config_name)
            for metric_name, column_idx in RESULT_METRIC_COLUMNS.items():
                if metric_name == "test_max_r":
                    test_max_r_value = float(summary_metrics["test_max_r"])
                    test_max_dim_idx = int(float(summary_metrics["test_max_dim_idx"]))
                    test_max_dim_name = _resolve_dim_name(test_max_dim_idx)
                    ws.cell(row_idx, column_idx).value = f"{test_max_r_value:.6f}({test_max_dim_name})"
                else:
                    ws.cell(row_idx, column_idx).value = float(summary_metrics[metric_name])
            wb.save(xlsx_path)
            return row_idx
        finally:
            wb.close()

    row_idx = _run_result_workbook_with_retry(f"write result.xlsx at {xlsx_path}", write_once)
    print(f"[Result] saved result.xlsx row {row_idx} for config {config_name}: {xlsx_path}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_train_device(cfg: Dict) -> torch.device:
    train_cfg = cast(Dict[str, Any], cfg["train"])
    raw_device = str(train_cfg.get("device", "cuda")).strip().lower()
    normalized_device = raw_device.replace(" ", "")
    if normalized_device.startswith("cuda:"):
        cuda_suffix = normalized_device.split(":", 1)[1]
        if cuda_suffix.isdigit():
            normalized_device = f"cuda:{int(cuda_suffix)}"

    train_cfg["device"] = normalized_device
    return torch.device(normalized_device)


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    contrastive_loss_fn: nn.Module,
    regression_loss_fn: nn.Module,
    reg_weight: float,
    use_contrastive: bool,
    memory_bank: Optional[torch.Tensor],
    pair_sets: Optional[PairSets],
    device: torch.device,
) -> EpochLosses:
    model.train()
    total_loss_sum = 0.0
    contrastive_loss_sum = 0.0
    regression_loss_sum = 0.0

    for batch in train_loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        sub_id = batch["sub_id"].to(device)
        day_id = batch["day_id"].to(device)

        out = model(
            x=x,
            sub_id=sub_id,
            day_id=day_id,
            compute_contrastive=use_contrastive,
        )
        y_hat = out["y_hat"]

        regression_loss = regression_loss_fn(y_hat, y)
        if use_contrastive:
            local_idx = batch["local_index"].to(device)
            z = out["z"]
            contrastive_loss = contrastive_loss_fn(
                z=z,
                batch_local_idx=local_idx,
                memory_bank=cast(torch.Tensor, memory_bank),
                pair_sets=cast(PairSets, pair_sets),
            )
            loss = contrastive_loss + reg_weight * regression_loss
        else:
            contrastive_loss = regression_loss.new_tensor(0.0)
            loss = regression_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss_sum += float(loss.item())
        contrastive_loss_sum += float(contrastive_loss.item())
        regression_loss_sum += float(regression_loss.item())

    num_batches = len(train_loader)
    return EpochLosses(
        total=total_loss_sum / num_batches,
        contrastive=contrastive_loss_sum / num_batches,
        regression=regression_loss_sum / num_batches,
    )


@torch.no_grad()
def refresh_memory_bank(
    model: nn.Module,
    train_bank_loader: DataLoader,
    device: torch.device,
    n_train: int,
    d_z: int,
) -> torch.Tensor:
    model.eval()
    memory_bank = torch.empty((n_train, d_z), dtype=torch.float32, device=device)

    for batch in train_bank_loader:
        x = batch["x"].to(device)
        sub_id = batch["sub_id"].to(device)
        day_id = batch["day_id"].to(device)
        local_idx = batch["local_index"].to(device)

        out = model(x=x, sub_id=sub_id, day_id=day_id)
        z = out["z"].detach()
        memory_bank[local_idx] = z

    return memory_bank


def build_regression_loss_fn(cfg: Dict) -> nn.Module:
    reg_type = str(cfg["loss"].get("reg_type", "mse")).strip().lower()
    if reg_type == "mse":
        return nn.MSELoss()
    raise ValueError(f"Unsupported loss.reg_type: {reg_type}")


def _is_loso_finetune_parameter(name: str, condition_q_mode: str) -> bool:
    if condition_q_mode == "subject_day_specific":
        return name.startswith("cond.subject_embed.") or name.startswith("cond.day_embed.")
    if condition_q_mode == "shared_subject_day":
        return name in {"cond.shared_subject_embed", "cond.shared_day_embed"}
    if condition_q_mode == "token_self":
        return name.startswith("encoder.") and ".q_proj." in name
    raise ValueError(f"Unsupported model.condition_q_mode for LOSO finetune: {condition_q_mode}")


def configure_loso_finetune_parameters(model: nn.Module, cfg: Dict) -> List[str]:
    condition_q_mode = str(cfg["model"].get("condition_q_mode", "subject_day_specific")).strip().lower()
    trainable_names: List[str] = []
    for name, param in model.named_parameters():
        trainable = _is_loso_finetune_parameter(name, condition_q_mode)
        param.requires_grad = trainable
        if trainable:
            trainable_names.append(name)

    if not trainable_names:
        raise ValueError(f"No LOSO finetune parameters selected for condition_q_mode={condition_q_mode}")
    return trainable_names


def run_loso_finetune(
    model: nn.Module,
    support_loader: DataLoader,
    regression_loss_fn: nn.Module,
    cfg: Dict,
    device: torch.device,
) -> None:
    loso_finetune_cfg = cast(Dict[str, Any], cfg.get("loso_finetune", {}))
    if not bool(loso_finetune_cfg.get("enabled", False)):
        return

    trainable_names = configure_loso_finetune_parameters(model, cfg)
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(loso_finetune_cfg["lr"]),
        weight_decay=float(loso_finetune_cfg.get("weight_decay", 0.0)),
    )
    epochs = int(loso_finetune_cfg["epochs"])
    print(
        f"[LOSO Finetune] enabled | epochs={epochs} | trainable_params={len(trainable_names)} "
        f"| support_samples={len(cast(Any, support_loader.dataset))}"
    )
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in support_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            sub_id = batch["sub_id"].to(device)
            day_id = batch["day_id"].to(device)

            out = model(
                x=x,
                sub_id=sub_id,
                day_id=day_id,
                compute_contrastive=False,
            )
            loss = regression_loss_fn(out["y_hat"], y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / len(support_loader)
        print(f"[LOSO Finetune] epoch {epoch + 1}/{epochs} | regression_loss={avg_loss:.6f}")

    for param in model.parameters():
        param.requires_grad = True


def build_train_objects(
    cfg: Dict,
    device: torch.device,
    data_context: Optional[PreparedData] = None,
) -> TrainObjects:
    use_contrastive = cast(bool, cfg["loss"]["use_contrastive"])
    train_loader, train_bank_loader, val_loader, loso_support_loader, test_loader, pair_sets = build_dataloaders_and_pairs(
        cfg,
        data_context=data_context,
        build_pairs=use_contrastive,
    )

    model = SubjectDayConditionedContrastiveModel(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    contrastive_loss_fn = SupervisedContrastiveEuclideanLoss(tau=cfg["loss"]["tau"])
    regression_loss_fn = build_regression_loss_fn(cfg)
    reg_weight = float(cfg["loss"].get("reg_weight", 1.0))

    return TrainObjects(
        model=model,
        optimizer=optimizer,
        contrastive_loss_fn=contrastive_loss_fn,
        regression_loss_fn=regression_loss_fn,
        reg_weight=reg_weight,
        use_contrastive=use_contrastive,
        train_loader=train_loader,
        train_bank_loader=train_bank_loader,
        val_loader=val_loader,
        loso_support_loader=loso_support_loader,
        test_loader=test_loader,
        pair_sets=pair_sets,
    )


def _list_checkpoint_epochs(ckpt_dir: str) -> List[Tuple[int, str]]:
    ckpt_paths = sorted(glob(os.path.join(ckpt_dir, "*.pt")))
    ckpt_epochs: List[Tuple[int, str]] = []
    for path in ckpt_paths:
        base = os.path.basename(path)
        digits = "".join(ch for ch in base if ch.isdigit())
        if digits == "":
            continue
        ckpt_epochs.append((int(digits), path))
    return sorted(ckpt_epochs, key=lambda x: x[0])


def _metric_value(metrics: Dict[str, torch.Tensor | float | int], metric_name: str) -> float:
    if metric_name == "mae":
        return float(cast(float, metrics["mae"]))
    if metric_name == "rmse":
        return float(np.sqrt(float(cast(float, metrics["mse"]))))
    return float(cast(float, metrics["avg_r"]))


def _resolve_dim_name(dim_idx: int) -> str:
    if 0 <= dim_idx < len(EMOTION_DIM_NAMES):
        return EMOTION_DIM_NAMES[dim_idx]
    return "N/A"


def _is_better_metric(candidate: float, best: Optional[float], metric_name: str) -> bool:
    if not np.isfinite(candidate):
        return False
    if best is None:
        return True
    if not np.isfinite(best):
        return True
    if metric_name in {"mae", "rmse"}:
        return candidate < best
    return candidate > best


def resolve_r_aggregation(cfg: Dict) -> str:
    split_strategy = str(cfg["split"].get("strategy", "within_subject")).strip().lower()
    if split_strategy != "within_subject":
        return "pooled"

    r_aggregation = str(cfg.get("val", {}).get("r_aggregation", "pooled")).strip().lower()
    if r_aggregation not in {"pooled", "per_subject_mean"}:
        raise ValueError(f"Unsupported val.r_aggregation: {r_aggregation}")
    return r_aggregation


def _append_test_regression_history(
    metric_history: Dict[str, Any],
    test_metrics: Dict[str, Any],
) -> None:
    metric_history["test_mse"] = float(cast(float, test_metrics["mse"]))
    metric_history["test_mae"] = float(cast(float, test_metrics["mae"]))
    metric_history["test_rmse"] = float(np.sqrt(float(cast(float, test_metrics["mse"]))))
    metric_history["test_r2"] = float(cast(float, test_metrics["avg_r2"]))
    metric_history["test_r"] = float(cast(float, test_metrics["avg_r"]))
    metric_history["test_r2_per_dim"] = cast(torch.Tensor, test_metrics["r2_per_dim"]).tolist()
    metric_history["test_r_per_dim"] = cast(torch.Tensor, test_metrics["r_per_dim"]).tolist()
    metric_history["test_invalid_r_dim_indices"] = list(cast(List[int], test_metrics["invalid_r_dim_indices"]))
    metric_history["test_invalid_r2_dim_indices"] = list(cast(List[int], test_metrics["invalid_r2_dim_indices"]))


def run_training_from_config(cfg: Dict, data_context: Optional[PreparedData] = None) -> Dict[str, Any]:
    set_seed(cfg["split"]["seed"])

    device = resolve_train_device(cfg)
    mode = cfg["train"]["mode"]
    val_heads = set(get_val_heads(cfg))
    vis_cfg = cast(Dict[str, Any], cfg["visualization"])
    heat_cfg = cast(Dict[str, Any], vis_cfg["heatmap"])
    curve_cfg = cast(Dict[str, Any], vis_cfg["metric_curve"])
    vis_interval = int(heat_cfg["save_interval"])
    ckpt_save_interval = int(cfg["train"]["ckpt_save_interval"])
    heat_enabled = bool(heat_cfg["enabled"])
    curve_enabled = bool(curve_cfg.get("enabled", False))
    curve_use_cache = bool(curve_cfg.get("use_cache", False))
    best_metric_name = str(cfg.get("val", {}).get("best_metric", "avg_r")).strip().lower()
    r_aggregation = resolve_r_aggregation(cfg)
    best_metric_value: Optional[float] = None
    best_epoch: Optional[int] = None
    test_summary_lines: List[str] = []
    test_summary_metrics: Dict[str, float] = {}
    best_ckpt_path = os.path.join(str(cfg["train"]["ckpt_dir"]), "best_epoch.pt")
    metric_history: Dict[str, Any] = {
        "epochs": [],
        "train_total_loss": [],
        "train_contrastive_loss": [],
        "train_reg_loss": [],
        "top1": [],
        "top5": [],
        "train_r2": [],
        "train_r": [],
        "train_mae": [],
        "train_rmse": [],
        "val_r2": [],
        "val_r": [],
        "val_mae": [],
        "val_rmse": [],
        "train_r2_per_dim": [],
        "train_r_per_dim": [],
        "val_r2_per_dim": [],
        "val_r_per_dim": [],
        "train_invalid_r_dim_indices": [],
        "train_invalid_r2_dim_indices": [],
        "val_invalid_r_dim_indices": [],
        "val_invalid_r2_dim_indices": [],
        "best_metric_name": best_metric_name,
    }
    metric_cache_path = get_metric_cache_path(cfg)

    if mode == "eval":
        print('mode == eval')
        ckpt_epochs = _list_checkpoint_epochs(str(cfg["train"]["ckpt_dir"]))
        if not os.path.exists(metric_cache_path):
            raise FileNotFoundError(
                f"Metric cache not found at {metric_cache_path}. Re-run training to generate the new history format."
            )
        if curve_enabled and curve_use_cache and (not heat_enabled) and os.path.exists(metric_cache_path):
            if not ckpt_epochs:
                raise FileNotFoundError(
                    f"No checkpoints found under {cfg['train']['ckpt_dir']} for cached curve plotting."
                )
            plot_history = load_metric_history(metric_cache_path)
            final_ckpt_name = os.path.basename(ckpt_epochs[-1][1])
            saved_curve_paths = plot_metric_curves(cfg, plot_history, mode, final_ckpt_name)
            for curve_path in saved_curve_paths:
                print(f"[Curve] saved: {curve_path}")
            return {"summary_lines": [], "summary_metrics": {}}

        cached_history = load_metric_history(metric_cache_path)
        cached_epochs = np.asarray(cached_history["epochs"], dtype=np.float32)
        cached_total_losses = np.asarray(cached_history["train_total_loss"], dtype=np.float32)
        cached_contrastive_losses = np.asarray(cached_history["train_contrastive_loss"], dtype=np.float32)
        cached_reg_losses = np.asarray(cached_history["train_reg_loss"], dtype=np.float32)
        n_pairs = min(
            cached_epochs.size,
            cached_total_losses.size,
            cached_contrastive_losses.size,
            cached_reg_losses.size,
        )
        cached_loss_by_epoch: Dict[int, EpochLosses] = {}
        for idx in range(int(n_pairs)):
            ep = int(cached_epochs[idx])
            cached_loss_by_epoch[ep] = EpochLosses(
                total=float(cached_total_losses[idx]),
                contrastive=float(cached_contrastive_losses[idx]),
                regression=float(cached_reg_losses[idx]),
            )

        _, train_bank_loader, val_loader, _, _, _ = build_dataloaders_and_pairs(
            cfg,
            data_context=data_context,
            build_pairs=False,
        )
        model = SubjectDayConditionedContrastiveModel(cfg).to(device)
        heatmap_context = build_heatmap_static_context(cfg, train_bank_loader, val_loader) if heat_enabled else None

        if not ckpt_epochs:
            raise FileNotFoundError(f"No checkpoints found under {cfg['train']['ckpt_dir']}.")
        last_epoch = ckpt_epochs[-1][0]

        for epoch, path in ckpt_epochs:
            ckpt = torch.load(path, map_location=device)
            model.load_state_dict(ckpt["model_state"], strict=False)
            if epoch not in cached_loss_by_epoch:
                raise KeyError(
                    f"Metric cache {metric_cache_path} is missing epoch {epoch} loss entries in the new format."
                )
            epoch_losses = cached_loss_by_epoch[epoch]
            metric_history["epochs"].append(float(epoch))
            metric_history["train_total_loss"].append(float(epoch_losses.total))
            metric_history["train_contrastive_loss"].append(float(epoch_losses.contrastive))
            metric_history["train_reg_loss"].append(float(epoch_losses.regression))

            if "distance" in val_heads:
                (
                    val_acc_top1,
                    val_acc_top5,
                    val_top1_count,
                    val_top5_count,
                    val_total,
                ) = validate_nn_consistency(
                    model=model,
                    val_loader=val_loader,
                    device=device,
                )
                metric_history["top1"].append(float(val_acc_top1))
                metric_history["top5"].append(float(val_acc_top5))
                print(
                    f"Epoch {epoch} | train_total_loss={epoch_losses.total:.6f} "
                    f"| train_contrastive_loss={epoch_losses.contrastive:.6f} "
                    f"| train_reg_loss={epoch_losses.regression:.6f} "
                    f"| top1={val_acc_top1:.6f} ({val_top1_count}/{val_total}) "
                    f"| top5={val_acc_top5:.6f} ({val_top5_count}/{val_total})"
                )
            else:
                metric_history["top1"].append(np.nan)
                metric_history["top5"].append(np.nan)

            if "regression" in val_heads:
                train_metrics = evaluate_regression_metrics_with_per_dim(
                    model=model,
                    data_loader=train_bank_loader,
                    device=device,
                    r_aggregation=r_aggregation,
                )
                val_metrics = evaluate_regression_metrics_with_per_dim(
                    model=model,
                    data_loader=val_loader,
                    device=device,
                    r_aggregation=r_aggregation,
                )
                train_mse = float(cast(float, train_metrics["mse"]))
                train_mae = float(cast(float, train_metrics["mae"]))
                train_r2 = float(cast(float, train_metrics["avg_r2"]))
                train_avg_r = float(cast(float, train_metrics["avg_r"]))
                train_max_r = float(cast(float, train_metrics["max_r"]))
                train_max_dim_idx = int(cast(int, train_metrics["max_dim_idx"]))
                val_mse = float(cast(float, val_metrics["mse"]))
                val_mae = float(cast(float, val_metrics["mae"]))
                val_r2 = float(cast(float, val_metrics["avg_r2"]))
                val_avg_r = float(cast(float, val_metrics["avg_r"]))
                val_max_r = float(cast(float, val_metrics["max_r"]))
                val_max_dim_idx = int(cast(int, val_metrics["max_dim_idx"]))
                train_max_dim_name = _resolve_dim_name(train_max_dim_idx)
                val_max_dim_name = _resolve_dim_name(val_max_dim_idx)
                metric_history["train_r2"].append(float(train_r2))
                metric_history["train_r"].append(float(train_avg_r))
                metric_history["val_r2"].append(float(val_r2))
                metric_history["val_r"].append(float(val_avg_r))
                metric_history["train_r2_per_dim"].append(cast(torch.Tensor, train_metrics["r2_per_dim"]).tolist())
                metric_history["train_r_per_dim"].append(cast(torch.Tensor, train_metrics["r_per_dim"]).tolist())
                metric_history["val_r2_per_dim"].append(cast(torch.Tensor, val_metrics["r2_per_dim"]).tolist())
                metric_history["val_r_per_dim"].append(cast(torch.Tensor, val_metrics["r_per_dim"]).tolist())
                metric_history["train_invalid_r_dim_indices"].append(list(cast(List[int], train_metrics["invalid_r_dim_indices"])))
                metric_history["train_invalid_r2_dim_indices"].append(list(cast(List[int], train_metrics["invalid_r2_dim_indices"])))
                metric_history["val_invalid_r_dim_indices"].append(list(cast(List[int], val_metrics["invalid_r_dim_indices"])))
                metric_history["val_invalid_r2_dim_indices"].append(list(cast(List[int], val_metrics["invalid_r2_dim_indices"])))
                print(
                    f"Epoch {epoch} | train_total_loss={epoch_losses.total:.6f} "
                    f"| train_contrastive_loss={epoch_losses.contrastive:.6f} "
                    f"| train_reg_loss={epoch_losses.regression:.6f} "
                    f"| train_mse={train_mse:.6f} | train_mae={train_mae:.6f} "
                    f"| train_r2={train_r2:.6f} "
                    f"| train_avg_r={train_avg_r:.6f} | train_max_r={train_max_r:.6f}({train_max_dim_name}) "
                    f"| val_mse={val_mse:.6f} | val_mae={val_mae:.6f} | val_r2={val_r2:.6f} "
                    f"| val_avg_r={val_avg_r:.6f} | val_max_r={val_max_r:.6f}({val_max_dim_name})"
                )
            else:
                metric_history["train_r2"].append(np.nan)
                metric_history["train_r"].append(np.nan)
                metric_history["val_r2"].append(np.nan)
                metric_history["val_r"].append(np.nan)
                metric_history["train_r2_per_dim"].append([float(np.nan)] * len(EMOTION_DIM_NAMES))
                metric_history["train_r_per_dim"].append([float(np.nan)] * len(EMOTION_DIM_NAMES))
                metric_history["val_r2_per_dim"].append([float(np.nan)] * len(EMOTION_DIM_NAMES))
                metric_history["val_r_per_dim"].append([float(np.nan)] * len(EMOTION_DIM_NAMES))
                metric_history["train_invalid_r_dim_indices"].append([])
                metric_history["train_invalid_r2_dim_indices"].append([])
                metric_history["val_invalid_r_dim_indices"].append([])
                metric_history["val_invalid_r2_dim_indices"].append([])

            if heat_enabled and ((epoch % vis_interval == 0) or (epoch == last_epoch)):
                run_heatmap_visualization(cfg, epoch, context=heatmap_context, model=model)

        save_metric_history(metric_cache_path, metric_history)
        if curve_enabled:
            plot_history = load_metric_history(metric_cache_path) if curve_use_cache else metric_history
            final_ckpt_name = os.path.basename(ckpt_epochs[-1][1])
            saved_curve_paths = plot_metric_curves(cfg, plot_history, mode, final_ckpt_name)
            for curve_path in saved_curve_paths:
                print(f"[Curve] saved: {curve_path}")

        return {"summary_lines": [], "summary_metrics": {}}

    objs = build_train_objects(cfg=cfg, device=device, data_context=data_context)
    heatmap_context = build_heatmap_static_context(cfg, objs.train_bank_loader, objs.val_loader) if heat_enabled else None

    if "distance" in val_heads:
        y_val, trial_uid_val = collect_labels_from_loader(objs.val_loader)
        n_val = int(y_val.shape[0])
        random_baseline = compute_random_nn_baseline(y_val, trial_uid_val)
        (
            untrained_baseline_top1,
            untrained_baseline_top5,
            untrained_top1_count,
            untrained_top5_count,
            untrained_total,
        ) = validate_nn_consistency(
            model=objs.model,
            val_loader=objs.val_loader,
            device=device,
        )
        print(f"Random baseline (val_nn_consistency)={random_baseline:.6f} | n_val={n_val}")
        print(
            f"Untrained model baseline top1: {untrained_baseline_top1:.6f} ({untrained_top1_count}/{untrained_total}) "
            f"| top5: {untrained_baseline_top5:.6f} ({untrained_top5_count}/{untrained_total})"
        )
    if "regression" in val_heads:
        train_mse, train_mae, train_r2, train_avg_r, train_max_r, train_max_dim_idx = evaluate_regression_metrics(
            model=objs.model,
            data_loader=objs.train_bank_loader,
            device=device,
            r_aggregation=r_aggregation,
        )
        val_mse, val_mae, val_r2, val_avg_r, val_max_r, val_max_dim_idx = evaluate_regression_metrics(
            model=objs.model,
            data_loader=objs.val_loader,
            device=device,
            r_aggregation=r_aggregation,
        )
        train_max_dim_name = _resolve_dim_name(train_max_dim_idx)
        val_max_dim_name = _resolve_dim_name(val_max_dim_idx)
        print(
            f"Untrained model baseline | train_mse={train_mse:.6f} | train_mae={train_mae:.6f} "
            f"| train_r2={train_r2:.6f} "
            f"| train_avg_r={train_avg_r:.6f} | train_max_r={train_max_r:.6f}({train_max_dim_name}) "
            f"| val_mse={val_mse:.6f} | val_mae={val_mae:.6f} | val_r2={val_r2:.6f} "
            f"| val_avg_r={val_avg_r:.6f} | val_max_r={val_max_r:.6f}({val_max_dim_name})"
        )

    memory_bank: Optional[torch.Tensor] = None
    if objs.use_contrastive:
        n_train = len(cast(Any, objs.train_loader.dataset))
        d_z = cfg["model"]["D_z"]
        print('Building initial memory bank...')
        memory_bank = refresh_memory_bank(
            model=objs.model,
            train_bank_loader=objs.train_bank_loader,
            device=device,
            n_train=n_train,
            d_z=d_z,
        )
        print('Initial memory bank built')

    save_dir = cfg["train"]["ckpt_dir"]
    os.makedirs(save_dir, exist_ok=True)
    total_epochs = int(cfg["train"]["epochs"])

    for epoch in range(total_epochs):
        cur_epoch = epoch + 1
        epoch_losses = train_one_epoch(
            model=objs.model,
            train_loader=objs.train_loader,
            optimizer=objs.optimizer,
            contrastive_loss_fn=objs.contrastive_loss_fn,
            regression_loss_fn=objs.regression_loss_fn,
            reg_weight=objs.reg_weight,
            use_contrastive=objs.use_contrastive,
            memory_bank=memory_bank,
            pair_sets=objs.pair_sets,
            device=device,
        )
        metric_history["epochs"].append(float(cur_epoch))
        metric_history["train_total_loss"].append(float(epoch_losses.total))
        metric_history["train_contrastive_loss"].append(float(epoch_losses.contrastive))
        metric_history["train_reg_loss"].append(float(epoch_losses.regression))

        if "distance" in val_heads:
            (
                val_acc_top1,
                val_acc_top5,
                val_top1_count,
                val_top5_count,
                val_total,
            ) = validate_nn_consistency(
                model=objs.model,
                val_loader=objs.val_loader,
                device=device,
            )
            metric_history["top1"].append(float(val_acc_top1))
            metric_history["top5"].append(float(val_acc_top5))
            print(
                f"Epoch {cur_epoch}/{cfg['train']['epochs']} | train_total_loss={epoch_losses.total:.6f} "
                f"| train_contrastive_loss={epoch_losses.contrastive:.6f} "
                f"| train_reg_loss={epoch_losses.regression:.6f} "
                f"| top1={val_acc_top1:.6f} ({val_top1_count}/{val_total}) "
                f"| top5={val_acc_top5:.6f} ({val_top5_count}/{val_total})"
            )
        else:
            metric_history["top1"].append(np.nan)
            metric_history["top5"].append(np.nan)

        if "regression" in val_heads or best_metric_name in {"avg_r", "mae", "rmse"}:
            train_metrics = evaluate_regression_metrics_with_per_dim(
                model=objs.model,
                data_loader=objs.train_bank_loader,
                device=device,
                r_aggregation=r_aggregation,
            )
            val_metrics = evaluate_regression_metrics_with_per_dim(
                model=objs.model,
                data_loader=objs.val_loader,
                device=device,
                r_aggregation=r_aggregation,
            )
            train_mse = float(cast(float, train_metrics["mse"]))
            train_mae = float(cast(float, train_metrics["mae"]))
            train_rmse = float(np.sqrt(train_mse))
            train_r2 = float(cast(float, train_metrics["avg_r2"]))
            train_avg_r = float(cast(float, train_metrics["avg_r"]))
            train_max_r = float(cast(float, train_metrics["max_r"]))
            train_max_dim_idx = int(cast(int, train_metrics["max_dim_idx"]))
            val_mse = float(cast(float, val_metrics["mse"]))
            val_mae = float(cast(float, val_metrics["mae"]))
            val_rmse = float(np.sqrt(val_mse))
            val_r2 = float(cast(float, val_metrics["avg_r2"]))
            val_avg_r = float(cast(float, val_metrics["avg_r"]))
            val_max_r = float(cast(float, val_metrics["max_r"]))
            val_max_dim_idx = int(cast(int, val_metrics["max_dim_idx"]))
            train_max_dim_name = _resolve_dim_name(train_max_dim_idx)
            val_max_dim_name = _resolve_dim_name(val_max_dim_idx)
            metric_history["train_r2"].append(float(train_r2))
            metric_history["train_r"].append(float(train_avg_r))
            metric_history["train_mae"].append(float(train_mae))
            metric_history["train_rmse"].append(float(train_rmse))
            metric_history["val_r2"].append(float(val_r2))
            metric_history["val_r"].append(float(val_avg_r))
            metric_history["val_mae"].append(float(val_mae))
            metric_history["val_rmse"].append(float(val_rmse))
            metric_history["train_r2_per_dim"].append(cast(torch.Tensor, train_metrics["r2_per_dim"]).tolist())
            metric_history["train_r_per_dim"].append(cast(torch.Tensor, train_metrics["r_per_dim"]).tolist())
            metric_history["val_r2_per_dim"].append(cast(torch.Tensor, val_metrics["r2_per_dim"]).tolist())
            metric_history["val_r_per_dim"].append(cast(torch.Tensor, val_metrics["r_per_dim"]).tolist())
            metric_history["train_invalid_r_dim_indices"].append(list(cast(List[int], train_metrics["invalid_r_dim_indices"])))
            metric_history["train_invalid_r2_dim_indices"].append(list(cast(List[int], train_metrics["invalid_r2_dim_indices"])))
            metric_history["val_invalid_r_dim_indices"].append(list(cast(List[int], val_metrics["invalid_r_dim_indices"])))
            metric_history["val_invalid_r2_dim_indices"].append(list(cast(List[int], val_metrics["invalid_r2_dim_indices"])))
            cur_best_metric_value = _metric_value(val_metrics, best_metric_name)
            if _is_better_metric(cur_best_metric_value, best_metric_value, best_metric_name):
                best_metric_value = cur_best_metric_value
                best_epoch = cur_epoch
                torch.save(
                    {
                        "epoch": cur_epoch,
                        "model_state": objs.model.state_dict(),
                        "optimizer_state": objs.optimizer.state_dict(),
                        "config": cfg,
                        "best_metric_name": best_metric_name,
                        "best_metric_value": best_metric_value,
                    },
                    best_ckpt_path,
                )
            best_metric_display = (
                f"{best_metric_value:.6f}({best_epoch})"
                if (best_metric_value is not None and np.isfinite(best_metric_value) and best_epoch is not None)
                else "nan(None)"
            )
            print(
                f"Epoch {cur_epoch}/{cfg['train']['epochs']} | train_total_loss={epoch_losses.total:.6f} "
                f"| train_contrastive_loss={epoch_losses.contrastive:.6f} "
                f"| train_reg_loss={epoch_losses.regression:.6f} "
                f"| train_mse={train_mse:.6f} | train_mae={train_mae:.6f} | train_rmse={train_rmse:.6f} "
                f"| train_r2={train_r2:.6f} "
                f"| train_avg_r={train_avg_r:.6f} | train_max_r={train_max_r:.6f}({train_max_dim_name}) "
                f"| val_mse={val_mse:.6f} | val_mae={val_mae:.6f} | val_rmse={val_rmse:.6f} "
                f"| val_r2={val_r2:.6f} | val_avg_r={val_avg_r:.6f} "
                f"| val_max_r={val_max_r:.6f}({val_max_dim_name}) "
                f"| best_{best_metric_name}={best_metric_display}"
            )
        else:
            metric_history["train_r2"].append(np.nan)
            metric_history["train_r"].append(np.nan)
            metric_history["train_mae"].append(np.nan)
            metric_history["train_rmse"].append(np.nan)
            metric_history["val_r2"].append(np.nan)
            metric_history["val_r"].append(np.nan)
            metric_history["val_mae"].append(np.nan)
            metric_history["val_rmse"].append(np.nan)
            metric_history["train_r2_per_dim"].append([float(np.nan)] * len(EMOTION_DIM_NAMES))
            metric_history["train_r_per_dim"].append([float(np.nan)] * len(EMOTION_DIM_NAMES))
            metric_history["val_r2_per_dim"].append([float(np.nan)] * len(EMOTION_DIM_NAMES))
            metric_history["val_r_per_dim"].append([float(np.nan)] * len(EMOTION_DIM_NAMES))
            metric_history["train_invalid_r_dim_indices"].append([])
            metric_history["train_invalid_r2_dim_indices"].append([])
            metric_history["val_invalid_r_dim_indices"].append([])
            metric_history["val_invalid_r2_dim_indices"].append([])

        if (cur_epoch % ckpt_save_interval == 0) or (cur_epoch == total_epochs):
            ckpt_path = os.path.join(save_dir, f"epoch_{cur_epoch}.pt")
            torch.save(
                {
                    "epoch": cur_epoch,
                    "model_state": objs.model.state_dict(),
                    "optimizer_state": objs.optimizer.state_dict(),
                    "config": cfg,
                },
                ckpt_path,
            )

        if heat_enabled and ((cur_epoch % vis_interval == 0) or (cur_epoch == total_epochs)):
            run_heatmap_visualization(cfg, cur_epoch, context=heatmap_context, model=objs.model)

        if objs.use_contrastive:
            memory_bank = refresh_memory_bank(
                model=objs.model,
                train_bank_loader=objs.train_bank_loader,
                device=device,
                n_train=n_train,
                d_z=d_z,
            )

    if best_epoch is not None:
        metric_history["best_epoch"] = float(best_epoch)
        metric_history["best_metric_value"] = float(cast(float, best_metric_value))
        test_summary_metrics["best_epoch"] = float(best_epoch)
        test_summary_metrics[f"best_{best_metric_name}"] = float(cast(float, best_metric_value))
        if objs.test_loader is not None:
            best_ckpt = torch.load(best_ckpt_path, map_location=device)
            objs.model.load_state_dict(best_ckpt["model_state"], strict=False)
            loso_finetune_cfg = cast(Dict[str, Any], cfg.get("loso_finetune", {}))
            if bool(loso_finetune_cfg.get("enabled", False)) and bool(cfg["split"].get("is_loso_fold", False)):
                if objs.loso_support_loader is None:
                    raise ValueError("LOSO finetune is enabled but support_loader is empty.")
                run_loso_finetune(
                    model=objs.model,
                    support_loader=objs.loso_support_loader,
                    regression_loss_fn=objs.regression_loss_fn,
                    cfg=cfg,
                    device=device,
                )
            test_metrics = evaluate_regression_metrics_with_per_dim(
                model=objs.model,
                data_loader=objs.test_loader,
                device=device,
                r_aggregation=r_aggregation,
            )
            _append_test_regression_history(metric_history, test_metrics)
            test_mse = float(cast(float, test_metrics["mse"]))
            test_mae = float(cast(float, test_metrics["mae"]))
            test_rmse = float(np.sqrt(test_mse))
            test_r2 = float(cast(float, test_metrics["avg_r2"]))
            test_avg_r = float(cast(float, test_metrics["avg_r"]))
            test_max_r = float(cast(float, test_metrics["max_r"]))
            test_summary_metrics["test_mse"] = test_mse
            test_summary_metrics["test_mae"] = test_mae
            test_summary_metrics["test_rmse"] = test_rmse
            test_summary_metrics["test_r2"] = test_r2
            test_summary_metrics["test_avg_r"] = test_avg_r
            test_summary_metrics["test_max_r"] = test_max_r
            test_max_dim_idx = int(cast(int, test_metrics["max_dim_idx"]))
            test_max_dim_name = _resolve_dim_name(test_max_dim_idx)
            test_summary_metrics["test_max_dim_idx"] = float(test_max_dim_idx)
            regression_summary_line = (
                f"Best epoch={best_epoch} | best_{best_metric_name}={best_metric_value:.6f} "
                f"| test_mse={test_mse:.6f} | test_mae={test_mae:.6f} | test_rmse={test_rmse:.6f} "
                f"| test_r2={test_r2:.6f} | test_avg_r={test_avg_r:.6f} "
                f"| test_max_r={test_max_r:.6f}({test_max_dim_name})"
            )
            test_summary_lines.append(regression_summary_line)
            print(regression_summary_line)
            if "distance" in val_heads:
                (
                    test_acc_top1,
                    test_acc_top5,
                    test_top1_count,
                    test_top5_count,
                    test_total,
                ) = validate_nn_consistency(
                    model=objs.model,
                    val_loader=objs.test_loader,
                    device=device,
                )
                metric_history["test_top1"] = float(test_acc_top1)
                metric_history["test_top5"] = float(test_acc_top5)
                test_summary_metrics["test_top1"] = float(test_acc_top1)
                test_summary_metrics["test_top5"] = float(test_acc_top5)
                distance_summary_line = (
                    f"Best epoch={best_epoch} | test_top1={test_acc_top1:.6f} ({test_top1_count}/{test_total}) "
                    f"| test_top5={test_acc_top5:.6f} ({test_top5_count}/{test_total})"
                )
                test_summary_lines.append(distance_summary_line)
                print(distance_summary_line)

    save_metric_history(metric_cache_path, metric_history)
    if curve_enabled:
        plot_history = load_metric_history(metric_cache_path) if curve_use_cache else metric_history
        saved_curve_paths = plot_metric_curves(cfg, plot_history, mode, f"epoch_{total_epochs}.pt")
        for curve_path in saved_curve_paths:
            print(f"[Curve] saved: {curve_path}")
    return {"summary_lines": test_summary_lines, "summary_metrics": test_summary_metrics}


def run_training(config_path: str) -> Dict[str, Any]:
    cfg = load_config(config_path)
    return run_training_from_config(cfg)
