import os

import yaml

from src.engine import load_config
from training_runner import RunStrategy, run_training_pipeline


BASE_DIR = os.path.dirname(__file__)
CONFIG_PATH = os.path.join(BASE_DIR, "configs", "subject_day_contrastive.yaml")


def get_ckpt_dir_name(cfg: dict) -> str:
    return os.path.basename(os.path.normpath(str(cfg["train"]["ckpt_dir"])))


def apply_ckpt_name_rules(cfg: dict, ckpt_name: str) -> RunStrategy:
    if "csub" in ckpt_name:
        cfg["split"]["strategy"] = "cross_subject"
        run_strategy = "loso"
    else:
        cfg["split"]["strategy"] = "within_subject"
        run_strategy = "within_subject"

    if "wo_norm" in ckpt_name:
        cfg["data"]["normalize_by_subject"] = False
        cfg["model"]["use_subject_stratified_norm"] = False
    elif "norm" in ckpt_name:
        cfg["data"]["normalize_by_subject"] = True
        cfg["model"]["use_subject_stratified_norm"] = True

    cfg["loss"]["use_contrastive"] = "wo_contr" not in ckpt_name
    cfg["model"]["use_spatial_projection"] = "wo_proj" not in ckpt_name

    if "shared_emb" in ckpt_name:
        cfg["model"]["condition_q_mode"] = "shared_subject_day"
    elif "universal_QKV" in ckpt_name:
        cfg["model"]["condition_q_mode"] = "token_self"
    else:
        cfg["model"]["condition_q_mode"] = "subject_day_specific"

    if "persub_mean" in ckpt_name:
        cfg["val"]["r_aggregation"] = "per_subject_mean"
    else:
        cfg["val"]["r_aggregation"] = "pooled"

    return run_strategy


def save_config(cfg: dict) -> None:
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def main() -> None:
    cfg = load_config(CONFIG_PATH)
    ckpt_name = get_ckpt_dir_name(cfg)
    run_strategy = apply_ckpt_name_rules(cfg, ckpt_name)
    save_config(cfg)
    print(f"[AutoConfig] ckpt_dir name: {ckpt_name}")
    print(f"[AutoConfig] saved config: {CONFIG_PATH}")
    print(f"[AutoConfig] running: {run_strategy}")
    run_training_pipeline(cfg, run_strategy)


if __name__ == "__main__":
    main()
