import math
import os
from dataclasses import dataclass
from glob import glob
from typing import Any, Dict, List, Optional, Set, Tuple, cast

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class TrialMeta:
    trial_uid: int
    sub_id: int
    day_id: int
    sample_indices: List[int]


@dataclass
class LoadedData:
    x: np.ndarray
    y: np.ndarray
    sub_id: np.ndarray
    day_id: np.ndarray
    trial_uid: np.ndarray
    trials: List[TrialMeta]


@dataclass
class PairSets:
    positives: List[torch.Tensor]
    negatives: List[torch.Tensor]


@dataclass
class PreparedData:
    loaded: LoadedData
    raw_subject_ids: List[int]
    sub_map: Dict[int, int]
    day_map: Dict[Tuple[int, int], int]


@dataclass
class FinetuneLoaders:
    support_loader: DataLoader
    query_loader: DataLoader
    contrast_pool_loader: Optional[DataLoader]
    pair_sets: Optional[PairSets]
    pool_size: int


def _numeric_suffix(name: str, prefix: str) -> int:
    return int(name.replace(prefix, ""))


def load_h5_samples(data_dir: str, file_glob: str) -> LoadedData:
    h5_paths = sorted(glob(os.path.join(data_dir, file_glob)))
    print(f'Found {len(h5_paths)} files')

    x_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    sub_list: List[int] = []
    day_list: List[int] = []
    trial_uid_list: List[int] = []
    trials: List[TrialMeta] = []

    global_trial_uid = 0
    global_sample_idx = 0

    for h5_path in h5_paths:
        print(f'Loading {h5_path}...')
        with h5py.File(h5_path, "r") as f:
            trial_names = sorted(list(f.keys()), key=lambda n: _numeric_suffix(n, "trial"))
            for trial_name in trial_names:
                trial_group = cast(Any, f[trial_name])
                sample_names = sorted(list(cast(Any, trial_group).keys()), key=lambda n: _numeric_suffix(n, "sample"))

                first_sample = cast(Any, trial_group[sample_names[0]])
                first_de = cast(Any, first_sample["de"])
                sub_id = int(np.asarray(first_de.attrs["sub_id"]).item())
                day_id = int(np.asarray(first_de.attrs["day_id"]).item())

                trial_sample_indices: List[int] = []

                for sample_name in sample_names:
                    sample_group = cast(Any, trial_group[sample_name])
                    de_ds = cast(Any, sample_group["de"])
                    de = np.asarray(de_ds[...], dtype=np.float32)
                    label = np.asarray(de_ds.attrs["label"], dtype=np.float32)

                    x_list.append(de)
                    y_list.append(label)
                    sub_list.append(sub_id)
                    day_list.append(day_id)
                    trial_uid_list.append(global_trial_uid)

                    trial_sample_indices.append(global_sample_idx)
                    global_sample_idx += 1

                trials.append(
                    TrialMeta(
                        trial_uid=global_trial_uid,
                        sub_id=sub_id,
                        day_id=day_id,
                        sample_indices=trial_sample_indices,
                    )
                )
                global_trial_uid += 1

    x = np.stack(x_list, axis=0)
    y = np.stack(y_list, axis=0)
    sub_id = np.asarray(sub_list, dtype=np.int64)
    day_id = np.asarray(day_list, dtype=np.int64)
    trial_uid = np.asarray(trial_uid_list, dtype=np.int64)

    return LoadedData(x=x, y=y, sub_id=sub_id, day_id=day_id, trial_uid=trial_uid, trials=trials)


def split_trials_per_subject_day(
    trials: List[TrialMeta],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    split_mode: str,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)

    group_map: Dict[int, List[TrialMeta]] = {}
    for t in trials:
        group_map.setdefault(t.day_id, []).append(t)

    train_trial_uids: List[int] = []
    val_trial_uids: List[int] = []
    test_trial_uids: List[int] = []

    for global_day_id in sorted(group_map.keys()):
        group_trials = group_map[global_day_id]
        sub_ids = sorted({int(t.sub_id) for t in group_trials})
        if len(sub_ids) != 1:
            raise ValueError(
                f"Global day group {global_day_id} contains multiple mapped sub_id values: {sub_ids}"
            )
        mapped_sub_id = sub_ids[0]
        trial_ids = np.asarray([t.trial_uid for t in group_trials], dtype=np.int64)
        perm = rng.permutation(len(trial_ids))
        trial_ids = trial_ids[perm]

        if split_mode == "train_val":
            ratio_sum = train_ratio + val_ratio
            train_n = int(math.ceil((train_ratio / ratio_sum) * len(trial_ids)))
            val_n = len(trial_ids) - train_n
            test_n = 0
        else:
            if len(trial_ids) < 3:
                raise ValueError(
                    "Insufficient trials for train_val_test split: "
                    f"mapped_sub_id={mapped_sub_id}, global_day_id={global_day_id}, "
                    f"trial_count={len(trial_ids)}"
                )
            val_n = 1
            test_n = 1
            train_n = len(trial_ids) - val_n - test_n

        empty_splits: List[str] = []
        if train_n <= 0:
            empty_splits.append("train")
        if val_n <= 0:
            empty_splits.append("val")
        if split_mode == "train_val_test" and test_n <= 0:
            empty_splits.append("test")
        if empty_splits:
            raise ValueError(
                "Empty split for subject-day group: "
                f"empty_splits={empty_splits}, mapped_sub_id={mapped_sub_id}, "
                f"global_day_id={global_day_id}, trial_count={len(trial_ids)}, "
                f"split_mode={split_mode}, train_ratio={train_ratio}, "
                f"val_ratio={val_ratio}, test_ratio={test_ratio}, "
                f"train_n={train_n}, val_n={val_n}, test_n={test_n}"
            )

        train_trial_uids.extend(trial_ids[:train_n].tolist())
        val_trial_uids.extend(trial_ids[train_n:train_n + val_n].tolist())
        if split_mode == "train_val_test":
            test_trial_uids.extend(trial_ids[train_n + val_n:].tolist())

    return (
        np.asarray(train_trial_uids, dtype=np.int64),
        np.asarray(val_trial_uids, dtype=np.int64),
        np.asarray(test_trial_uids, dtype=np.int64),
    )


def split_trials_cross_subject(
    trials: List[TrialMeta],
    test_subject_id: int,
    val_subject_id: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_trial_uids: List[int] = []
    val_trial_uids: List[int] = []
    test_trial_uids: List[int] = []

    for t in trials:
        if t.sub_id == test_subject_id:
            test_trial_uids.append(t.trial_uid)
        elif t.sub_id == val_subject_id:
            val_trial_uids.append(t.trial_uid)
        else:
            train_trial_uids.append(t.trial_uid)

    return (
        np.asarray(train_trial_uids, dtype=np.int64),
        np.asarray(val_trial_uids, dtype=np.int64),
        np.asarray(test_trial_uids, dtype=np.int64),
    )


def expand_sample_indices_from_trials(trials: List[TrialMeta], selected_trial_uids: np.ndarray) -> np.ndarray:
    selected_set = set(selected_trial_uids.tolist())
    sample_indices: List[int] = []
    for t in trials:
        if t.trial_uid in selected_set:
            sample_indices.extend(t.sample_indices)
    return np.asarray(sample_indices, dtype=np.int64)


def select_loso_support_sample_indices(
    loaded: LoadedData,
    test_sample_idx: np.ndarray,
    samples_per_day: int,
    seed: int,
) -> np.ndarray:
    if samples_per_day <= 0:
        raise ValueError(f"loso_finetune.samples_per_day must be positive, got {samples_per_day}")

    subject_ids = np.unique(loaded.sub_id[test_sample_idx])
    if len(subject_ids) != 1:
        raise ValueError(f"LOSO support selection expects one test subject, got {subject_ids.tolist()}")
    subject_id = int(subject_ids[0])

    rng = np.random.default_rng(seed)
    support_sample_indices: List[int] = []
    day_ids = np.unique(loaded.day_id[test_sample_idx])
    for day_id_value in sorted(int(v) for v in day_ids.tolist()):
        day_sample_idx = test_sample_idx[loaded.day_id[test_sample_idx] == day_id_value]
        trial_to_samples: Dict[int, List[int]] = {}
        for sample_idx_value in day_sample_idx.tolist():
            trial_uid = int(loaded.trial_uid[int(sample_idx_value)])
            trial_to_samples.setdefault(trial_uid, []).append(int(sample_idx_value))

        trial_uids = sorted(trial_to_samples.keys())
        if len(trial_uids) < samples_per_day:
            raise ValueError(
                "Insufficient LOSO support samples: "
                f"subject_id={subject_id}, day_id={day_id_value}, "
                f"distinct_trial_count={len(trial_uids)}, required={samples_per_day}"
            )

        selected_trials = np.asarray(trial_uids, dtype=np.int64)
        selected_trials = selected_trials[rng.permutation(len(selected_trials))[:samples_per_day]]
        for trial_uid_value in sorted(int(v) for v in selected_trials.tolist()):
            support_sample_indices.extend(sorted(trial_to_samples[trial_uid_value]))

    return np.asarray(support_sample_indices, dtype=np.int64)


def exclude_sample_indices(sample_indices: np.ndarray, excluded_sample_indices: np.ndarray) -> np.ndarray:
    excluded: Set[int] = set(int(v) for v in excluded_sample_indices.tolist())
    kept = [int(v) for v in sample_indices.tolist() if int(v) not in excluded]
    return np.asarray(kept, dtype=np.int64)


def normalize_x_by_subject(x: np.ndarray, sub_id: np.ndarray, stats_sample_idx: np.ndarray) -> np.ndarray:
    x_norm = x.copy()

    for subject_id in np.unique(sub_id):
        subject_mask = sub_id == subject_id
        stats_subject_idx = stats_sample_idx[sub_id[stats_sample_idx] == subject_id]
        mean = x[stats_subject_idx].mean(axis=0)
        std = x[stats_subject_idx].std(axis=0)
        x_norm[subject_mask] = (x[subject_mask] - mean) / std

    return x_norm


def build_valid_mask_from_trial_uid(trial_uid: torch.Tensor) -> torch.Tensor:
    same_trial = trial_uid.unsqueeze(1) == trial_uid.unsqueeze(0)
    return ~same_trial


def precompute_pairs(train_labels: np.ndarray, train_trial_uid: np.ndarray, neg_top_ratio: float) -> PairSets:
    y = torch.tensor(train_labels, dtype=torch.float32)
    trial_uid = torch.tensor(train_trial_uid, dtype=torch.long)
    dist = torch.cdist(y, y, p=2)

    nt = dist.shape[0]

    valid_mask = build_valid_mask_from_trial_uid(trial_uid)

    dist_for_pos = dist.clone()
    dist_for_pos[~valid_mask] = float("inf")
    dist_for_pos[torch.arange(nt), torch.arange(nt)] = float("inf")

    dist_for_neg = dist.clone()
    dist_for_neg[~valid_mask] = float("-inf")
    dist_for_neg[torch.arange(nt), torch.arange(nt)] = float("-inf")

    positives: List[torch.Tensor] = []
    negatives: List[torch.Tensor] = []

    for i in range(nt):
        row_pos = dist_for_pos[i]
        min_val = torch.min(row_pos)
        pos_idx = torch.where(row_pos == min_val)[0].to(torch.long)

        row_neg = dist_for_neg[i]
        valid_count = int(valid_mask[i].sum().item())
        neg_k = int(math.ceil(valid_count * neg_top_ratio))
        sorted_desc = torch.argsort(row_neg, descending=True)
        neg_idx = sorted_desc[:neg_k].to(torch.long)

        positives.append(pos_idx)
        negatives.append(neg_idx)

    return PairSets(positives=positives, negatives=negatives)


class EEGDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sub_id: np.ndarray,
        day_id: np.ndarray,
        trial_uid: np.ndarray,
        sample_indices: np.ndarray,
        local_index: np.ndarray,
    ):
        self.x = x
        self.y = y
        self.sub_id = sub_id
        self.day_id = day_id
        self.trial_uid = trial_uid
        self.sample_indices = sample_indices
        self.local_index = local_index

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        gidx = int(self.sample_indices[idx])
        return {
            "x": torch.tensor(self.x[gidx], dtype=torch.float32),
            "y": torch.tensor(self.y[gidx], dtype=torch.float32),
            "sub_id": torch.tensor(self.sub_id[gidx], dtype=torch.long),
            "day_id": torch.tensor(self.day_id[gidx], dtype=torch.long),
            "trial_uid": torch.tensor(self.trial_uid[gidx], dtype=torch.long),
            "local_index": torch.tensor(self.local_index[idx], dtype=torch.long),
        }


def prepare_data_context(cfg: Dict) -> PreparedData:
    loaded = load_h5_samples(
        data_dir=cfg["data"]["h5_dir"],
        file_glob=cfg["data"]["h5_glob"],
    )
    print('Data loaded')

    raw_sub_per_sample = loaded.sub_id.copy()
    raw_day_per_sample = loaded.day_id.copy()

    unique_sub = np.unique(raw_sub_per_sample)
    raw_subject_ids = [int(v) for v in unique_sub.tolist()]
    sub_map = {int(v): i for i, v in enumerate(unique_sub.tolist())}
    loaded.sub_id = np.asarray([sub_map[int(v)] for v in loaded.sub_id], dtype=np.int64)

    subject_day_keys = sorted(
        {(int(sub_id), int(day_id)) for sub_id, day_id in zip(raw_sub_per_sample.tolist(), raw_day_per_sample.tolist())}
    )
    day_map = {key: i for i, key in enumerate(subject_day_keys)}
    loaded.day_id = np.asarray(
        [
            day_map[(int(sub_id), int(day_id))]
            for sub_id, day_id in zip(raw_sub_per_sample.tolist(), raw_day_per_sample.tolist())
        ],
        dtype=np.int64,
    )

    for t in loaded.trials:
        raw_trial_sub_id = int(t.sub_id)
        raw_trial_day_id = int(t.day_id)
        t.sub_id = sub_map[raw_trial_sub_id]
        t.day_id = day_map[(raw_trial_sub_id, raw_trial_day_id)]

    cfg["data"]["num_subjects"] = int(len(unique_sub))
    cfg["data"]["num_days"] = int(len(subject_day_keys))

    return PreparedData(
        loaded=loaded,
        raw_subject_ids=raw_subject_ids,
        sub_map=sub_map,
        day_map=day_map,
    )


def build_dataloaders_and_pairs(
    cfg: Dict,
    data_context: PreparedData,
    build_pairs: bool = True,
) -> Tuple[
    DataLoader,
    DataLoader,
    DataLoader,
    Optional[DataLoader],
    Optional[DataLoader],
    Optional[PairSets],
    Optional[FinetuneLoaders],
    Optional[FinetuneLoaders],
]:
    cfg["data"]["num_subjects"] = int(len(data_context.raw_subject_ids))
    cfg["data"]["num_days"] = int(len(data_context.day_map))

    loaded = data_context.loaded

    split_strategy = str(cfg["split"].get("strategy", "within_subject")).strip().lower()
    split_mode = str(cfg["split"].get("split_mode", "train_val")).strip().lower()

    if split_strategy == "cross_subject":
        raw_subject_ids = data_context.raw_subject_ids
        test_raw_subject_id = int(cfg["split"]["leave_subject_id"])
        test_raw_idx = raw_subject_ids.index(test_raw_subject_id)
        val_raw_subject_id = raw_subject_ids[(test_raw_idx + 1) % len(raw_subject_ids)]
        test_subject_id = data_context.sub_map[test_raw_subject_id]
        val_subject_id = data_context.sub_map[val_raw_subject_id]
        train_trial_uids, val_trial_uids, test_trial_uids = split_trials_cross_subject(
            trials=loaded.trials,
            test_subject_id=test_subject_id,
            val_subject_id=val_subject_id,
        )
        print(
            f"[Split] cross_subject | test_subject={test_raw_subject_id} "
            f"| val_subject={val_raw_subject_id}"
        )
    else:
        train_trial_uids, val_trial_uids, test_trial_uids = split_trials_per_subject_day(
            trials=loaded.trials,
            train_ratio=float(cfg["split"]["train_ratio"]),
            val_ratio=float(cfg["split"].get("val_ratio", 1.0 - float(cfg["split"]["train_ratio"]))),
            test_ratio=float(cfg["split"].get("test_ratio", 0.0)),
            split_mode=split_mode,
            seed=int(cfg["split"]["seed"]),
        )

    train_sample_idx = expand_sample_indices_from_trials(loaded.trials, train_trial_uids)
    val_all_sample_idx = expand_sample_indices_from_trials(loaded.trials, val_trial_uids)
    test_all_sample_idx = expand_sample_indices_from_trials(loaded.trials, test_trial_uids)
    val_sample_idx = val_all_sample_idx
    test_sample_idx = test_all_sample_idx
    val_support_sample_idx = np.asarray([], dtype=np.int64)
    test_support_sample_idx = np.asarray([], dtype=np.int64)
    loso_finetune_cfg = cast(Dict[str, Any], cfg.get("loso_finetune", {}))
    if (
        split_strategy == "cross_subject"
        and bool(cfg["split"].get("is_loso_fold", False))
        and bool(loso_finetune_cfg.get("enabled", False))
    ):
        val_support_sample_idx = select_loso_support_sample_indices(
            loaded=loaded,
            test_sample_idx=val_all_sample_idx,
            samples_per_day=int(loso_finetune_cfg.get("samples_per_day", 2)),
            seed=int(loso_finetune_cfg.get("seed", cfg["split"]["seed"])),
        )
        val_sample_idx = exclude_sample_indices(
            sample_indices=val_all_sample_idx,
            excluded_sample_indices=val_support_sample_idx,
        )
        test_support_sample_idx = select_loso_support_sample_indices(
            loaded=loaded,
            test_sample_idx=test_all_sample_idx,
            samples_per_day=int(loso_finetune_cfg.get("samples_per_day", 2)),
            seed=int(loso_finetune_cfg.get("seed", cfg["split"]["seed"])),
        )
        test_sample_idx = exclude_sample_indices(
            sample_indices=test_all_sample_idx,
            excluded_sample_indices=test_support_sample_idx,
        )

    x_train_val_for_model = loaded.x
    x_test_for_model = loaded.x
    if bool(cfg["data"].get("normalize_by_subject", True)):
        if split_strategy == "cross_subject":
            train_val_stats_sample_idx = np.arange(loaded.x.shape[0], dtype=np.int64)
            test_stats_sample_idx = train_val_stats_sample_idx
        else:
            train_val_stats_sample_idx = train_sample_idx
            test_stats_sample_idx = np.concatenate([train_sample_idx, val_sample_idx])
        x_train_val_for_model = normalize_x_by_subject(
            x=loaded.x,
            sub_id=loaded.sub_id,
            stats_sample_idx=train_val_stats_sample_idx,
        )
        x_test_for_model = normalize_x_by_subject(
            x=loaded.x,
            sub_id=loaded.sub_id,
            stats_sample_idx=test_stats_sample_idx,
        )

    pair_sets: Optional[PairSets] = None
    if build_pairs:
        print('Precomputing pairs...')
        train_y = loaded.y[train_sample_idx]
        train_trial_uid = loaded.trial_uid[train_sample_idx]
        pair_sets = precompute_pairs(
            train_labels=train_y,
            train_trial_uid=train_trial_uid,
            neg_top_ratio=cfg["loss"]["neg_ratio"],
        )
        print('Pairs precomputed')

    train_local_index = np.arange(len(train_sample_idx), dtype=np.int64)
    val_local_index = np.arange(len(val_sample_idx), dtype=np.int64)
    test_local_index = np.arange(len(test_sample_idx), dtype=np.int64)
    val_support_local_index = np.arange(len(train_sample_idx), len(train_sample_idx) + len(val_support_sample_idx), dtype=np.int64)
    test_support_start = len(train_sample_idx) + len(val_all_sample_idx)
    test_support_local_index = np.arange(
        test_support_start,
        test_support_start + len(test_support_sample_idx),
        dtype=np.int64,
    )
    val_pool_sample_idx = np.concatenate([train_sample_idx, val_support_sample_idx])
    test_pool_sample_idx = np.concatenate([train_sample_idx, val_all_sample_idx, test_support_sample_idx])
    val_pool_local_index = np.arange(len(val_pool_sample_idx), dtype=np.int64)
    test_pool_local_index = np.arange(len(test_pool_sample_idx), dtype=np.int64)

    train_ds = EEGDataset(
        x=x_train_val_for_model,
        y=loaded.y,
        sub_id=loaded.sub_id,
        day_id=loaded.day_id,
        trial_uid=loaded.trial_uid,
        sample_indices=train_sample_idx,
        local_index=train_local_index,
    )
    val_ds = EEGDataset(
        x=x_train_val_for_model,
        y=loaded.y,
        sub_id=loaded.sub_id,
        day_id=loaded.day_id,
        trial_uid=loaded.trial_uid,
        sample_indices=val_sample_idx,
        local_index=val_local_index,
    )
    test_ds = EEGDataset(
        x=x_test_for_model,
        y=loaded.y,
        sub_id=loaded.sub_id,
        day_id=loaded.day_id,
        trial_uid=loaded.trial_uid,
        sample_indices=test_sample_idx,
        local_index=test_local_index,
    )
    val_support_ds = EEGDataset(
        x=x_train_val_for_model,
        y=loaded.y,
        sub_id=loaded.sub_id,
        day_id=loaded.day_id,
        trial_uid=loaded.trial_uid,
        sample_indices=val_support_sample_idx,
        local_index=val_support_local_index,
    )
    test_support_ds = EEGDataset(
        x=x_test_for_model,
        y=loaded.y,
        sub_id=loaded.sub_id,
        day_id=loaded.day_id,
        trial_uid=loaded.trial_uid,
        sample_indices=test_support_sample_idx,
        local_index=test_support_local_index,
    )
    val_pool_ds = EEGDataset(
        x=x_train_val_for_model,
        y=loaded.y,
        sub_id=loaded.sub_id,
        day_id=loaded.day_id,
        trial_uid=loaded.trial_uid,
        sample_indices=val_pool_sample_idx,
        local_index=val_pool_local_index,
    )
    test_pool_ds = EEGDataset(
        x=x_test_for_model,
        y=loaded.y,
        sub_id=loaded.sub_id,
        day_id=loaded.day_id,
        trial_uid=loaded.trial_uid,
        sample_indices=test_pool_sample_idx,
        local_index=test_pool_local_index,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=cfg["train"]["pin_memory"],
        drop_last=True,
    )
    train_bank_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=cfg["train"]["pin_memory"],
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["val"]["batch_size"],
        shuffle=False,
        num_workers=cfg["val"]["num_workers"],
        pin_memory=cfg["val"]["pin_memory"],
        drop_last=False,
    )
    test_loader = None
    if len(test_ds) > 0:
        test_loader = DataLoader(
            test_ds,
            batch_size=cfg["val"]["batch_size"],
            shuffle=False,
            num_workers=cfg["val"]["num_workers"],
            pin_memory=cfg["val"]["pin_memory"],
            drop_last=False,
        )
    val_finetune_loaders = None
    test_finetune_loaders = None
    val_support_loader = None
    if len(val_support_ds) > 0:
        val_support_loader = DataLoader(
            val_support_ds,
            batch_size=int(loso_finetune_cfg.get("batch_size", cfg["train"]["batch_size"])),
            shuffle=True,
            num_workers=cfg["train"]["num_workers"],
            pin_memory=cfg["train"]["pin_memory"],
            drop_last=False,
        )
    test_support_loader = None
    if len(test_support_ds) > 0:
        test_support_loader = DataLoader(
            test_support_ds,
            batch_size=int(loso_finetune_cfg.get("batch_size", cfg["train"]["batch_size"])),
            shuffle=True,
            num_workers=cfg["train"]["num_workers"],
            pin_memory=cfg["train"]["pin_memory"],
            drop_last=False,
        )
    val_pool_loader = None
    if len(val_support_ds) > 0:
        val_pool_loader = DataLoader(
            val_pool_ds,
            batch_size=cfg["val"]["batch_size"],
            shuffle=False,
            num_workers=cfg["val"]["num_workers"],
            pin_memory=cfg["val"]["pin_memory"],
            drop_last=False,
        )
    test_pool_loader = None
    if len(test_support_ds) > 0:
        test_pool_loader = DataLoader(
            test_pool_ds,
            batch_size=cfg["val"]["batch_size"],
            shuffle=False,
            num_workers=cfg["val"]["num_workers"],
            pin_memory=cfg["val"]["pin_memory"],
            drop_last=False,
        )

    val_pool_pair_sets = None
    test_pool_pair_sets = None
    if build_pairs and len(val_support_ds) > 0:
        val_pool_pair_sets = precompute_pairs(
            train_labels=loaded.y[val_pool_sample_idx],
            train_trial_uid=loaded.trial_uid[val_pool_sample_idx],
            neg_top_ratio=cfg["loss"]["neg_ratio"],
        )
    if build_pairs and len(test_support_ds) > 0:
        test_pool_pair_sets = precompute_pairs(
            train_labels=loaded.y[test_pool_sample_idx],
            train_trial_uid=loaded.trial_uid[test_pool_sample_idx],
            neg_top_ratio=cfg["loss"]["neg_ratio"],
        )

    if val_support_loader is not None:
        val_finetune_loaders = FinetuneLoaders(
            support_loader=val_support_loader,
            query_loader=val_loader,
            contrast_pool_loader=val_pool_loader,
            pair_sets=val_pool_pair_sets,
            pool_size=len(val_pool_ds),
        )
    if test_support_loader is not None and test_loader is not None:
        test_finetune_loaders = FinetuneLoaders(
            support_loader=test_support_loader,
            query_loader=test_loader,
            contrast_pool_loader=test_pool_loader,
            pair_sets=test_pool_pair_sets,
            pool_size=len(test_pool_ds),
        )

    print(
        f"[Split] samples | train={len(train_ds)} | val={len(val_ds)} "
        f"| val_support={len(val_support_ds)} | test_support={len(test_support_ds)} | test={len(test_ds)}"
    )

    return (
        train_loader,
        train_bank_loader,
        val_loader,
        test_support_loader,
        test_loader,
        pair_sets,
        val_finetune_loaders,
        test_finetune_loaders,
    )
