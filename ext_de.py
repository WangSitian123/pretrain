import numpy as np
import os
import pandas as pd
from datetime import datetime
import mne
import h5py

DEVICE = "local"  # local / cuda

if DEVICE == "local":
    DATA_ROOT = r"\\10.16.57.94\dataset1\sitian"
    OUTPUT_DIR = r"\\10.16.57.94\dataset1\sitian\EEG_data\Data_processed"
else:
    DATA_ROOT = "/mnt/dataset1/sitian"
    OUTPUT_DIR = "/mnt/dataset1/sitian/EEG_data/Data_processed"


def _format_index_preview(indices: np.ndarray, max_items: int = 8) -> str:
    if indices.size == 0:
        return "[]"
    preview = indices[:max_items].tolist()
    suffix = "" if indices.shape[0] <= max_items else f" ... total={indices.shape[0]}"
    return f"{preview}{suffix}"


def _raise_on_nonfinite_or_nonpositive_var(var: np.ndarray, *, rank: int, band: list[int]) -> None:
    nonfinite_idx = np.argwhere(~np.isfinite(var))
    if nonfinite_idx.size > 0:
        raise ValueError(
            "Non-finite variance detected before DE log transform: "
            f"rank={rank}, band={band}, positions={_format_index_preview(nonfinite_idx)}"
        )

    nonpositive_idx = np.argwhere(var <= 0.0)
    if nonpositive_idx.size > 0:
        preview = nonpositive_idx[:8].tolist()
        values = var[nonpositive_idx[:, 0], nonpositive_idx[:, 1]][:8].tolist()
        raise ValueError(
            "Non-positive variance detected before DE log transform: "
            f"rank={rank}, band={band}, positions={preview}, values={values}, "
            f"total={nonpositive_idx.shape[0]}"
        )


def _raise_on_invalid_day_std(day_std: np.ndarray, *, day: int) -> None:
    invalid_idx = np.argwhere((~np.isfinite(day_std)) | (day_std <= 0.0))
    if invalid_idx.size > 0:
        preview = invalid_idx[:8].tolist()
        values = day_std[invalid_idx[:, 0], invalid_idx[:, 1]][:8].tolist()
        raise ValueError(
            "Invalid std detected before day-wise z-score normalization: "
            f"day={day}, positions={preview}, values={values}, total={invalid_idx.shape[0]}"
        )


def has_uniform_block(data, block_len, atol=1e-6):
    """
    检查是否存在长度达到 block_len 的连续采样点，
    其每个采样点所有通道数值都一致。
    """
    if data is None or data.size == 0:
        return False
    if data.ndim != 2:
        return False
    channel_span = np.max(data, axis=0) - np.min(data, axis=0)
    flat_mask = channel_span < atol
    if block_len <= 1:
        return np.any(flat_mask)
    count = 0
    for flag in flat_mask:
        if flag:
            count += 1
            if count >= block_len:
                return True
        else:
            count = 0
    return False


def remove_uniform_block(data, atol=1e-6):
    channel_span = np.max(data, axis=0) - np.min(data, axis=0)
    flat_mask = channel_span < atol
    return data[:, ~flat_mask]


def load_preprocessed_data(subject_id, fs, timeLen=1, timeStep=1, t=120):
    # t: we only use 120s data before each ranking
    # data: [day_num*day_rank_num*n_samples (t/timeLen), n_channs, fs*timeLen2]
    # labels: [day_num*day_rank_num, label_dim]
    # [Day1_rank1_sample1, Day1_rank1_sample2, ..., Day1_rank2_sample1, ...]
    # Day1_rank1_sample1: (n_channs, fs*timeLen) / (n_dims,)

    # 读取该被试所有实验文件夹名
    datadir = os.path.join(DATA_ROOT, "EEG_data", "Data_processed", f"sub{subject_id}")
    all_folders = sorted(os.listdir(datadir)) # 返回文件夹名列表
    datanames = [folder for folder in all_folders if folder.startswith('2025') 
                    and os.path.isdir(os.path.join(datadir, folder))] # 以2025开头的文件夹均被读取

    # 初始化
    data, labels, sample_num_each_day = [], [], []
    n_samples_per_rank = []
    points_len = int(timeLen*fs)
    points_step = int(timeStep*fs)

    # 读取评分数据
    ranking_file = os.path.join(DATA_ROOT, "RankingData", f"sub{subject_id}", f"sub{subject_id}.xlsx")
    df = pd.read_excel(ranking_file, usecols='B,G:Q') # 时间，10种情绪+疲劳
    df.columns = df.columns.str.strip() # 清理列名中的多余空格
    df["StartTime"] = pd.to_datetime(df["StartTime"], errors='coerce')
    df["Date"] = df["StartTime"].dt.date

    for dataname in datanames:
        print(f"Processing {dataname}...")
        eeg_start_time = datetime.strptime(dataname[:14], "%Y%m%d%H%M%S")
        df_now = df[df["Date"] == eeg_start_time.date()].copy()
        df_now["TimeDiff"] = (df_now["StartTime"] - eeg_start_time).dt.total_seconds()

        timediff = np.array(df_now['TimeDiff'])
        seg = np.floor(timediff / (5*60)).astype(int) * 5
        t_sec = (timediff - seg*60).astype(int)

        day_data = []
        day_labels = []

        # 提取评分前t秒数据 + 切割  
        for i in range(len(seg)):
            scores = df_now.iloc[i, 1:12].values # 10种情绪+疲劳

            data_path = os.path.join(datadir, dataname, 'Preprocess', f'{seg[i]}_min_preprocessed.npy')
            if not os.path.exists(data_path):
                print(f"Missing data for {dataname} at {seg[i]} min")
                continue

            use_data = np.load(data_path)

            if t > t_sec[i]:
                pre_data_path = os.path.join(datadir, dataname, 'Preprocess', f'{seg[i]-5}_min_preprocessed.npy')
                if os.path.exists(pre_data_path):
                    pre_data = np.load(pre_data_path)
                    t_data = np.concatenate([pre_data[:, -fs*(t-t_sec[i]):], use_data[:, :fs*t_sec[i]]], axis=-1)
                else:
                    print(f"Missing previous segment {seg[i]-5} for {dataname}")
                    continue
            else:
                start_idx = int(fs * (t_sec[i] - t))
                end_idx = int(fs * t_sec[i])
                if end_idx > use_data.shape[1]:
                    print(f"Insufficient data for {dataname} in {seg[i]} min at {t_sec[i]} sec")
                    continue
                t_data = use_data[:, start_idx:end_idx]
                thr = 30 * np.median(np.abs(t_data))
                t_data = (t_data - np.mean(t_data[np.abs(t_data) < thr])) / np.std(t_data[np.abs(t_data) < thr])

            required_points = int(fs * t)
            if t_data.shape[1] < required_points:
                print(f"Skip rating {i} in {dataname}: insufficient {t} s data ({t_data.shape[1]} pts).")
                continue

            flat_block_len = fs
            if has_uniform_block(t_data, block_len=flat_block_len):
                print(f"Rating {i} in {dataname}: found consecutive flat samples, removing flat block.")
                t_data = remove_uniform_block(t_data)

            trial_n_samples = int((t_data.shape[1] - points_len) / points_step) + 1 if t_data.shape[1] >= points_len else 0
            if trial_n_samples == 0:
                continue

            day_labels.append(scores.astype(np.float32))
            n_samples_per_rank.append(trial_n_samples)

            for j in range(trial_n_samples):
                start = j * points_step
                end = start + points_len
                if end <= t_data.shape[1]:
                    day_data.append(t_data[:, start:end])

        if day_data:
            print('day_data.shape', np.array(day_data).shape)

        if day_labels:
            print('day_labels shape:', np.array(day_labels).shape)
        sample_num_each_day.append(len(day_data))
        print('sample_num_each_day:', sample_num_each_day)

        data.extend(day_data)
        labels.extend(day_labels)
        
    print('data loaded')
    
    return np.array(data), np.array(labels), sample_num_each_day, np.array(n_samples_per_rank)


def ext_de(sub_idx):
    data, onesub_label, n_samples_per_day, n_samples_per_rank = load_preprocessed_data(sub_idx, fs=125)
    # -> data shape: [rank_num*n_samples(一个标签的数据分成多少段), n_chans, timeLen*fs]

    # 每秒提一次 DE
    n_samples, n_chans, sfreqs = data.shape
    freqs = [[1,4], [4,8], [8,14], [14,30], [30,47]]
    de_data = np.zeros((n_samples, n_chans, len(freqs)))
    n_samples_per_rank_cum = np.concatenate((np.array([0]), np.cumsum(n_samples_per_rank)))
    # print('data: nan:', np.isnan(data).sum(), 'inf:', np.isinf(data).sum(), '0:',(data == 0).sum())
    for idx, band in enumerate(freqs):
        for rank in range(len(n_samples_per_rank)):
            data_onerank = data[n_samples_per_rank_cum[rank]:n_samples_per_rank_cum[rank+1]]
            data_onerank = data_onerank.transpose(1,0,2)
            data_onerank = data_onerank.reshape(data_onerank.shape[0],-1)
            # print('data_onerank: nan:', np.isnan(data_onerank).sum(), 'inf:', np.isinf(data_onerank).sum(), '0:',(data_onerank == 0).sum())
            data_rank_filt = mne.filter.filter_data(data_onerank, sfreqs, l_freq=band[0], h_freq=band[1], verbose=False)
            data_rank_filt = data_rank_filt.reshape(n_chans, -1, sfreqs)
            # print('data_rank_filt: nan:', np.isnan(data_rank_filt).sum(), 'inf:', np.isinf(data_rank_filt).sum(), '0:',(data_rank_filt == 0).sum())
            var = np.var(data_rank_filt, 2)
            _raise_on_nonfinite_or_nonpositive_var(var, rank=rank, band=band)
            de_onevid = 0.5*np.log(2*np.pi*np.exp(1)*var).T
            de_data[n_samples_per_rank_cum[rank]:n_samples_per_rank_cum[rank+1], :, idx] = de_onevid
    fea = de_data.reshape(n_samples, -1)

    # 每一天为单位归一化（z-score）
    n_samples_per_day_cum = np.concatenate((np.array([0]), np.cumsum(n_samples_per_day)))
    for day in range(len(n_samples_per_day)):
        day_slice = fea[n_samples_per_day_cum[day]:n_samples_per_day_cum[day+1]]
        day_mean = np.mean(day_slice, axis=0, keepdims=True)
        day_std = np.std(day_slice, axis=0, keepdims=True)
        _raise_on_invalid_day_std(day_std, day=day)
        fea[n_samples_per_day_cum[day]:n_samples_per_day_cum[day+1]] = (day_slice - day_mean) / day_std
        # fea: [ranking_num*n_samples, feature_dim]

    de_data = fea.reshape(n_samples, n_chans, len(freqs))

    # 归一化后做NaN/Inf检查
    if np.isinf(fea).any():
        print("There are inf values in the DE")
    else:
        print('no inf')
    if np.isnan(fea).any():
        print("There are nan values in the DE")
    else:
        print('no nan')
        
    # DE 做平滑
    win_len = 10   # 10 秒
    step_len = 5   # 5 秒

    de_smooth = []
    label_smooth = []
    n_samples_per_rank_smooth = []
    trial_day_ids = []

    for rank in range(len(n_samples_per_rank)):
        rank_start = n_samples_per_rank_cum[rank]
        rank_end = n_samples_per_rank_cum[rank + 1]
        rank_fea = de_data[rank_start:rank_end]
        rank_label = onesub_label[rank]

        day_id = np.searchsorted(n_samples_per_day_cum[1:], rank_start, side='right')
        trial_day_ids.append(day_id)

        cur_rank_cnt = 0
        for s in range(0, rank_fea.shape[0] - win_len + 1, step_len):
            e = s + win_len
            de_smooth.append(np.mean(rank_fea[s:e], axis=0))
            label_smooth.append(rank_label)
            cur_rank_cnt += 1

        n_samples_per_rank_smooth.append(cur_rank_cnt)

    de_smooth = np.asarray(de_smooth, dtype=np.float32)
    onesub_label = np.asarray(label_smooth, dtype=np.float32)
    n_samples_per_rank = np.asarray(n_samples_per_rank_smooth, dtype=np.int32)
    
    # 保存特征 (h5)
    out_path = os.path.join(OUTPUT_DIR, f"sub_{sub_idx}_de.h5")
    with h5py.File(out_path, 'w') as f:
        sample_ptr = 0
        for trial_idx in range(len(n_samples_per_rank)):
            trial_grp = f.create_group(f"trial{trial_idx}")
            for sample_idx in range(n_samples_per_rank[trial_idx]):
                sample_grp = trial_grp.create_group(f"sample{sample_idx}")
                dset = sample_grp.create_dataset('de', data=de_smooth[sample_ptr], dtype=np.float32)
                dset.attrs['label'] = onesub_label[sample_ptr]
                dset.attrs['sub_id'] = sub_idx
                dset.attrs['day_id'] = trial_day_ids[trial_idx]
                sample_ptr += 1

    print(f"Saved: {out_path}")
    

if __name__ == '__main__':
    sub_list = [9] # 循环跑多被试
    for sub_idx in sub_list:
        print(f'Processing sub{sub_idx}......')
        ext_de(sub_idx)
