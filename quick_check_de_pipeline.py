import os
import numpy as np
import matplotlib.pyplot as plt
import mne

from ext_de import load_preprocessed_data

OUTPUT_DIR = r"C:\Users\Wangst\Desktop"


def _raise_on_nonfinite_or_nonpositive_var(var, *, rank, band):
    nonfinite_idx = np.argwhere(~np.isfinite(var))
    if nonfinite_idx.size > 0:
        raise ValueError(
            "Non-finite variance detected before DE log transform: "
            f"rank={rank}, band={band}, positions={nonfinite_idx[:8].tolist()}, total={nonfinite_idx.shape[0]}"
        )
    nonpositive_idx = np.argwhere(var <= 0.0)
    if nonpositive_idx.size > 0:
        values = var[nonpositive_idx[:, 0], nonpositive_idx[:, 1]][:8].tolist()
        raise ValueError(
            "Non-positive variance detected before DE log transform: "
            f"rank={rank}, band={band}, positions={nonpositive_idx[:8].tolist()}, "
            f"values={values}, total={nonpositive_idx.shape[0]}"
        )


def _raise_on_invalid_day_std(day_std, *, day):
    invalid_idx = np.argwhere((~np.isfinite(day_std)) | (day_std <= 0.0))
    if invalid_idx.size > 0:
        values = day_std[invalid_idx[:, 0], invalid_idx[:, 1]][:8].tolist()
        raise ValueError(
            "Invalid std detected before day-wise z-score normalization: "
            f"day={day}, positions={invalid_idx[:8].tolist()}, values={values}, total={invalid_idx.shape[0]}"
        )

def compute_de(data, n_samples_per_rank, fs, freqs):
    n_samples, n_chans, sfreqs = data.shape
    de_data = np.zeros((n_samples, n_chans, len(freqs)), dtype=np.float32)
    n_samples_per_rank_cum = np.concatenate((np.array([0]), np.cumsum(n_samples_per_rank)))

    for idx, band in enumerate(freqs):
        for rank in range(len(n_samples_per_rank)):
            rank_start = n_samples_per_rank_cum[rank]
            rank_end = n_samples_per_rank_cum[rank + 1]
            data_onerank = data[rank_start:rank_end]
            data_onerank = data_onerank.transpose(1, 0, 2)
            data_onerank = data_onerank.reshape(data_onerank.shape[0], -1)
            data_rank_filt = mne.filter.filter_data(
                data_onerank,
                sfreq=sfreqs,
                l_freq=band[0],
                h_freq=band[1],
                verbose=False
            )
            data_rank_filt = data_rank_filt.reshape(n_chans, -1, sfreqs)
            var = np.var(data_rank_filt, axis=2)
            _raise_on_nonfinite_or_nonpositive_var(var, rank=rank, band=band)
            de_one_trial = (0.5 * np.log(2 * np.pi * np.exp(1) * var)).T
            de_data[rank_start:rank_end, :, idx] = de_one_trial

    return de_data


def zscore_by_day(fea, n_samples_per_day):
    out = fea.copy()
    n_samples_per_day_cum = np.concatenate((np.array([0]), np.cumsum(n_samples_per_day)))
    for day in range(len(n_samples_per_day)):
        s = n_samples_per_day_cum[day]
        e = n_samples_per_day_cum[day + 1]
        day_slice = out[s:e]
        day_mean = np.mean(day_slice, axis=0, keepdims=True)
        day_std = np.std(day_slice, axis=0, keepdims=True)
        _raise_on_invalid_day_std(day_std, day=day)
        out[s:e] = (day_slice - day_mean) / day_std
    return out


def smooth_de_by_rank(de_data, labels, n_samples_per_rank, win_len=10, step_len=5):
    n_samples_per_rank_cum = np.concatenate((np.array([0]), np.cumsum(n_samples_per_rank)))
    de_smooth = []
    label_smooth = []
    n_samples_per_rank_smooth = []

    for rank in range(len(n_samples_per_rank)):
        rank_start = n_samples_per_rank_cum[rank]
        rank_end = n_samples_per_rank_cum[rank + 1]
        rank_fea = de_data[rank_start:rank_end]
        rank_label = labels[rank]

        cur_rank_cnt = 0
        for s in range(0, rank_fea.shape[0] - win_len + 1, step_len):
            e = s + win_len
            de_smooth.append(np.mean(rank_fea[s:e], axis=0))
            label_smooth.append(rank_label)
            cur_rank_cnt += 1

        n_samples_per_rank_smooth.append(cur_rank_cnt)

    return (
        np.asarray(de_smooth, dtype=np.float32),
        np.asarray(label_smooth, dtype=np.float32),
        np.asarray(n_samples_per_rank_smooth, dtype=np.int32),
    )


def plot_pair_heatmap(before_mat, after_mat, title_left, title_right, save_path):
    vmin = min(before_mat.min(), after_mat.min())
    vmax = max(before_mat.max(), after_mat.max())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    im0 = axes[0].imshow(before_mat, aspect='auto', cmap='viridis', vmin=vmin, vmax=vmax)
    axes[0].set_title(title_left)
    axes[0].set_xlabel('特征维')
    axes[0].set_ylabel('样本序号')

    im1 = axes[1].imshow(after_mat, aspect='auto', cmap='viridis', vmin=vmin, vmax=vmax)
    axes[1].set_title(title_right)
    axes[1].set_xlabel('特征维')
    axes[1].set_ylabel('样本序号')

    fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.85)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def main():
    sub_idx = 1
    fs = 125
    freqs = [[1, 4], [4, 8], [8, 14], [14, 30], [30, 47]]

    fig_dir = os.path.join(OUTPUT_DIR, 'quick_check_figs')
    os.makedirs(fig_dir, exist_ok=True)

    print('======== 节点1+2：t=2 秒快速检查 ========')
    data2, labels2, n_samples_per_day2, n_samples_per_rank2 = load_preprocessed_data(
        subject_id=sub_idx,
        fs=fs,
        timeLen=1,
        timeStep=1,
        t=2
    )
    expected_n_samples = int((2 - 1) / 1) + 1
    print('理论每个label切片数:', expected_n_samples)
    print('n_samples_per_rank前10项:', n_samples_per_rank2[:10])
    print('data2 shape:', data2.shape)
    print('labels2 shape:', labels2.shape)

    de2 = compute_de(data2, n_samples_per_rank2, fs=fs, freqs=freqs)
    print('de2 shape (每秒DE):', de2.shape)

    print('\n======== 节点3+4：t=120 秒可视化检查 ========')
    data120, labels120, n_samples_per_day120, n_samples_per_rank120 = load_preprocessed_data(
        subject_id=sub_idx,
        fs=fs,
        timeLen=1,
        timeStep=1,
        t=120
    )

    de120 = compute_de(data120, n_samples_per_rank120, fs=fs, freqs=freqs)
    n_samples, n_chans, n_bands = de120.shape

    fea_before_norm = de120.reshape(n_samples, -1)
    fea_after_norm = zscore_by_day(fea_before_norm, n_samples_per_day120)
    de_after_norm = fea_after_norm.reshape(n_samples, n_chans, n_bands)

    trial_idx = 0
    rank_cum = np.concatenate((np.array([0]), np.cumsum(n_samples_per_rank120)))
    rs, re = rank_cum[trial_idx], rank_cum[trial_idx + 1]

    trial_before_norm = fea_before_norm[rs:re]
    trial_after_norm = fea_after_norm[rs:re]

    norm_fig = os.path.join(fig_dir, f'sub_{sub_idx}_trial_{trial_idx}_norm_before_after.png')
    plot_pair_heatmap(
        trial_before_norm,
        trial_after_norm,
        title_left='归一化前（同一label全部样本）',
        title_right='归一化后（同一label全部样本）',
        save_path=norm_fig,
    )
    print('已保存:', norm_fig)

    de_smooth, label_smooth, n_samples_per_rank_smooth = smooth_de_by_rank(
        de_after_norm,
        labels120,
        n_samples_per_rank120,
        win_len=10,
        step_len=5,
    )

    smooth_cum = np.concatenate((np.array([0]), np.cumsum(n_samples_per_rank_smooth)))
    ss, se = smooth_cum[trial_idx], smooth_cum[trial_idx + 1]

    trial_before_smooth = de_after_norm[rs:re].reshape(re - rs, -1)
    trial_after_smooth = de_smooth[ss:se].reshape(se - ss, -1)

    smooth_fig = os.path.join(fig_dir, f'sub_{sub_idx}_trial_{trial_idx}_smooth_before_after.png')
    plot_pair_heatmap(
        trial_before_smooth,
        trial_after_smooth,
        title_left='平滑前（同一label全部样本）',
        title_right='平滑后（同一label全部样本）',
        save_path=smooth_fig,
    )
    print('已保存:', smooth_fig)

    print('平滑前样本数:', trial_before_smooth.shape[0])
    print('平滑后样本数:', trial_after_smooth.shape[0])
    print('label_smooth shape:', label_smooth.shape)


if __name__ == '__main__':
    main()
