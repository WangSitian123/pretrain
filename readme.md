# 数据结构

H5 文件按如下结构读取：

```text
sub_1.h5
  trial0
    sample0
      de: shape=(C, freq_band)
        attrs:
          label: shape=(11,)
          sub_id: 原始被试 ID
          day_id: 原始天 ID
    sample1
      de
    ...
  trial1
    ...
```

程序会按 `trial* / sample*` 的数字后缀顺序读取数据。`sub_id` 和 `day_id` 会先读取原始属性值，再在程序内部映射成从 0 开始的连续 ID。

# 配置文件说明

下面说明 `configs/subject_day_contrastive.yaml` 中的配置项，顺序与配置文件保持一致。

## data

- `data.h5_dir`：H5 数据根目录。
- `data.h5_glob`：H5 文件匹配模式，例如 `sub_*_de.h5`。
- `data.normalize_by_subject`：是否在数据进入模型前做被试内 z-score 归一化。`within_subject` 策略下，训练集和验证集使用该被试训练样本计算归一化统计量，测试集使用该被试训练样本和验证样本共同计算归一化统计量。`cross_subject` 策略下，验证/测试被试不在训练集中，因此沿用当前实现，使用各自被试的全部样本计算归一化统计量，这属于 transductive normalization。

## split

- `split.strategy`：数据划分策略。
  - `within_subject`：不跨被试划分。每个 `(subject, day)` 组内按 trial 随机划分，保证同一个 trial 的 sample 不会跨训练、验证、测试集合。
  - `cross_subject`：跨被试划分。当前 `leave_subject_id` 对应的被试作为测试集；原始被试序列中的后一个被试作为验证集；其余被试作为训练集。若最后一个被试作为测试集，则验证集回到第一个被试。
- `split.split_mode`：集合数量。
  - `train_val`：只划分训练集和验证集，比例由 `train_ratio:val_ratio` 的相对比例决定。
  - `train_val_test`：划分训练集、验证集和测试集。`within_subject` 下每个 `(subject, day)` 组会优先保证 train/val/test 各至少 1 个 trial，剩余 trial 分给 train；因此小 trial 组不会严格保持 `train_ratio:val_ratio:test_ratio`。默认 `0.6:0.2:0.2`。
- `split.train_ratio`：训练集比例。`within_subject` 中作用于每个 `(subject, day)` 组内的 trial；`train_val` 模式下与 `val_ratio` 共同决定相对比例。
- `split.val_ratio`：验证集比例。`within_subject` 中作用于每个 `(subject, day)` 组内的 trial；`train_val_test` 模式下默认是 0.2。
- `split.test_ratio`：测试集比例。只在 `within_subject + train_val_test` 中用于 trial 划分；默认是 0.2。
- `split.seed`：trial 划分和可视化抽样使用的随机种子。
- `split.leave_subject_ids`：`train_loso.py` 要运行的跨被试 fold。
  - `"all"`：自动读取 H5 中所有原始被试 ID，并逐个运行全部 fold。
  - `[3]`：只运行原始被试 3 作为测试集的 fold。
  - `[1, 3, 7]`：只运行这些原始被试作为测试集的 fold。

跨被试示例：如果原始被试序列是 `[1, 2, ..., 11]`，测试集为 `sub11` 时，验证集为 `sub1`，训练集为剩余 9 位被试。这个逻辑基于实际读取到的被试列表循环计算，不写死总被试数。

## model

- `model.d_model`：主干 token 表示维度。
- `model.condition_dim`：被试和天条件 embedding 维度，之后投影到 `d_model`。
- `model.projection_hidden`：对比学习投影头隐藏层维度。
- `model.D_z`：对比学习 embedding `z` 的维度。
- `model.dropout`：注意力层、投影头和回归头中的 dropout 概率。
- `model.regression_hidden`：回归头隐藏层维度。
- `model.regression_out_dim`：回归输出维度，当前为 11 个情绪评分维度。
- `model.condition_q_mode`：encoder 中 subject/day Q 的生成方式。
  - `subject_day_specific`：subject 层使用当前样本的 `subject_embed(sub_id)`，day 层使用当前样本的 `day_embed(day_id)`。
  - `shared_subject_day`：所有样本共享一个 subject Q 和一个 day Q，Q 不随具体 `sub_id` 或 `day_id` 变化。
  - `token_self`：Q、K、V 都由当前层输入 tokens 计算，不使用 subject/day embedding 作为 Q。
- `model.use_spatial_projection`：是否启用输入端空域通道投影。`true` 时先经过 `SpatialChannelProjection`，`false` 时跳过该层并直接进行 token 投影。
- `model.use_subject_stratified_norm`：是否启用模型内部被试级 stratified normalization。开启时，验证集和测试集都会经过同一条 `model.forward()` 路径，在 encoder 输出的 `backbone_tokens` 后、以及对比学习分支的 `contrastive_tokens` 后按当前 batch 中的 `sub_id` 分组归一化。它不是对 `y_hat` 做输出反归一化，统计量来自当前 batch。

## loss

- `loss.use_contrastive`：是否启用对比学习损失。`true` 表示总损失为 `contrastive_loss + reg_weight * reg_loss`；`false` 表示只使用回归 MSE。
- `loss.tau`：监督对比损失温度系数。
- `loss.neg_ratio`：hard negative 比例，实际数量为 `ceil(valid_count * neg_ratio)`。
- `loss.reg_type`：回归损失类型，当前支持 `"mse"`。
- `loss.reg_weight`：回归损失权重。

## loso_finetune

- `loso_finetune.enabled`：是否在 `train_loso.py` 的每个 fold 中启用新被试 support 微调。启用时，训练结束后先加载该 fold 的 `best_epoch.pt`，再使用留出被试的 support 样本微调，最后在剩余留出被试样本上输出测试指标。
- `loso_finetune.samples_per_day`：每个留出被试 day 选取的 support 样本数。样本来自不同评分事件，即不同 `trial_uid`；label 向量数值可以完全相同。
- `loso_finetune.epochs`：support 微调轮数。
- `loso_finetune.lr`：support 微调阶段 `AdamW` 学习率。
- `loso_finetune.weight_decay`：support 微调阶段 `AdamW` 权重衰减。
- `loso_finetune.batch_size`：support 微调阶段 DataLoader 的 batch 大小。
- `loso_finetune.seed`：support 样本选择使用的随机种子。

support 样本不参与最终测试指标。微调阶段固定只使用回归损失，不使用 contrastive memory bank；即使 `loss.use_contrastive: true`，support 微调也不会启用对比学习损失。

## train

- `train.device`：训练设备，例如 `cuda:0`、`cuda:2` 或 `cpu`。
- `train.batch_size`：训练 batch 大小。
- `train.num_workers`：训练 DataLoader 工作进程数。
- `train.pin_memory`：训练 DataLoader 是否启用 pin memory。
- `train.lr`：`AdamW` 学习率。
- `train.weight_decay`：`AdamW` 权重衰减。
- `train.epochs`：训练轮数。
- `train.ckpt_save_interval`：普通 checkpoint 保存间隔，按 epoch 计。
- `train.mode`：运行模式，支持 `train` 和 `eval`。
- `train.ckpt_dir`：checkpoint 目录。`train` 模式写入该目录，`eval` 模式从该目录读取 `.pt` 文件。训练过程中还会保存 `best_epoch.pt`。

## val

- `val.best_metric`：选择 best epoch 的验证集回归指标，支持：
  - `avg_r`：平均 Pearson 相关系数，越大越好。
  - `mae`：平均绝对误差，越小越好。
  - `rmse`：均方根误差，越小越好。
- `val.r_aggregation`：`within_subject` 不跨被试训练中 Pearson r 的聚合方式；`cross_subject` 和 `train_loso.py` 会保持 `pooled` 合并计算。
  - `pooled`：当前默认方式，所有被试样本合在一起，先逐维计算 Pearson r，再对维度平均得到 `avg_r`。
  - `per_subject_mean`：每个被试内部先逐维计算 Pearson r，再对被试做不加权平均；维度的平均方式保持不变，`avg_r` 仍然是最终逐维 r 的平均。
- `val.batch_size`：验证和测试 DataLoader 的 batch 大小。
- `val.num_workers`：验证和测试 DataLoader 工作进程数。
- `val.pin_memory`：验证和测试 DataLoader 是否启用 pin memory。

## visualization

- `visualization.cache_dir`：可视化缓存目录。metric history 和热力图距离缓存都基于该目录生成默认缓存路径。

## visualization.heatmap

- `visualization.heatmap.enabled`：是否绘制热力图。
- `visualization.heatmap.save_interval`：热力图保存间隔，按 epoch 计；最后一个 epoch 也会保存。
- `visualization.heatmap.mark_subjects`：是否在热力图左侧绘制被试色条。
- `visualization.heatmap.subject_bar_palette`：被试色条调色板。
- `visualization.heatmap.subject_bar_thickness`：被试色条宽度。
- `visualization.heatmap.subject_bar_pad`：被试色条与主图之间的间距。
- `visualization.heatmap.output_dir`：热力图输出目录。
- `visualization.heatmap.max_samples`：绘制热力图时最多使用的样本数。
- `visualization.heatmap.sampling`：热力图抽样方式，支持 `stratified_by_trial` 和 `random`。
- `visualization.heatmap.use_cache`：是否优先读取已有热力图距离缓存。
- `visualization.heatmap.cache_file`：手动指定热力图距离缓存文件；为空时使用默认命名。
- `visualization.heatmap.cmap`：热力图 colormap。
- `visualization.heatmap.dpi`：热力图输出分辨率。

## visualization.metric_curve

- `visualization.metric_curve.enabled`：是否绘制指标曲线。
- `visualization.metric_curve.output_dir`：指标曲线输出目录。
- `visualization.metric_curve.use_cache`：是否优先从 metric history 缓存读取后绘图。
- `visualization.metric_curve.dpi`：指标曲线输出分辨率。
- `visualization.metric_curve.plot_avg_regression_curve`：是否绘制平均回归指标曲线。
- `visualization.metric_curve.plot_per_dim_regression_curve`：是否绘制分维度回归指标曲线。

# 运行脚本

- `python train.py`：使用当前配置运行普通训练或评估。普通不跨被试划分由 `split.strategy: "within_subject"` 控制。
- `python train_loso.py`：使用当前配置运行跨被试训练，不接收命令行参数。运行全部被试还是单个/多个被试，由 `split.leave_subject_ids` 控制。

使用 `train_loso.py` 时，每个 fold 会在内存中复用同一份基础配置，并给输出目录追加短后缀：

- `train.ckpt_dir`：`<原目录>_le_subX`
- `visualization.cache_dir`：`<原目录>_le_subX`
- `visualization.heatmap.output_dir`：`<原目录>_le_subX`
- `visualization.metric_curve.output_dir`：`<原目录>_le_subX`

其中 `X` 是 H5 属性中保存的原始被试 ID。

# 输出结果

- 每个 epoch 会输出训练损失和验证指标。
- 按 `val.best_metric` 选择出的最佳 epoch 会保存为 `best_epoch.pt`。
- `train_val_test` 或 `cross_subject` 有测试集时，训练结束后会加载 `best_epoch.pt` 在测试集上输出回归指标和测试集 top1/top5。
- 最终测试结果会写入 metric history JSON，包含 `best_epoch`、`best_metric_name`、`best_metric_value` 和 `test_*` 字段。

# 常见配置建议

- 显存不足时，优先降低 `train.batch_size`，其次降低 `model.d_model` 或 `model.D_z`。
- 数据较少时，可以适当降低 `loss.neg_ratio`。
- 需要更密集的热力图记录时，可以调小 `visualization.heatmap.save_interval`。
- 每个被试有 80-90 个 trial 时，`within_subject` 的 6:2:2 划分通常能为每个被试保留足够的训练样本估计输入归一化统计量。当前归一化是按被试汇总，不是按天单独估计。

# 按 ckpt_dir 名称自动配置并训练

运行 `python run_by_ckpt_name.py` 会读取 `configs/subject_day_contrastive.yaml` 中的 `train.ckpt_dir`，只取该路径的最后一级名称作为匹配字段来源。脚本会先按名称修改配置并保存回同一个 YAML 文件，然后在当前 terminal 或 tmux pane 中继续运行训练脚本。

匹配规则如下：

- 名称包含 `csub` 时，设置 `split.strategy: "cross_subject"` 并运行 `train_loso.py`；否则设置 `split.strategy: "within_subject"` 并运行 `train.py`。
- 名称包含 `wo_norm` 时，设置 `data.normalize_by_subject: false` 和 `model.use_subject_stratified_norm: false`；不包含 `wo_norm` 但包含 `norm` 时，这两项设置为 `true`。
- 名称包含 `wo_contr` 时，设置 `loss.use_contrastive: false`；否则设置为 `true`。
- 名称包含 `wo_proj` 时，设置 `model.use_spatial_projection: false`；否则设置为 `true`。
- 名称包含 `shared_emb` 时，设置 `model.condition_q_mode: "shared_subject_day"`；名称包含 `universal_QKV` 时，设置为 `"token_self"`；两者都没有时，设置为 `"subject_day_specific"`。
- 名称包含 `persub_mean` 时，设置 `val.r_aggregation: "per_subject_mean"`；否则设置为 `"pooled"`。

未列出的配置项保持读取时的值不变。字段匹配只针对 `ckpt_dir` 的最后一级名称，且大小写敏感；`wo_norm` 优先于 `norm`。
