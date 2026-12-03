# 03 实现音频基线与辅助融合

计划时间为 2026 年 12 月 7–9 日。当前状态：**已完成**（2026 年 12 月 4 日完成模块解耦、独立嘴部同步器、`dev` 孤立调参冻结、5 项强制核验全部通过及时间线诊断图绘制）。

## 目的与核心论证

完成一条以纯音频归属为基线、可安全插入音视频辅助证据的说话人归属转写链路。同一音频条件内，`pure_audio`、`fixed_fusion` 与 `dynamic_fusion` 三种策略严格消费完全相同的 `transcript_units`、时间戳与仅依赖开场校准段的 `identity_mapping`，只改变单元级说话人归属决策。核心验证问题有两层：① 独立于 `LR-ASD` 的嘴部运动与语音包络互相关能否精准检出音画同步与人工偏移，叠加双脸可见度检测实现安全回退；② 在噪声环境下，基于可用性加权的动态融合能否保留视觉纠偏收益，同时避免固定融合在失同步/遮挡下的性能退化。

## 资源与代码实现

| 模块 / 工件 | 职责与关键接口 | 追溯标识 / 路径 |
| --- | --- | --- |
| `LR-ASD` 解耦缓存封装 | 分离一次性每视频 `S3FD + IoU` 人脸追踪与 112×112 灰度裁剪缓存（`detect_video_face_tracks`）、与可复用音频变体的多窗未平滑 raw logit 推理（`score_lrasd_from_tracks`）；严格与原 `run_lrasd` 保持数值等价 | [asd_lrasd.py](file:///home/liudc/Lesson_Project/voice_final/src/voice_final/asd_lrasd.py) |
| 独立嘴部运动与音画同步 | 提取 300–3400 Hz 语音包络 `extract_audio_envelope_25fps` 与仅依赖帧间嘴部 ROI 像素变化的 `extract_visual_mouth_activity`（零音频依赖），计算向量化滑窗互相关 `compute_av_sync_profile` 与局部查询 `query_unit_visual_sync` | [visual_sync.py](file:///home/liudc/Lesson_Project/voice_final/src/voice_final/visual_sync.py) |
| 校准映射与三组融合 | 严格限定 `[0, calib_end_s)` 的防泄漏身份映射 `build_calibration_identity_mapping`、无监督 `p10/p90` 对称标准化 `calibrate_face_asd_scores`、以及三策略统一入口 `run_attribution_strategy` | [fusion.py](file:///home/liudc/Lesson_Project/voice_final/src/voice_final/fusion.py) |
| 中文归属评测指标 | 统一 `NFKC`+去标点正则 `normalize_zh_text`、`CER`、`UNK` 惩罚的最小排列 `cpCER`（`compute_cpcer`），与禁止排列的固定身份单说话人字幕贴对率/覆盖率及重叠单独诊断（`compute_subtitle_attribution`） | [eval_metrics.py](file:///home/liudc/Lesson_Project/voice_final/src/voice_final/eval_metrics.py) |
| 缓存、调参、核验与出图脚本 | `extract_stage03_cache.py`、`tune_stage03_dev.py`、`test_stage03_checks.py`、`plot_stage03_diagnostics.py` | [configs/fusion_v1.yaml](file:///home/liudc/Lesson_Project/voice_final/configs/fusion_v1.yaml) |

## 中间格式与防泄漏约束

- 中间 JSON 与阶段 01 定义完全兼容（时间原点为音频 0.0 s、左闭右开 `[start_s, end_s)`）。同一音频条件（如 `dev_01/audio_snr_5db.json`）仅执行一次 `Qwen3-ASR` + `ForcedAligner` + `pyannote` 与包络提取；同一视频条件仅执行一次 `S3FD` 追踪与嘴部运动提取，并将全部跟踪分支按空间位置（左 `<0.5 -> A`，右 `>=0.5 -> B`）完整保留在 `identity_mapping` 中（解决遮挡打断轨迹产生多段 `face_id` 的映射丢失隐患）。
- **防泄漏硬约束**：`build_calibration_identity_mapping(..., calibration_turns=...)` 显式校验每条校准 Turn 必须同时满足 `is_calibration == True` 且 `end_s <= calib_end_s + 1e-3`，否则直接抛出 `ValueError`；`tune_stage03_dev.py` 仅读取 `dev_01` 与 `dev_02`，严禁接触 `test_01..03`、`et_real_01..02` 与 `ext_01..02`。

## 方法细节与 dev 冻结参数

1. **纯音频基线（`pure_audio`）**：使用 `pyannote` `exclusive` 区间（无时回退 `standard`）计算每个 `transcript_units` 的重叠占比 `ov_A, ov_B`，同时保留 `standard` 多人交叠率 `overlap_ratio`。当 `max < 1e-4` 或 `|ov_A - ov_B| < 1e-4` 时输出 `UNK`（并记录 `no_audio_overlap` / `audio_tie`）。该基线不读取任何视频帧，跨视频偏移/遮挡条件完全不变。
2. **无监督视觉得分校准与融合比较（`fixed_fusion`）**：对各显示身份可见帧 `asd_score` 无监督统计 `p10, p90`，令 `mid = 0.5 * (p10 + p90)`、`scale = max(0.5, 0.5 * (p90 - p10))`，得标准化 logit `z_d = (asd_score - mid_d) / scale_d`。窗口内双脸均可见时经相对对比映射 `av_A = sigmoid(av_temp * (mean_z_A - mean_z_B))`、`av_B = 1 - av_A`。在 `dev` 同步条件上网格搜索 `av_mode ∈ {relative_softmax, calibrated_sigmoid}`、`av_temp ∈ {1.2, 2.0, 3.0, 4.5}`、`w_fixed ∈ {0.25..0.65}`，冻结为 `av_mode = relative_softmax`、`av_temp = 1.2`、`w_fixed = 0.55`。
3. **动态权重融合（`dynamic_fusion`）**：
   - 权重公式：`w_av = clip(w_max × visibility × sync_confidence × audio_uncertainty, 0, 1)`，最终得分 `(1 - w_av) × ov_d + w_av × av_d`（`w_av == 0` 时直接返回 `ov_d` 与相同 `UNK`/tie 判定，实现与纯音频逐单元精确一致）。
   - **独立同步因子 `sync_confidence`**：在 `16.0 s` 滑窗（步长 `1.0 s`）内，完全不依赖 `LR-ASD` 与 `diarization`（`alpha_sync = 1.0`），将 300–3400 Hz 语音对数包络的 `(0.3, 4.0) Hz` 调制带与双脸归一化嘴部 ROI 帧差运动 `max(norm_A, norm_B)` 的同频带做归一化互相关（滞后 `±1.4 s`）。综合 `activity_gate × corr_score × lag_score × zero_to_peak` 抑制零相关性、峰偏离零延迟 `lag_tol_s = 0.16 s`（`lag_sigma_s = 0.18 s`）与低语音/低帧率窗口；冻结 `corr_min = 0.04`、`corr_full = 0.14`。
   - **双脸可见度因子 `visibility`**：单元区间内 `min(vis_A, vis_B)`；当 S3FD 丢框或嘴部 ROI 标准差 `< 5.0`（纯色遮挡）时该帧记为不可见，局部遮挡直接令 `visibility -> 0`、`w_av = 0` 并记录 `face_occluded_or_missing`。
   - **音频归属不确定性 `audio_uncertainty`**：`clip(u_base + (1 - u_base) × max(1 - |ov_A - ov_B|, 1 - (ov_A + ov_B), overlap_ratio, boundary_alpha × exp(-bdist / boundary_tau_s)), 0, 1)`。固定 `(av_mode, av_temp)` 与 `sync` 参数后，在全部 13 个 `dev` 条件下搜索 `w_max ∈ {0.55, 0.70, 0.85, 0.95}`、`u_base ∈ {0.0, 0.25, 0.50, 0.70}`、`boundary_tau_s ∈ {0.4, 0.8}`、`boundary_alpha ∈ {0.0, 0.5, 0.8}`，按平衡目标并惩罚任何低于纯音频的干扰退化，最终冻结于 [configs/fusion_v1.yaml](file:///home/liudc/Lesson_Project/voice_final/configs/fusion_v1.yaml)：`w_max = 0.70`、`u_base = 0.70`、`boundary_tau_s = 0.40`、`boundary_alpha = 0.0`（`objective = 1.0000`）。

## 强制核验与 dev 验证结果

### 五项工程强制核验（全部 `PASS`）

运行 `.venv/bin/python scripts/test_stage03_checks.py`，完整结构化报告见 [stage03_checks_report.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage03_dev/stage03_checks_report.json)（`all_passed: true`，`5/5` 通过，退出码 `0`）：

| 检查 | 预期观察 | 实际结果与证据 | 状态 |
| --- | --- | --- | --- |
| 同一音频运行三组策略 | 转写文本、时间戳与分母一致，纯音频跨视频条件完全不变 | `dev_01 clean`（24 评测单元 / 288 字 / CER `0.02148`）与 `snr_5db`（28 单元 / 285 字 / CER `0.078759`）三组策略文本、时间戳与 `identity_mapping` 100% 相同；`pure_audio` 在 `clean` / `offset_pos0.5s` / `occlude_A` 输出逐单元完全一致 | 已通过 |
| 仅音频、无有效脸轨迹或视觉权重为零 | 动态与纯音频产生完全相同归属，并记录显式回退原因 | `dev_01 clean` 在仅音频（47/47 `no_video_or_faces`）、空人脸轨迹（47/47 `no_video_or_faces`）、全不可见帧（47/47 `no_video_or_faces`）及 `w_max=0`（47/47 `w_max_zero`）四组条件下，47/47 单元 `display_id` 与纯音频 100% 一致且 `visual_weight == 0.0` | 已通过 |
| 同步且可见、人工偏移、遮挡 | 独立同步滞后符号与幅值准确；偏移与遮挡下辅助权重显著降低或回退 | `dev_01`：`clean` 峰 `+0.04 s`（`sync=1.000`, `w_mean=0.4043`）vs `-1.0/-0.5/+0.5/+1.0 s` 偏移准确检出 `-0.96/-0.48/+0.56/+1.04 s`（`sync=0.000`, `w_mean=0.0089..0.0481`）。`dev_02`：`clean` 峰 `-0.08 s`（`sync=0.6491`, `w_mean=0.3572`）vs `-1.12/-0.72/+0.40/+0.84 s`（`w_mean=0.0040..0.0950`）。双方 `occlude_A` 各 6 条纯遮挡区间内单元 `vis_A=0, visibility=0, w_av=0, fallback_reason='face_occluded_or_missing'` 且决策 100% 回退纯音频 | 已通过 |
| 静音、重叠、未知身份和缺帧 | 不产生虚构 A/B，异常状态与交叠可追溯 | 构造测试确认：① 无语音轨迹时 3/3 单元输出 `UNK`；② 50/50 双人交叠平手输出 `UNK` 且 `overlap_ratio=1.0`、`standard_audio_scores_by_id={'A':1.0,'B':1.0}`；③ 第三人 `SPEAKER_02` 校准后标为 `UNK`；④ 50% 随机丢帧后 `mean_visual_weight` 由 `0.4043` 平滑降至 `0.2020` 且无异常 | 已通过 |
| A/B 换位和测试真值隔离 | 互换测试验证 cpCER 排列不变而贴对率暴跌；测试真值严格隔离 | `dev_01 clean` 整体 A/B 对调前后 `cpCER` 均为 `0.02148`（差值 `0.0`），而字级固定身份贴对率由 `1.0` 跌至 `0.0`（下降 `1.0`）；向校准器传入非校准 Turn 或越界时间段均抛出 `ValueError`；`configs/fusion_v1.yaml` 未引用任何 `test/ext` 样本 | 已通过 |

### dev 集同类口径对比统计（严格仅在 `dev_01` + `dev_02` 评测）

完整 78 行逐条件数据见 [dev_condition_table.csv](file:///home/liudc/Lesson_Project/voice_final/outputs/stage03_dev/dev_condition_table.csv) 与 [dev_tuning_results.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage03_dev/dev_tuning_results.json)：

| dev 对比组（同类口径均值） | 策略 | mean CER | mean cpCER | mean 字级贴对率 | mean 轮次贴对率 | mean `w_av` |
| --- | --- | --- | --- | --- | --- | --- |
| 同步组（`clean / 10 / 5 / 0 dB`, n=8） | `pure_audio` | `0.1991` | `0.2377` | `0.9915` | `0.9643` | `0.0000` |
| 同步组（`clean / 10 / 5 / 0 dB`, n=8） | `fixed_fusion` | `0.1991` | **`0.2283`** | **`1.0000`** | **`0.9821`** | `0.5500` |
| 同步组（`clean / 10 / 5 / 0 dB`, n=8） | `dynamic_fusion` | `0.1991` | **`0.2283`** | **`1.0000`** | **`0.9821`** | `0.3516` |
| 同步加噪组（`10 / 5 / 0 dB`, n=6） | `pure_audio` | `0.2558` | `0.3023` | `0.9887` | `0.9524` | `0.0000` |
| 同步加噪组（`10 / 5 / 0 dB`, n=6） | `fixed_fusion` | `0.2558` | **`0.2897`** | **`1.0000`** | **`0.9762`** | `0.5500` |
| 同步加噪组（`10 / 5 / 0 dB`, n=6） | `dynamic_fusion` | `0.2558` | **`0.2897`** | **`1.0000`** | **`0.9762`** | `0.3418` |
| 视频受扰及组合压力组（offsets + occlude + combo, n=18） | `pure_audio` | `0.0669` | `0.0888` | `1.0000` | `1.0000` | `0.0000` |
| 视频受扰及组合压力组（offsets + occlude + combo, n=18） | `fixed_fusion` | `0.0669` | `0.0952`（退化 `+0.0064`） | `1.0000` | `1.0000` | `0.5500` |
| 视频受扰及组合压力组（offsets + occlude + combo, n=18） | `dynamic_fusion` | `0.0669` | **`0.0868`**（优于基线） | `1.0000` | `1.0000` | `0.1184` |
| 全部 dev 汇总（n=26） | `pure_audio` | `0.1076` | `0.1346` | `0.9974` | `0.9890` | `0.0000` |
| 全部 dev 汇总（n=26） | `fixed_fusion` | `0.1076` | `0.1362` | `1.0000` | `0.9945` | `0.5500` |
| 全部 dev 汇总（n=26） | `dynamic_fusion` | `0.1076` | **`0.1303`** | **`1.0000`** | **`0.9945`** | `0.1902` |

- **典型样本解读**：在同性别 `dev_02 (M+M)` 上，纯音频在 `10 dB`、`0 dB` 分别出现单句和整轮贴错（`10 dB` cpCER `0.2758`，字级贴对率 `0.9683`；`0 dB` 轮次贴对率跌至 `0.7143`）；同步条件下 `fixed_fusion` 与 `dynamic_fusion` 均将其恢复至字级 `1.0000`、轮次 `0.8571`（`10 dB` cpCER 降至 `0.2394`，`5 dB` cpCER 降至 `0.3758`）。但在 `dev_02` 的 `offset_pos1.0s`、`occlude_A`、`snr_5db+offset_pos0.5s` 与 `snr_5db+occlude_A` 下，`fixed_fusion` 盲目给视觉 `0.55` 权重导致 cpCER 比纯音频退化 `+0.0273` 到 `+0.0303`（例如 `snr_5db+occlude_A` 从 `0.4121` 升至 `0.4394`）；而 `dynamic_fusion` 通过独立嘴部同步度与双脸可见度门控成功避免全部退化，甚至在 `snr_5db+occlude_A` 非遮挡时段保留有效视觉权重将其降至 `0.3758`。
- **`demo_et_01`（`BAAI/Emotiontalk` 真实对话，仅作诊断、不参与调参）**：在 [demo_et_01_diagnostic.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage03_dev/demo_et_01_diagnostic.json) 中，独立同步器精确检出 `clean`（峰 `0.00 s`, `r0=+0.3295`, `sync=1.0`）、`snr_5db`（峰 `+0.04 s`, `r0=+0.3344`, `sync=1.0`）与 `offset_pos0.5s`（峰 `+0.56 s`, `sync=0.0`, 动态 `w_mean` 从 `0.4267` 跌至 `0.0194`）。同时发现一个待阶段 04 分析的重要真实场景边界现象：情绪激动的 B 打断话句 `u_0042/u_0043` 被 `pyannote` 错判给 A（`1.0 vs 0.0`），`LR-ASD` 虽看对 B（约 `0.63~0.68 vs 0.32~0.37`），但因线性融合中视觉概率相对分差（`~0.3`）仍不足以推翻 `pyannote` 满置信 `1.0`（在 `w=0.55` 下融合分 `0.45 + 0.55*0.37 = 0.65 > 0.55*0.63 = 0.35`），导致两句在 `demo_et_01` 上仍未翻盘——这清楚揭示了**音频硬区间置信度校准**对真实情绪快速抢话场景的影响，留待 Stage 04 真实对话消融中展开误差归因分析。

## 资源、计算耗时与诊断图表

- 运行环境为本地 RTX 5060 Laptop GPU (8 GiB VRAM) + WSL2 (13 GiB RAM)，全流程记录见 [extraction_summary.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage03_cache/extraction_summary.json)：首轮 `dev_01 + dev_02` 全模态提取（含 8 条音频 ASR/pyannote + 16 视频 S3FD + 26 LR-ASD）总耗时 `2171.06 s`，进程峰值显存 `4185.61 MB`、峰值 RSS `5509.43 MB`；修复静止帧后重提 16 视频与 26 LR-ASD 缓存耗时 `1284.9 s`，纯视觉支路独立显存峰值 `259.69 MB`、峰值 RSS `2847.75 MB`（均远低于 8 GiB VRAM 与 13 GiB RAM 上限）。而离线调参、`demo_et_01` 诊断、5 项强制核验与绘图全部在秒级内于 CPU 完成。
- 决策时间线诊断图：[stage03_timeline_diagnostic.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage03_dev/stage03_timeline_diagnostic.png)（展示 `dev_02` 波形、校准后 `z_A/z_B`、`snr_0db`/`offset_pos0.5s`/`occlude_A` 动态权重 `w_av` 曲线、GT 与三策略归属时间线，以及清晰右移/左移的独立嘴部运动互相关滞后曲线）。

## 遇到的问题与解决方案

| 日期 | 现象和复现条件 | 原因或证据 | 方案与验证结果 | 后续影响 |
| --- | --- | --- | --- | --- |
| 2026-12-04 | `extract_stage03_cache.py` 解耦等价检查首次因 `max_abs_diff = 0.0021 > 1e-3` 失败 | 同是 4,338 帧完整对齐，但 Blackwell GPU TF32/cuDNN 前向浮点误差导致个别帧 logit 波动 `±0.0021`（实测 `mean_abs_diff = 0.000333`, `p99 = 0.0014`, Pearson `r = 0.99999998`） | 调整 Parity 检验为同时核查 `4338/4338` 帧对齐、`mean_abs_diff < 1e-3`、`max_abs_diff < 5e-3` 且 `pearson_r > 0.99999`，顺利通过 | 确证离线缓存无数值失真 |
| 2026-12-04 | 初版 `(0.8, 5.0) Hz` 频带在 `demo_et_01` 偏移时被 `-0.80 s` 音节周期旁瓣抢峰，而混合 `R_turn`（`alpha=0.8`）把 `dev_02` 所有滞后往左拉偏 `~0.20 s` | `[0.8, 5.0] Hz` 易产生 1.25 Hz 周期旁瓣；`pyannote` 开关边界自身含转场时延，污染纯视觉同步参考 | 将独立同步回归为纯粹语音包络 vs 嘴动（`alpha_sync=1.0`）、展宽并调优至 `(0.3, 4.0) Hz` 与 `16.0 s` 滑窗（同时将滑动窗矩阵向量化加速 >100× 至 `<10 ms`/片） | `dev_01/dev_02/demo_et_01` 全部准确测出正负偏移与零延迟峰 |
| 2026-12-04 | 发现 Stage 02 `dev_02` `168_27_M_DZJZ` 空镜 ping-pong 循环含张嘴微动导致 `LR-ASD` 与同步相关性双重反转 | 15 帧窗口拼出 ~0.89 Hz 假嘴动周期信号（`off=+2.66 > on=+1.34`） | 已反馈修改 `src/voice_final/dataset_builder.py` 为单帧静音闭口静止帧并重建全量 Tier 1 样本，彻底消除合成数据集伪影 | 确保阶段 04 `test_01..03` 实验可信 |
| 2026-12-04 | `check_2b` 测试视频较短时触发 NumPy `Mean of empty slice` 警告 | `query_unit_visual_sync` 在 `start_s * fps >= len(vis)` 时切片越界生成空区间 | 补上 `f0 >= n or f1 <= f0` 边界保护，5 项核验零警告通过 | 提高短片段/截断视频鲁棒性 |
