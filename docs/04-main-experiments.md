# 04 执行中文主线实验

计划时间为 2026 年 12 月 9–10 日。当前状态：**已完成**（2026 年 12 月 4 日于 Google Colab L4 完成 7 条未参与调参的测试/外部验证片段全量特征提取，在本地纯 CPU 完成全量评测与作图，并在 Colab CPU 完成 3 条课堂对比 Demo 视频渲染）。

## 目的与核心论证

检验三个核心问题。① 纯音频归属在哪些条件下开始退化？② 同步画面能否挽回典型的带噪归属错误？③ 音画偏移或遮挡时，动态权重能否减少固定融合带来的退化？在每个音频条件内，三组策略（`pure_audio`、`fixed_fusion`、`dynamic_fusion`）严格复用同一份 ASR 转写、字级时间戳、`pyannote` 区间与仅基于开场校准段的 `identity_mapping`，使对照结论具有严格因果可比性。

## 运行环境、冻结配置与复现命令

- **调参隔离与冻结配置**：直接消费 Stage 03 在 `dev_01 + dev_02` 上冻结的 [configs/fusion_v1.yaml](file:///home/liudc/Lesson_Project/voice_final/configs/fusion_v1.yaml)（`frozen_on_split: dev`，SHA256 `e7b3cc06393170d1a7f7e8b05bbe04e681f7ead1819e743b414d1827067c2cfb`；`w_fixed=0.55`、`w_max=0.70`、`u_base=0.70`、`boundary_alpha=0.0`、`corr_min=0.04`、`corr_full=0.14`、`lag_tol_s=0.16`）。
- **云端 GPU 提取环境**：Google Colab `NVIDIA L4`（`22.03 GiB VRAM`，Driver `580.82.07`，CUDA `13.0`），Python `3.11.17` 独立环境（`torch==2.11.0+cu130`、`transformers==4.57.6`、`pyannote.audio==4.2.0`、`qwen-asr==0.0.6`，与 Stage 01–03 软件栈完全一致）。全流程通过带抢占检查与增量回传的监控脚本 [colab_stage04_supervisor.py](file:///home/liudc/Lesson_Project/voice_final/scripts/colab_stage04_supervisor.py) 驱动 [extract_stage04_cache.py](file:///home/liudc/Lesson_Project/voice_final/scripts/extract_stage04_cache.py) 完成，无抢占重启（`restarts=0`）。
- **云端 Demo 渲染与资源账单**：课堂对比视频渲染在独立低费率 Colab CPU 会话（`stage04-demo`）完成（[render_stage04_demos.py](file:///home/liudc/Lesson_Project/voice_final/scripts/render_stage04_demos.py)），本地仅执行耗时 `< 5 s` 的纯 CPU 评测与制图，避免本地 GPU/CPU 长时间高负载。Stage 04 全程（含早期 540 MiB 分块传输与环境安装、7 片段 L4 全量提取及 3 条 Demo 视频云端渲染）累计消耗 `6.84 CU`（Colab 余额由 `109.31 CU` 降至 `102.47 CU`），结束后已立即销毁远程凭据并停机，核查 `colab --auth=oauth2 sessions` 为 `0` 活跃会话。
- **复现命令**：
  - 云端 L4 特征提取（26 路音频 + 40 路视频追踪/嘴动 + 73 组 LR-ASD，完成后自动删 `crops.npz` 并增量同步）：
    `.venv/bin/python -u scripts/colab_stage04_supervisor.py --session stage04 --gpu L4 --poll-interval 45`
  - 本地纯 CPU 评测与四项一致性核验：
    `.venv/bin/python scripts/eval_stage04_experiments.py`
  - 本地纯 CPU 实验图表绘制：
    `.venv/bin/python scripts/plot_stage04_figures.py`

## 一致性与边界核验（全部 `PASS`）

完整结构化校验报告见 [stage04_checks.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_exp/stage04_checks.json)（`all_passed: true`）：

| 核验项 | 检验范围 | 实测结果 | 状态 |
| --- | --- | --- | --- |
| 同源转写、分母与映射一致性 | 全部 26 组 `(clip_id, audio_cond)` × 3 策略 × 跨视频条件 | `CER`、`S/I/D`、`ref_chars`、`transcript_units` 及 `identity_mapping` 100% 相同（0 项异常） | 已通过 |
| `pure_audio` 视频扰动不变性 | 全部 26 组音频在所有偏移/遮挡视频条件下的输出 | 全部逐单元 `display_id` 与指标 100% 不变（0 项漂移） | 已通过 |
| A/B 全体对调排列检验 | `test_01 clean`（`dynamic_fusion` 预测全体 A↔B 互换） | `cpCER` 互换前后均为 `0.056701`（差值 `0.0`），字级固定身份贴对率由 `1.0000` 骤降至 `0.0000`（跌 `1.0`） | 已通过 |

## 资源与 L4 耗时统计

L4 提取总计用时 `4,370.42 s`（约 `72.8 min`），进程峰值 RSS `5,414.21 MB`，各模块推理峰值显存：`Qwen3-ForcedAligner` `2,645.65 MB`、`Qwen3-ASR` `2,385.37 MB`、`pyannote Community-1` `1,629.10 MB`、`S3FD`/`LR-ASD` `213.26 MB`。详情见 [extraction_summary.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_cache/extraction_summary.json) 与 [supervisor_status.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_cache/supervisor_status.json)：

| 片段 | 划分与组合 | 总耗时 (s) | 音频 (s) | 视频 S3FD+ROI (s) | LR-ASD (s) | 峰值 RSS (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `test_01` | `test` (`F+M`, 117.84s) | `988.58` | `165.03` | `732.39` | `91.14` | `4,808.98` |
| `test_02` | `test` (`F+F`, 114.72s) | `901.53` | `120.91` | `693.52` | `87.08` | `5,209.38` |
| `test_03` | `test` (`F+M`, 129.72s) | `1,019.49` | `137.50` | `784.41` | `97.56` | `5,328.19` |
| `et_real_01` | `ext_emotiontalk` (92.92s) | `565.70` | `127.48` | `380.57` | `57.63` | `5,382.79` |
| `et_real_02` | `ext_emotiontalk` (95.32s) | `570.10` | `127.05` | `384.66` | `58.36` | `5,397.42` |
| `ext_01` | `ext_talkvid` (32.52s) | `161.23` | `64.17` | `81.68` | `15.38` | `5,397.42` |
| `ext_02` | `ext_talkvid` (32.40s) | `163.77` | `58.80` | `89.40` | `15.57` | `5,414.21` |

## 实验结果

完整 219 行逐条件明细见 [stage04_condition_table.csv](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_exp/stage04_condition_table.csv)，微平均/宏平均汇总见 [stage04_summary_tables.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_exp/stage04_summary_tables.json)。下表均采用跨片段累计错误/总字数的 **micro** 聚合口径（同时报告分母：评测参考字数 `ref`、可判定单说话人字数 `attr_chars` 及单说话人轮次数 `turns`；所有 `test` 组 `char_coverage = 1.0000`、`turn_coverage = 1.0000`）。

### 1. Tier 1 受控测试集：`Chinese-LiPS test`（`test_01..03`，3 位女性 + 2 位男性共 5 位未见说话人）

| 条件 / 组别 | 样本组数 & 分母 (`ref` / `attr` / `turns`) | CER (`S/I/D`) | `pure_audio` cpCER / 字贴对率 / 轮贴对率 | `fixed_fusion` cpCER / 字贴对率 / 轮贴对率 | `dynamic_fusion` cpCER / 字贴对率 / 轮贴对率 | 动态 `w_av` / 测算 `lag` / `sync` |
| --- | --- | --- | --- | --- | --- | --- |
| `clean`（干净同步） | `n=3`, `1192` / `719` / `21` | `0.0419` (`35/0/15`) | `0.1091` / `0.9666` / `0.9524` | **`0.0688` / `1.0000` / `1.0000`** | `0.1007` / `0.9736` / `0.9524` | `0.414` / `+0.07s` / `1.00` |
| `snr_10db` | `n=3`, `1192` / `716` / `21` | `0.0562` (`44/2/21`) | `0.1334` / `0.9693` / `0.9524` | `0.1334` / `0.9693` / `0.9524` | `0.1334` / `0.9693` / `0.9524` | `0.415` / `+0.07s` / `1.00` |
| `snr_5db` | `n=3`, `1192` / `704` / `21` | `0.0814` (`61/2/34`) | `0.1510` / `0.9631` / `0.9524` | **`0.1208` / `0.9901` / `1.0000`** | `0.1426` / `0.9702` / `0.9524` | `0.409` / `+0.07s` / `1.00` |
| `snr_0db` | `n=3`, `1192` / `674` / `21` | `0.2383` (`167/13/104`) | `0.3297` / `0.9169` / `0.9524` | **`0.3003` / `0.9644` / `1.0000`** | `0.3272` / `0.9273` / `0.9524` | `0.410` / `+0.07s` / `1.00` |
| **同步加噪汇总** (`10/5/0 dB`) | `n=9`, `3576` / `2094` / `63` | `0.1253` (`272/17/159`) | `0.2047` / `0.9503` / `0.9524` | **`0.1848` / `0.9747` / `0.9841`** | `0.2011` / `0.9561` / `0.9524` | `0.412` / `+0.07s` / `1.00` |
| `offset_neg1.0s` | `n=3`, `1192` / `719` / `21` | `0.0419` (`35/0/15`) | `0.1091` / `0.9666` / `0.9524` | `0.1007` / `0.9736` / `0.9524` | `0.1091` / `0.9666` / `0.9524` | `0.001` / `-0.93s` / `0.00` |
| `offset_neg0.5s` | `n=3`, `1192` / `719` / `21` | `0.0419` (`35/0/15`) | `0.1091` / `0.9666` / `0.9524` | `0.1007` / `0.9736` / `0.9524` | `0.1091` / `0.9666` / `0.9524` | `0.064` / `-0.45s` / `0.01` |
| `offset_neg0.3s` | `n=3`, `1192` / `719` / `21` | `0.0419` (`35/0/15`) | `0.1091` / `0.9666` / `0.9524` | `0.1007` / `0.9736` / `0.9524` | `0.1007` / `0.9736` / `0.9524` | `0.279` / `-0.25s` / `0.54` |
| `offset_pos0.3s` | `n=3`, `1192` / `719` / `21` | `0.0419` (`35/0/15`) | `0.1091` / `0.9666` / `0.9524` | `0.0973` / `0.9736` / `0.9524` | `0.1091` / `0.9666` / `0.9524` | `0.042` / `+0.39s` / `0.01` |
| `offset_pos0.5s` | `n=3`, `1192` / `719` / `21` | `0.0419` (`35/0/15`) | `0.1091` / `0.9666` / `0.9524` | `0.0973` / `0.9736` / `0.9524` | `0.1091` / `0.9666` / `0.9524` | `0.006` / `+0.59s` / `0.00` |
| `offset_pos1.0s` | `n=3`, `1192` / `719` / `21` | `0.0419` (`35/0/15`) | `0.1091` / `0.9666` / `0.9524` | `0.1057` / `0.9666` / `0.9524` | `0.1091` / `0.9666` / `0.9524` | `0.003` / `+1.05s` / `0.00` |
| `occlude_A` | `n=3`, `1192` / `719` / `21` | `0.0419` (`35/0/15`) | `0.1091` / `0.9666` / `0.9524` | `0.0688` / `1.0000` / `1.0000` | `0.1007` / `0.9736` / `0.9524` | `0.321` / `+0.07s` / `1.00` |
| `snr_5db+offset_pos0.5s` | `n=3`, `1192` / `704` / `21` | `0.0814` (`61/2/34`) | `0.1510` / `0.9631` / `0.9524` | `0.1611` (**退化 `+0.0101`**) / `0.9631` / `0.9524` | **`0.1510`**（无退化） / `0.9631` / `0.9524` | `0.021` / `+0.59s` / `0.00` |
| `snr_5db+occlude_A` | `n=3`, `1192` / `704` / `21` | `0.0814` (`61/2/34`) | `0.1510` / `0.9631` / `0.9524` | `0.1208` / `0.9901` / `1.0000` | `0.1510` / `0.9631` / `0.9524` | `0.313` / `+0.07s` / `1.00` |
| **全部视频受扰与组合** | `n=27`, `10728` / `6441` / `189` | `0.0507` | `0.1184` / `0.9658` / `0.9524` | `0.1059` / `0.9764` / `0.9630` | `0.1165` / `0.9674` / `0.9524` | `0.117` / `+0.12s` / `0.28` |
| **Test 全集汇总** | `n=39`, `15496` / `9254` / `273` | `0.0672` (`674/21/347`) | `0.1376` / `0.9624` / `0.9524` | `0.1213` / `0.9778` / `0.9707` | `0.1348` / `0.9653` / `0.9524` | `0.208` / `+0.11s` / `0.50` |

### 2. Tier 2 外部真实互动对话（`BAAI/Emotiontalk` `et_real_01/02`）与野生网播域（`TalkVid` `ext_01/02`）

| 数据集与条件组 | 样本组数 & 分母 (`ref` / `attr` / `turns`) | CER (`S/I/D`) | `pure_audio` cpCER / 字贴对率 / 覆盖率 | `fixed_fusion` cpCER / 字贴对率 / 覆盖率 | `dynamic_fusion` cpCER / 字贴对率 / 覆盖率 | 动态 `w_av` / `lag` / `sync` |
| --- | --- | --- | --- | --- | --- | --- |
| `Emotiontalk` `clean` | `n=2`, `652` / `588` / `19` | `0.0936` (`23/2/36`) | `0.0997` / `0.9966` / `0.9966` | **`0.0936` / `1.0000` / `1.0000`** | **`0.0936` / `1.0000` / `1.0000`** | `0.149` / `-0.50s` / `0.50` |
| `Emotiontalk` `snr_10/5/0 dB` | `n=6`, `1956` / `1678` / `57` | `0.1513` (`107/10/179`) | `0.1549` / `0.9988` / `0.9988` | `0.1570`（`0dB` 退化 `+0.0123`） / `1.0000` | **`0.1508` / `1.0000` / `1.0000`** | `0.146` / `-0.48s` / `0.50` |
| `Emotiontalk` `all_offsets` | `n=6`, `1956` / `1764` / `57` | `0.0936` (`69/6/108`) | `0.0997` / `0.9966` / `0.9966` | `0.1038`（退化 `+0.0041`） / `0.9955` | **`0.0997` / `0.9966` / `0.9977`** | `0.105` / `+0.26s` / `0.17` |
| `Emotiontalk` `occlude_A` | `n=2`, `652` / `588` / `19` | `0.0936` (`23/2/36`) | `0.0997` / `0.9966` / `0.9966` | `0.0936` / `1.0000` / `1.0000` | `0.0936` / `1.0000` / `1.0000` | `0.129` / `-0.52s` / `0.50` |
| `Emotiontalk` `combo_stress` | `n=4`, `1304` / `1162` / `38` | `0.1242` (`54/6/102`) | `0.1242` / `1.0000` / `1.0000` | `0.1265`（`5dB+0.5s` 退化） / `0.9974` | **`0.1242` / `1.0000` / `1.0000`** | `0.088` / `-0.24s` / `0.25` |
| **`Emotiontalk` 全集汇总** | `n=20`, `6520` / `5780` / `190` | `0.1170` (`276/26/461`) | `0.1212` / `0.9979` / `0.9979` | `0.1222` / `0.9981` / `1.0000` | **`0.1187` / `0.9990` / `0.9993`** | `0.121` / `-0.22s` / `0.35` |
| **`TalkVid` (`ext_01/02`) 汇总** | `n=14`, `1008` / `318` / `14` | `0.0387` (`22/0/17`) | `0.3631` / `0.8113` / `1.0000` | `0.3631` / `0.8113` / `1.0000` | `0.3631` / `0.8113` / `1.0000` | `0.288` / `+0.10s` / `0.72` |

### 3. 重叠语音区间独立诊断

单路混音转写仅输出一套文本序列，因此在参考标注含双人重叠区间（`has_overlap=True`）时只计为独立诊断而不纳入单说话人字幕贴对率分母。全集汇总下各划分重叠加成时长的归属分布如下（全部 `dur_UNK = 0.0 s`）：
- **`test`（累计 `156` 个重叠 Turn 观测）**：`pure_audio` 与 `dynamic_fusion` 均为 `dur_A=641.44 s / dur_B=531.20 s`，`fixed_fusion` 在全集偏移与组合组下出现轻微漂移（`dur_A=639.48 s / dur_B=533.16 s`）。
- **`ext_emotiontalk`（累计 `20` 个重叠 Turn 观测）**：`pure_audio` `0.96 s / 55.96 s`，`fixed_fusion` `2.80 s / 54.12 s`，`dynamic_fusion` `1.36 s / 55.56 s`。
- **`ext_talkvid`（累计 `28` 个重叠 Turn 观测）**：三组策略一致为 `59.84 s / 63.32 s`。

## 图表、课堂展示 Demo 与核心结论分析

### 1. 论文级对比图与课堂对比 Demo

- **实验对比图（4 张）**：
  - [fig1_noise_sweep_test.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_exp/figures/fig1_noise_sweep_test.png)：Tier 1 测试集噪声扫描下 CER、cpCER、固定身份贴对率及动态权重走势。
  - [fig2_video_perturb_test.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_exp/figures/fig2_video_perturb_test.png)：音画偏移（`-1.0 s ~ +1.0 s`）、遮挡与组合压力下，独立同步延迟测算（`lag`）对动态门控 `w_av` 的精准抑制。
  - [fig3_external_validation.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_exp/figures/fig3_external_validation.png)：`Emotiontalk` 真实双人互动与 `TalkVid` 野生域的跨策略 cpCER 对比。
  - [fig4_case_studies.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_exp/figures/fig4_case_studies.png)：噪声视觉纠偏成功、失同步安全回退与高置信音频误差压过动态权重三类典型机制拆解。
- **课堂展示对比 Demo 视频（Colab 渲染，同时同屏呈现纯音频、固定融合与动态融合字幕）**：
  - **Demo 1（带噪同步视觉纠偏）**：[demo1_noisy_visual_rescue.mp4](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_exp/demos/demo1_noisy_visual_rescue.mp4)（`test_02 snr_0db` `[74.65–98.65 s]`，单帧预览 [preview_demo1.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_exp/demos/preview_demo1.png)）。
  - **Demo 2（失同步下固定退化与动态回退）**：[demo2_desync_occlude_fallback.mp4](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_exp/demos/demo2_desync_occlude_fallback.mp4)（`test_01 snr_5db+offset_pos0.5s` `[22.0–48.0 s]`，单帧预览 [preview_demo2.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_exp/demos/preview_demo2.png)）。
  - **Demo 3（真实对话 `0 dB` 噪声与原生失同步防护）**：[demo3_real_dialogue_showcase.mp4](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_exp/demos/demo3_real_dialogue_showcase.mp4)（`et_real_02 snr_0db` `[64.0–92.0 s]`，单帧预览 [preview_demo3.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_exp/demos/preview_demo3.png)）。

### 2. 三组关键实证发现与案例拆解

1. **同步辅助视觉有效挽回带噪/同性别归属错误，但受制于音频硬置信度上限**：
   - 在 `test_02 (F+F)` `snr_0db` 下的 `u_0041 [86.18, 87.12)`（`"的认为企业文化，"`，GT=`B`），纯音频 `pyannote` 受 0 dB 噪声干扰输出 `A=0.8276 / B=0.0869` 错判为 `A`；而同期 `LR-ASD` 给出 `av={'A': 0.1137, 'B': 0.8863}`，动态融合测算 `sync=1.00 (lag=+0.04s)` 并赋予 `w_av=0.5444`，成功纠正为 `B`（与 `fixed_fusion` 共同将 `test_02 snr_0db` 字级贴对率从 `75.3%` 提升至 `78.4%` / `89.4%`）。
   - **保守性权衡的定量根因（关键局限）**：在 `dev` 上为确保零扰动退化而冻结的 `w_max=0.70, u_base=0.70` 意味着当 `pyannote` 输出极端 `1.0 vs 0.0` 置信度时，动态融合权重上限被压在 `w_max × u_base = 0.49 < 0.50`。例如 `test_02 clean` `u_0021 [55.28, 57.36)`（`"不少来自于市场化长周期的"`）上，虽然 `LR-ASD` 强烈支持 `B`（`av_B=0.9116`），但动态融合 `w_av=0.49` 所得融合分 `A=0.510 > B=0.447` 仍无法推翻错误的 `pyannote` 硬区间（`fixed_fusion w=0.55` 则越过 `0.50` 翻转成功，这也是 `test` 上 `fixed_fusion` 同步 `CharAcc` 达 `98.1%`、高于 `dynamic_fusion` `96.1%` 的精确数学原因）。这说明后续若要兼顾安全性与纠偏上限，需要对 `pyannote` 区间置信度做声噪/信噪比感知的软校准，而非保持恒定硬 `1.0`。
2. **独立嘴部运动互相关精准测出人工偏移并实现“无感知失同步回退”，甚至发现真实数据集原生音画偏差**：
   - 在 `test_01..03` 全系列偏移下，独立嘴部互相关测得平均峰值延迟分别为 `-0.93s` (`-1.0s`), `-0.45s` (`-0.52s`), `-0.25s` (`-0.32s`), `+0.39s` (`+0.32s`), `+0.59s` (`+0.52s`), `+1.05s` (`+1.0s`)，令 `w_av` 在 `|offset| >= 0.32s` 时从同步时的 `0.41` 迅速跌至 `0.001–0.064`。在组合压力 `test_01 snr_5db+offset_pos0.5s` 的 `u_0016 [35.52, 36.56)`（`"如果这些内容呢，"`，GT=`A`）及 `et_real_01 snr_5db+offset_pos0.5s` 的 `u_0008 [12.64, 13.68)`（`"我不是。"`，GT=`A`）中，`fixed_fusion` 被滞后半秒的假视觉（`av_B=0.81 / 0.76`）误导翻转出错，而 `dynamic_fusion` 识别 `lag=+0.60s/+0.64s, sync=0.00`，将 `w_av` 门控至 `0.0004 / 0.0022`，保住了纯音频正确归属（使 `test` `snr_5db+offset_pos0.5s` `cpCER` 从 `fixed` 的 `0.1611` 回稳至 `0.1510`）。
   - **意外的真实数据发现（`et_real_02`）**：独立同步器在未人工加偏的真实对话 `et_real_02 clean`（源自 `BAAI/Emotiontalk` `G00001_08`）上检出持续的 `-1.12 s ~ -1.08 s` 原生音画滞后（且人工施加 `+1.0 s` 延迟后测算滞后恰好抵消回到 `-0.08 s, sync=1.00`）。由于 `et_real_02` 存在原生 `~1.08 s` 音画偏斜，在 `0 dB` 噪声下 `fixed_fusion` 盲目融合错位画面导致 `cpCER` 恶化 `+0.040`（`0.156 -> 0.196`），而 `dynamic_fusion` 在全段自动将 `w_av` 置 `0.000` 并保护 `u_0047 [76.96, 78.96)`（`"我真没话跟你说。"`），在真实 `Emotiontalk` 全集上取得三组最低 `cpCER`（`0.1187` vs 纯音频 `0.1212` / 固定 `0.1222`）与最高字贴对率（`0.9990`）。
3. **野生短片段的校准窗口说话人坍缩边界（`ext_02`）**：
   - 在 32.4 s 的 `TalkVid ext_02` 上，`pyannote` 在 `clean` 音频几乎把整条切片聚成同一说话人 `SPEAKER_01`，且 `11.8 s` 校准窗内恰略偏 B，导致 `pure_audio` 固定贴对率为 `0.0000`（`cpCER` 仍为 `0.689`），即便 `LR-ASD` 看对了前段说话人 A（`av_A=0.846`），仍被音频满置信 `0.97–1.0` 压过；而在 `snr_5db` 下校准边界微调使映射变为 `SPEAKER_01 -> A`，固定贴对率跃升至 `1.0000` 而 `cpCER` 保持 `0.689`。这直观证明了为什么主线必须同时报告排列不变的 `cpCER` 与固定人脸身份贴对率，才能暴露“聚类坍缩 + 校准反转”的真实风险。

## 遇到的问题与解决方案

| 日期 | 现象和复现条件 | 原因或证据 | 方案与验证结果 | 后续影响 |
| --- | --- | --- | --- | --- |
| 2026-12-04 | Colab L4 初始化时 `colab ssh` 返回 HTTP 403 拒绝连接 | 当前 Colab runtime-proxy token 未授予 SSH 通道权限 | 改用 `colab upload`（20 MiB 分块绕开 `/api/contents` 载荷限制）、`colab exec` 短探针与 `colab download` 增量回传，全程稳定传输并回传全部 7 片段缓存 | Stage 05/06 云端任务沿用同款无 SSH 传输机制 |
| 2026-12-04 | Colab L4 环境校验报 `ValueError: Key backend: 'module://matplotlib_inline.backend_inline' is not a valid value for backend` | Colab Jupyter 内核向子进程注入了 `MPLBACKEND=module://matplotlib_inline.backend_inline`，而新建的 Python 3.11 独立 venv 未装 `matplotlib_inline` | 在 `bootstrap_vm.sh` 与 `Popen` 子进程环境变量中显式强制 `export MPLBACKEND=Agg`，立即通过全栈导入与 CUDA 校验 | 确保所有 Colab headless 脚本不被内核环境污染 |
| 2026-12-04 | 长时间同步 `colab exec` 在上传或安装期偶发静默断连，导致挂起等待 210–630 s | Colab 代理长连接 WebSocket 空闲/大包传输后偶发半开断开 | 将环境安装与 Demo 渲染全部改为 `start_new_session=True` 后台分离执行 + 15–45 s 短轮询探针（`exec_timeout=25s`），并加 `colab sessions` 抢占重检，全程零人工干预跑通 | 显著缩短异常恢复窗口、节省 CU 消耗 |
| 2026-12-04 | 特征提取完成约 20 分钟后原 L4 会话 `stage04` 被 Colab 空闲回收，无法继续在其上渲染 Demo | `--keep-session` 保留期间未持续发送保活包导致服务端回收空闲 GPU 实例 | 另启超低费率 Colab CPU 实例 `stage04-demo`（仅消耗 `0.01 CU`）并仅上传 54 MiB 所需素材，完成 3 条对比 Demo 视频渲染回传并彻底释放（`0` 活跃会话） | 零本机高负载完成展示素材制备 |

## 补充实验 P0：动态融合机制消融与 Safety–Gain 敏感性诊断（事后分析）

> **方法学声明**：主实验冻结参数仍严格以 `dev` 上选定的 [configs/fusion_v1.yaml](file:///home/liudc/Lesson_Project/voice_final/configs/fusion_v1.yaml) 为准；本节基于已有 Stage 03/04 离线缓存开展**纯 CPU 事后机制诊断**（0 CU，未修改任何冻结配置或主结果），用于定量验证各门控模块贡献并解释为何主表中 `dynamic_fusion` 比 `fixed_fusion` 更保守。

- **复现命令**：`.venv/bin/python scripts/run_stage04_ablation.py`
- **结果路径**：[ablation_summary.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_ablation/ablation_summary.json)、[ablation_table.csv](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_ablation/ablation_table.csv)、[pareto_sweep.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_ablation/pareto_sweep.json)、[fig5_ablation_and_pareto.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_ablation/fig5_ablation_and_pareto.png)
- **一致性校验**：`pure_audio`、`fixed_fusion` 与 `dynamic_full_v1` 对照 `stage04_summary_tables.json` 抽检 255 项指标，`max_abs_diff = 0.0`（完全一致）。

### 1. 门控组件消融对比（micro cpCER / Δ vs 纯音频）

| 策略 / 消融变体 | `test` 带噪同步 (n=9) | `test` `5dB+0.5s` (n=3) | `test` 全集 (n=39) | `EmotionTalk` 带噪同步 (n=6) | `EmotionTalk` `0dB` (n=2) | `EmotionTalk` 全集 (n=20) |
| --- | --- | --- | --- | --- | --- | --- |
| `pure_audio`（基线） | `0.2047` (`+0.0000`) | `0.1510` (`+0.0000`) | `0.1376` (`+0.0000`) | `0.1549` (`+0.0000`) | `0.2224` (`+0.0000`) | `0.1212` (`+0.0000`) |
| `fixed_fusion` (`w=0.55`) | `0.1848` (`-0.0199`) | `0.1611` (`+0.0101` 退化) | `0.1213` (`-0.0163`) | `0.1570` (`+0.0020` 退化) | `0.2347` (`+0.0123` 退化) | `0.1222` (`+0.0011` 退化) |
| **`dynamic_full_v1`（冻结完整）** | `0.2011` (`-0.0036`) | **`0.1510` (`+0.0000`)** | `0.1348` (`-0.0028`) | **`0.1508` (`-0.0041`)** | **`0.2163` (`-0.0061`)** | **`0.1187` (`-0.0025`)** |
| `ablation_no_sync`（去同步门控） | `0.1921` (`-0.0126`) | `0.1611` (`+0.0101` 退化) | `0.1295` (`-0.0081`) | `0.1570` (`+0.0020` 退化) | `0.2347` (`+0.0123` 退化) | `0.1216` (`+0.0005` 退化) |
| `ablation_no_vis`（去可见度门控） | `0.2011` (`-0.0036`) | `0.1510` (`+0.0000`) | `0.1348` (`-0.0028`) | `0.1508` (`-0.0041`) | `0.2163` (`-0.0061`) | `0.1187` (`-0.0025`) |
| `ablation_no_audio_unc`（`u_base=1.0`） | **`0.1661` (`-0.0386`)** | **`0.1510` (`+0.0000`)** | **`0.1193` (`-0.0183`)** | **`0.1508` (`-0.0041`)** | **`0.2163` (`-0.0061`)** | `0.1221` (`+0.0009`*) |

> \*注：`ablation_no_audio_unc` 在 `EmotionTalk` 全集的 `+0.0009` 来自 `all_offsets`（`+0.0112`），即原生滞后 `-1.08 s` 的 `et_real_02` 在人工施加 `+1.0 s` 延迟后二者相互抵消使 `sync_confidence` 恢复接近 1.0。

- **纯遮挡区间精细诊断**：在 `test + EmotionTalk` 所有人工遮挡变体中抽出真正处于遮挡窗口内的 `49` 个单说话人评测单元（`499` 字；另 `dev` 有 `17` 单元）：`dynamic_full_v1` 将 **`47/49`**（`95.9%`，`dev` 为 `17/17`）明确门控为 `face_occluded_or_missing`，平均视觉权重压低至 **`0.0013`**（`test` `0.0001`、`dev` `0.0000`）；去掉可见度门控后（`ablation_no_vis`），遮挡门控次数归零（`0/49`），区间 `mean w_av` 在 `test + EmotionTalk` 跳升 **100×** 至 `0.1306`（`test` `0.2238`、`dev` `0.2789`）。而在整表上 `ablation_no_vis` 指标恰好与 `dynamic_full_v1` 持平，原因正如主线分析所述：`test_02` 的纯音频错误集中于右脸 `B` 发言，而 `occlude_A` 仅遮挡左脸 `A`。
- **`sync_confidence` 是核心抗失同步护栏**：一旦去掉 `sync_confidence`（`ablation_no_sync`），`test 5dB+0.5s`（`0.1510 -> 0.1611`）、`EmotionTalk 0 dB`（`0.2163 -> 0.2347`）及 `dev` 视频受扰组（`0.0806 -> 0.0849`）全部重新退化至与 `fixed_fusion` 相同或接近水平。

### 2. Safety–Gain 帕累托权衡曲线（`w ∈ [0.0, 0.9]` 敏感性扫描）

在 `test + EmotionTalk` 联合诊断下（详见 [fig5_ablation_and_pareto.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage04_ablation/fig5_ablation_and_pareto.png) 右图）：
1. **固定融合存在“高权重悬崖”**：`w_fixed=0.55` 时同步带噪平均降错 `+1.21 pp`，但 `et_real_02:snr_0db` 已产生 `+3.98 pp` 退化；一旦提高至 `w_fixed ∈ {0.70, 0.80, 0.90}`，最坏单条件退化骤增至 **`+28.67 / +40.46 / +49.15 pp`**（遮挡与原生失同步下全面崩盘）。
2. **揭示主表保守性的精确数学阈值**：冻结配置 `dynamic_v1 (w_max=0.70, u_base=0.70)` 处于**绝对零退化安全点**（最坏单条件退化 **`0.00 pp`**，联合同步收益 `+0.38 pp`），代价是高置信错误上的有效权重上限 `w_max × u_base = 0.49 < 0.50`。当去掉 `u_base` 折扣（`u_base=1.0`，保留双门控 `vis × sync`）并取 `w_max = 0.60` 时，联合同步收益立即跃升至 **`+2.64 pp`**（其中 `test` 带噪同步收益 **`+3.86 pp`**，优于 `fixed_fusion w=0.55` 的 `+1.99 pp`），且 `test 5dB+0.5s`、`EmotionTalk combo_stress` 与 `et_real_02 snr_0db` 退化均为 **`0.00 pp`**，全集最坏组均退化仅 `+0.36 pp`（单条件 `+1.99 pp`）。这定量证实了 Stage 04 误差归因的判断：当前短板来自 `u_base` 与未校准的 `pyannote` 硬 `1.0` 区间叠加压低了翻盘上限，而非动态门控机制失效。
