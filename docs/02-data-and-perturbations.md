# 02 准备中文数据、标注和干扰条件

计划时间为 2026 年 12 月 3–7 日。当前状态：**已完成**（2026 年 12 月 3 日完成开源数据获取、说话人不重叠合成与全量干扰自动化核验）。

## 目的与核心论证

全部采用公开可获取且许可清晰的开源数据建立可反复比较的受控中文双人对话测试集（不依赖自录或需要漫长人工审批的受限语料）。主数据集基于 `BAAI/Chinese-LiPS` 构造带有真实人工中文转写、开场身份校准段、受控交替与重叠的双人同框访谈视频；跨域验证集基于 `FreedomIntelligence/TalkVid` 中文野生说话人视频构造，检验从演播室/讲解人脸到真实网络视频域的迁移性。所有干扰均从干净参考确定性派生，使观察到的归属差异可精确追溯到信噪比或音视频时序/遮挡条件。

## 资源

| 资源 | 实际版本 / Commit SHA & 许可 | 可用内容与角色 |
| --- | --- | --- |
| [BAAI/Chinese-LiPS](https://huggingface.co/datasets/BAAI/Chinese-LiPS) | `db96948538811029011eee44602438a26710ecd9`（`val.zip`，`CC BY-NC-SA-4.0`） | 主力中文音视频源。仅解压 1,959 条 720p 30fps `FACE/*.mp4` 与 48 kHz `WAV/*.wav`（跳过 `PPT/`），含 11 位说话人及人工校验中文转写，按说话人严格不重叠切分 `demo`、`dev` 与 `test`。 |
| [FreedomIntelligence/TalkVid](https://huggingface.co/datasets/FreedomIntelligence/TalkVid) | `11145b122686d7c4d5f7f9294564dd5b467378a7`（`TalkVid-bench/Chinese`，`CC BY-NC-4.0`） | 替代未申请的 MISP 作为跨域外部验证源。选取与 Stage 01 MVP 不重叠的 4 位野生网络说话人合成 `ext_talkvid`，检验冻结参数在域外视频条件下的迁移与回退表现。 |
| [FluidInference/musan](https://huggingface.co/datasets/FluidInference/musan) | `3edcfdf89b56dbe6a395ff29f9c29489e03d1321`（`noise/free-sound`，Public Domain） | 从 `ANNOTATIONS` 的 `Background noises` 列表选取 12 条持续环境背景噪声 WAV，按 `demo` / `dev` / `test` / `ext_talkvid` 使用互不重叠的噪声文件。 |

## 数据、标注与干扰设计

1. **双人对话合成规范与真值保留**：由 `src/voice_final/dataset_builder.py` 与 `configs/dataset_v1.yaml`（`seed=20261203`）驱动。利用 S3FD 估计说话人正面人脸中心并裁剪为 `640×720` 半幅，合成为 `1280×720`、25 fps H.264 MP4 与 `16 kHz mono` PCM WAV。每段开头包含 A、B 各一句干净校准段（`calib_end_s` 之后进入评测区间 `eval_start_s`），评测段包含交替发言与 1–2 处受控重叠（0.6–0.8 s 级）。**非说话方画面不采用死帧冻结**，而是结合最低音频能量与嘴部 ROI 最低帧间像素差选取闭口静止片段并做 ping-pong 往复循环播放。
2. **说话人不重叠划分（实测统计）**：`Chinese-LiPS` `val.zip` 全部 11 位说话人严格互斥划分如下（与 `demo`/`dev`/`test` 零重叠）：
   - `demo`（1 条，2 位说话人，`F+M`）：`demo_01`（`189_24_F_QC` + `190_20_M_QC`），总长 `95.00 s`，校准截止 `18.24 s`，评测语音 `75.00 s`，重叠 `1.36 s`，评测字数 `295` 字。
   - `dev`（2 条，4 位说话人，`F+M` 与 `M+M`）：`dev_01`（`139_27_F_JKYS` + `127_21_M_KJ`，`118.80 s`）与 `dev_02`（`113_25_M_ZX` + `168_27_M_DZJZ`，`106.40 s`），合计 `225.20 s`，评测语音 `189.36 s`，重叠 `2.80 s`，评测字数 `902` 字。
   - `test`（3 条，5 位说话人，`F+M` 与 `F+F`）：`test_01`（`060_31_F_ZX` + `070_22_M_ZX`，`117.84 s`）、`test_02`（`119_28_F_ZX` + `155_54_F_ZX`，`114.72 s`）与 `test_03`（`155_54_F_ZX` + `175_27_M_YS`，`129.72 s`），合计 `362.28 s`，评测语音 `304.36 s`，重叠 `4.20 s`，评测字数 `1,419` 字。
   - `ext_talkvid`（2 条，4 位网络说话人）：`ext_01`（`32.52 s`）与 `ext_02`（`32.40 s`），合计 `64.92 s`，评测语音 `40.00 s`，重叠 `1.36 s`，评测字数 `218` 字；参考转写源自干净单路原声 `Qwen3-ASR-0.6B` 审核转写（与 `Chinese-LiPS` 人工真值严格区分标注）。
3. **可控音频加噪**：在 `10`、`5`、`0 dB` 三档按各片段 `reference.json` 标注的有声区间精准计算语音与噪声 RMS 并缩放混音，超幅触发整体安全限幅以保持信噪比并保证削波数 `clipped_samples == 0`。使用按 split 隔离的 MUSAN 噪声（如 `dev`: `0064`/`0232`；`test`: `0841`/`0234`/`0430`）。
4. **可控音画偏移与单人遮挡**：由 `src/voice_final/perturbations.py` 通过流式 FFmpeg 管道生成相对音频偏移 `-1.0`、`-0.5`、`-0.3`、`+0.3`、`+0.5`、`+1.0 s`（对应 25 fps 整帧偏移 `-25`、`-13`、`-8`、`+8`、`+13`、`+25` 帧，实际偏移分别为 `±1.00`、`±0.52`、`±0.32 s`，正值表示画面延后）及左半区说话人 A 两段评测发言实心遮挡变体 `occlude_A`。公共有效评测区间固定为 `[eval_start_s + 1.0, duration_s - 1.0]`。

## 实验结果

| 项目 | 样本、配置或标注版本 | 结果、数量与证据路径 | 状态 |
| --- | --- | --- | --- |
| Chinese-LiPS 数据获取与双人合成 | `scripts/download_open_data.py` + `configs/dataset_v1.yaml` | 下载并校验 1,959 条 WAV/FACE；合成 `demo`(1)+`dev`(2)+`test`(3) 共 6 条基准视频及 `reference.json`，详见 [open_data_manifest.json](file:///home/liudc/Lesson_Project/voice_final/data/raw/open_data_manifest.json) | 已完成 |
| dev/test/demo 说话人隔离与时长统计 | `scripts/build_dataset_and_perturbations.py` | 11 位说话人在 `demo`/`dev`/`test` 严格互斥（`Speaker-disjoint=True`）；总评测语音 `568.72 s`（含重叠 `8.36 s`）、`2,616` 人工参考字 | 已完成 |
| SNR、视频偏移与遮挡的实测核验 | `scripts/verify_perturbations.py` | 8 条片段全量变体通过核验（`all_passed: true`）：全部音频实测 SNR 误差 `0.0000 dB`、削波 `0`、时长差 `0.0 s`；抽检 `demo_01`/`dev_01`/`test_01` 帧滞后与设定偏移 `±8/±13/±25` 帧完全一致；全部遮挡半区像素标准差降至 `1.247`（可见半区 `50.1–76.7`）。详见 [verification_report.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage02_data/verification_report.json) 与 [perturbation_verify.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage02_data/perturbation_verify.png) | 已完成 |
| TalkVid 中文跨域外部验证样本检查 | `ext_talkvid` (`ext_01`, `ext_02`) | 4 位与 MVP 不重叠的野生中文说话人完成合成（`64.92 s`，各含 `5/0 dB`、+0.5s 偏移与遮挡变体），全部通过自动化核验 | 已完成 |

## 分析与报告素材

- **关键发现 1（`val.zip` 目录层级差异）**：`BAAI/Chinese-LiPS` 的 `meta_valid.csv` 路径前缀包含 `<TOPIC>/`（如 `JKYS/139_27_F_JKYS/...`），而 `val.zip` 实际解压目录直接为 `val/<speaker_id>/...`（无主题目录层）。`dataset_builder.py` 已通过 `_resolve_chinese_lips_file` 自动兼容两种路径。
- **关键发现 2（人脸中心偏移）**：`Chinese-LiPS` 原始 1280×720 画面中不同说话人水平位置并不居中（抽查 `127_21_M_KJ` 中心在 `cx=808.4 px`，`175_27_M_YS` 在 `cx=606.1 px`）。直接静态居中裁剪 `640×720` 会切偏人脸，改用 S3FD 单帧估计中心后再裁剪后，所有说话人在拼图中均保持正中清晰（见 [perturbation_verify.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage02_data/perturbation_verify.png)）。

## 遇到的问题与解决方案

| 日期 | 现象和复现条件 | 原因或证据 | 方案与验证结果 | 后续影响 |
| --- | --- | --- | --- | --- |
| 2026-12-03 | `Chinese-LiPS` `meta_valid.csv` 路径在 `val_extracted/` 下找不到文件 | `val.zip` 内部目录省略了 `<TOPIC>` 一级目录，且直接 `val_extracted/val/<spk>/...` | 在 `src/voice_final/dataset_builder.py` 中增加 `_resolve_chinese_lips_file()` 回退剥离首级目录，1,959 条素材全部正常读取 | 无需重解压或改动原始 CSV |
| 2026-12-03 | 首次批量生成 `dev_01`（118.8 s, 2,970 帧）干扰视频时进程被 SIGKILL（exit 137） | `frames_cache` 将 2,970 帧 1280×720 BGR 未压缩数组常驻内存（约 8.2 GiB），叠加遮挡复制副本超过 WSL2 13 GiB 内存上限 | 将 `src/voice_final/perturbations.py` 与 `scripts/verify_perturbations.py` 改为逐帧流式读写与 `ffmpeg rawvideo` 管道编码，峰值内存降至常数级（< 200 MB），全量 8 条片段及变体一次跑通并通过核验 | 后续 Stage 03/04 批量处理长视频同样遵守流式读取原则 |
