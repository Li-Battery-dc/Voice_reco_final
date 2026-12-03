# 02 准备中文数据、标注和干扰条件

计划时间为 2026 年 12 月 3–7 日。当前状态：**已完成**（2026 年 12 月 3 日完成开源双层中文数据集构建、真实对话课堂 Demo 升级及全量干扰自动化核验）。

## 目的与核心论证

采用「双层开源评测设计」（不依赖自录或需要漫长人工审批的受限语料）：
1. **第一层：受控分屏合成消融基准（`BAAI/Chinese-LiPS` + `MUSAN`）**——类比 `LibriMix` / `LRS2-2mix` 的标准研究范式，利用单人干净语料合成说话人严格不重叠、同性别与混性别兼备、含精确人工逐字转写和受控重叠的双人对话流，专门用于回答信噪比、音画偏移量与局部遮挡下的定量变化规律。
2. **第二层：真实中文双人互动对话基准（`BAAI/Emotiontalk`）与跨域验证**——解锁 `BAAI/Emotiontalk` 后流式抽取同一房间对向双机位录制的真实自然对话（自带实时时间戳、真实情感互动与自然打断重叠），彻底解决单人拼接 Demo 语义/构图割裂的问题，用于升级**课堂展示 Demo（`demo_et_01`）**与真实对话外部验证（`et_real_01/02`）；另保留 `TalkVid` 网播片段用于野生视频域校验。

## 资源

| 资源 | 实际版本 / Commit SHA & 许可 | 可用内容与角色 |
| --- | --- | --- |
| [BAAI/Chinese-LiPS](https://huggingface.co/datasets/BAAI/Chinese-LiPS) | `db96948538811029011eee44602438a26710ecd9`（`val.zip`，`CC BY-NC-SA-4.0`） | **第一层主消融数据源**。仅解压 1,959 条 720p 30fps `FACE/*.mp4` 与 48 kHz `WAV/*.wav`（跳过 `PPT/`），含 11 位说话人及人工校验中文转写，按说话人严格不重叠切分 `demo`、`dev` 与 `test`。 |
| [BAAI/Emotiontalk](https://huggingface.co/datasets/BAAI/Emotiontalk) | `adbc17fc944e8cf2873643906160c6ca0259ab61`（`G00001` 流式子集，`CC BY-NC-SA-4.0`） | **第二层真实双人互动数据源 & 课堂展示 Demo 源**。在 Hugging Face 签署自动协议后，通过 `scripts/fetch_emotiontalk_subset.py` 从 `Audio.tar` 与 `Multimodal.tar` 流式截取 `G00001_02`、`G00001_07`、`G00001_08` 三段同房间对向双机位对话（63 条同步 1080×1920 MP4 + 实况时间戳 JSON，无需拉取 36 GB 全包）。 |
| [FreedomIntelligence/TalkVid](https://huggingface.co/datasets/FreedomIntelligence/TalkVid) | `11145b122686d7c4d5f7f9294564dd5b467378a7`（`TalkVid-bench/Chinese`，`CC BY-NC-4.0`） | 野生网播视频域补充验证源（`ext_talkvid`）。选取与 Stage 01 早期样本不重叠的 4 位说话人用于验证复杂网络视频背景下的稳健性。 |
| [FluidInference/musan](https://huggingface.co/datasets/FluidInference/musan) | `3edcfdf89b56dbe6a395ff29f9c29489e03d1321`（`noise/free-sound`，Public Domain） | 从 `ANNOTATIONS` 的 `Background noises` 列表选取 12 条持续环境背景噪声 WAV，按划分互不重叠使用。 |

## 数据、标注与干扰设计

1. **双人对话构建规范与视线一致性**：
   - **`Chinese-LiPS` 受控分屏集**：由 `src/voice_final/dataset_builder.py` 与 `configs/dataset_v1.yaml`（`seed=20261203`）驱动。利用 S3FD 估计正面人脸中心并裁剪 `640×720` 半幅，合成为 `1280×720`、25 fps MP4 与 `16 kHz mono` PCM WAV。开场设 A、B 各一句校准段（`calib_end_s`），评测段包含交替与 1–2 处受控重叠；听众空镜结合局部 5 帧音频最低能量、局部 3 帧嘴部 ROI 最低运动与句首/句尾先验筛选**单帧静音闭口静止帧**，彻底消除静止时段人工周期嘴动。
   - **`Emotiontalk` 真实互动集**：由 `src/voice_final/emotiontalk_builder.py` 驱动。保留同房间双机位原始实时起止时间（`paragraphs.startTime/endTime`）与真值文本（清理 `[over/]`/`[interrupted]` 标记），按人脸高度缩放匹配头肩比例并将双方眼线高度统一对齐到 `36%` 画幅高度，呈现自然连续的面对面访谈体验。
2. **数据划分与实测统计**：
   - **第一层 `Chinese-LiPS`（11 位说话人在 `demo`/`dev`/`test` 严格互斥，`Speaker-disjoint=True`）**：
     - `demo`（`demo_01`，`189_24_F_QC` + `190_20_M_QC`，`F+M`）：`95.00 s`，校准截止 `18.24 s`，评测语音 `75.00 s`，重叠 `1.36 s`，`295` 人工参考字。
     - `dev`（`dev_01` `F+M` + `dev_02` `M+M`，4 位说话人）：合计 `225.20 s`，评测语音 `189.36 s`，重叠 `2.80 s`，`902` 人工参考字。
     - `test`（`test_01` `F+M` + `test_02` `F+F` + `test_03` `F+M`，5 位说话人）：合计 `362.28 s`，评测语音 `304.36 s`，重叠 `4.20 s`，`1,419` 人工参考字。
   - **第二层 `Emotiontalk` 真实双人对话集（含课堂展示新 Demo）**：
     - `demo_real/demo_et_01`（`G00001_02`，课堂展示主样片）：`86.80 s`，校准截止 `7.36 s`，评测语音 `71.52 s`，12 轮真实问答（`404` 人工参考字）。
     - `ext_emotiontalk/et_real_01`（`G00001_07`）：`92.92 s`，校准截止 `13.16 s`，评测语音 `76.56 s`，真实重叠 `1.04 s`，14 轮。
     - `ext_emotiontalk/et_real_02`（`G00001_08`）：`95.32 s`，校准截止 `9.48 s`，评测语音 `79.72 s`，13 轮。
   - **野生网播补充 `ext_talkvid`**：`ext_01`、`ext_02`（4 位说话人，`64.92 s`，评测语音 `40.00 s`，重叠 `1.36 s`，`218` 字，转写源自干净单路 `Qwen3-ASR-0.6B`）。
3. **可控干扰（流式生成与全量核验）**：为全部片段确定性生成 `10 / 5 / 0 dB` MUSAN 加噪音频、`±0.3 / ±0.5 / ±1.0 s`（25 fps 对应 `±8 / ±13 / ±25` 帧）音画偏移视频及左半区两段评测发言遮挡变体 `occlude_A`。公共有效评测区间固定为 `[eval_start_s + 1.0, duration_s - 1.0]`。

## 实验结果

| 项目 | 样本、配置或标注版本 | 结果、数量与证据路径 | 状态 |
| --- | --- | --- | --- |
| Chinese-LiPS 数据获取与双人合成 | `scripts/download_open_data.py` + `configs/dataset_v1.yaml` | 提取 1,959 条 WAV/FACE；合成 `demo`(1)+`dev`(2)+`test`(3) 共 6 条基准视频及 `reference.json`，详见 [open_data_manifest.json](file:///home/liudc/Lesson_Project/voice_final/data/raw/open_data_manifest.json) | 已完成 |
| dev/test/demo 说话人隔离与时长统计 | `scripts/build_dataset_and_perturbations.py` | 11 位说话人在 `demo`/`dev`/`test` 严格互斥（`Speaker-disjoint=True`）；`dev+test` 评测语音 `493.72 s`（含重叠 `7.00 s`）、`2,321` 人工参考字 | 已完成 |
| SNR、视频偏移与遮挡的实测核验（第一层 + TalkVid） | `scripts/verify_perturbations.py` | 8 条片段全量变体通过核验（`all_passed: true`）：实测 SNR 误差 `0.0000 dB`、削波 `0`、`demo_01`/`dev_01`/`test_01` 帧滞后与 `±8/±13/±25` 帧一致、遮挡标准差 `1.247`。详见 [verification_report.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage02_data/verification_report.json) 与 [perturbation_verify.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage02_data/perturbation_verify.png) | 已完成 |
| EmotionTalk 真实对话子集与新 Demo 验证 | `scripts/fetch_emotiontalk_subset.py` + `scripts/build_emotiontalk_clips.py` | 流式拉取 3 段真实对话（63 条 MP4）；建成 `demo_et_01` 与 `et_real_01/02` 及其全量干扰变体且全部校验通过（`all_passed: true`）。详见 [emotiontalk_manifest.json](file:///home/liudc/Lesson_Project/voice_final/data/raw/emotiontalk/emotiontalk_manifest.json)、[emotiontalk_verification_report.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage02_data/emotiontalk_verification_report.json) 与 [emotiontalk_verify.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage02_data/emotiontalk_verify.png) | 已完成 |

## 分析与报告素材

- **为什么保留“双层设计”**：`Chinese-LiPS` 单人拼接虽然画面构图/语义不如真实对话自然，但它提供 11 位互不重叠说话人的可控性别组合与标准朗读参考转写，是严谨做声噪与失同步曲线消融的基座；而 `Emotiontalk` 同房间双机位对话提供自然问答语境、情绪波动和自然画面质感，是课堂演示与真实场景外部验证的理想载体。两者互补，分别解决「定量可控」与「场景真实」。
- **关键工程发现**：① `Chinese-LiPS` `val.zip` 解压目录省略了 `meta_valid.csv` 中的 `<TOPIC>/` 前缀；② `Chinese-LiPS` 与 `Emotiontalk` 原生人脸位置均存在左右偏移（需 S3FD 居中 + 眼线高度对齐）；③ 36 GB 规模的 `Emotiontalk` 可通过流式 `tarfile` 读取在约 85 MB 流量内精确截取 `G00001` 所需对话，避免大包下载与本地存储浪费。

## 遇到的问题与解决方案

| 日期 | 现象和复现条件 | 原因或证据 | 方案与验证结果 | 后续影响 |
| --- | --- | --- | --- | --- |
| 2026-12-03 | `Chinese-LiPS` `meta_valid.csv` 路径在 `val_extracted/` 下找不到文件 | `val.zip` 内部目录省略了 `<TOPIC>` 一级目录，直接为 `val/<spk>/...` | 在 `src/voice_final/dataset_builder.py` 中增加 `_resolve_chinese_lips_file()` 回退剥离首级目录，1,959 条素材全部正常读取 | 无需重解压或改动原始 CSV |
| 2026-12-03 | 首次批量生成 `dev_01`（118.8 s, 2,970 帧）干扰视频时进程被 SIGKILL（exit 137） | 整片未压缩 1280×720 BGR 帧缓存叠加副本超过 WSL2 13 GiB 内存上限 | 将 `perturbations.py`、`emotiontalk_builder.py` 与校验脚本改为逐帧流式读写与 `ffmpeg rawvideo` 管道编码，峰值内存降至常数级（< 200 MB） | Stage 03/04 长视频处理沿用流式读取 |
| 2026-12-03 | `Multimodal.tar` 流式抽取在遇到目录头 `Multimodal/mp4/G00002` 时提前退出导致 0 个 MP4 提取 | `Multimodal.tar` 将全部目录头（`isfile=False`）排在文件体之前 | 在 `fetch_emotiontalk_subset.py` 中限定仅在 `m.isfile()` 时触发跨组停止条件，成功流式提取 63/63 条目标 MP4 | 避免下载 21.3 GB 整包 |
| 2026-12-04 | 阶段 03 `dev_02` 联调发现 `LR-ASD` 对说话人 B 静默期打分高于说话期（分差 `-1.32`），同步相关性被偏置到 `-0.40 s` | 原 `_make_idle_pingpong(win_frames=15)` 对 `168_27_M_DZJZ` 选中了含张嘴动作的 0.60 s 滑窗做来回循环，静止期形成 ~0.89 Hz 虚假口型震荡 | 将 `_make_idle_pingpong` 改为按局部能量 + 局部嘴动 + 句端先验挑选单帧静音闭口静止帧，重跑 `build_dataset_and_perturbations.py` 与 `verify_perturbations.py` 全量通过（`all_passed: True`），且 `dev_02` 说话人 B `LR-ASD` 动静分差恢复至 `+4.91`（A 为 `+5.53`） | 修复全 Tier 1 划分（含 `test_01..03`）隐含视觉伪影，保持音轨与 `reference.json` 时间戳完全不变 |
