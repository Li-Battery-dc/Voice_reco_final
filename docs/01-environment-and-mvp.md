# 01 核验模型与端到端最小链路

计划时间为 2026 年 12 月 3–6 日。当前状态：**已完成**（2026 年 12 月 3 日本地验证通过）。

## 运行环境与硬件核验

- **操作系统与 CPU/内存**：WSL2 Ubuntu 22.04.5 LTS（Kernel `6.6.87.2-microsoft-standard-WSL2`），Intel Core Ultra 7 255HX（12 vCPUs），WSL2 内存 13 GiB（+ 4 GiB swap），可用磁盘 672 GiB。
- **GPU 与驱动**：NVIDIA GeForce RTX 5060 Laptop GPU（8151 MiB VRAM，Blackwell `sm_120`），Driver `617.42` / CUDA UMD `13.4`。
- **云端退路**：已迁移 `.agents/skills/colab-operator/SKILL.md`，在显存或内存不足时通过 `colab --gpu L4` 扩展。
- **软件栈（`.venv`，Python 3.11.15）**：`torch==2.11.0+cu130`、`torchaudio==2.11.0`、`torchvision==0.26.0`、`qwen-asr==0.0.6`、`transformers==4.57.6`、`accelerate==1.12.0`、`pyannote.audio==4.2.0`、`torchcodec==1.0.0`、`scenedetect==0.6.2`、`opencv-python-headless==5.1.0.95`、`numpy==2.3.5`、`ffmpeg 7.1.1`（含 `ass` 与 `Noto Sans CJK SC` 字体）。

## 资源与实际版本

| 资源 | 实际版本 / Commit SHA | 获取方式与验证状态 |
| --- | --- | --- |
| `Qwen/Qwen3-ASR-0.6B` | `5eb144179a02acc5e5ba31e748d22b0cf3e303b0`（`bfloat16`） | HF 公开直拉，在 `.venv` 中与 `pyannote.audio 4.2.0` 共存无冲突。 |
| `Qwen/Qwen3-ForcedAligner-0.6B` | `c7cbfc2048c462b0d63a45797104fc9db3ad62b7`（`bfloat16`） | HF 公开直拉，汉字逐字对齐（char-level），实测对齐覆盖率 `96/96 = 1.0000`。 |
| `pyannote/speaker-diarization-community-1` | `3533c8cf8e369892e6b79ff1bf80f7b0286a54ee` | HF 账号已接受协议并用本地 `~/.cache/huggingface/token` 鉴权通过；同时导出 `standard` 与 `exclusive_speaker_diarization`。 |
| `Junhua-Liao/LR-ASD` | `1b6dcd2d8fc2895683de6508ec6294ec47d388ca` | 克隆至 `repos/LR-ASD`，使用 `weight/pretrain_AVA.model` 与 S3FD 检测权重 `sfd_face.pth`（86 MB）。 |
| 媒体工具 | `ffmpeg 7.1.1` + `Noto Sans CJK SC` | 验证 ASS 中文字幕烧录与帧提取，无缺字或豆腐块。 |

## 测试与退出条件核验

1. **三路模型与端到端 MVP 实测**：使用两条开源 `FreedomIntelligence/TalkVid` 中文说话人片段（`videovideoA8fi4PhdCoM-scene4_scene1.mp4` 与 `videovideo_m3zx0crioes-scene32_scene1.mp4`）合成 22.4 s 双人交替短片 `data/mvp/mvp_two_speaker.mp4`（A 在左半区、B 在右半区，25 fps `1280×720` + 16 kHz mono WAV），串行运行 Qwen3-ASR、Qwen3-ForcedAligner、pyannote Community-1 与 LR-ASD。
2. **时序粒度与境界抽查**：
   - `Qwen3-ForcedAligner-0.6B` 对中文按**单字**输出时间戳（`src/voice_final/asr_qwen.py` 据标点与停顿将其聚合为 16 个字幕单元，覆盖语音 15.52 s）。
   - `pyannote` 准确识别 2 位说话人（`SPEAKER_00`, `SPEAKER_01`），`standard` 与 `exclusive` 各产出 9 条区间。
   - **关键误差现象记录**：在第一轮转场处 `u_0005 [5.12, 5.28) "因为跟"` 实际属于说话人 A 尾音（`[0.48, 5.48)`），`pyannote` 提前于 `4.92 s` 切给 `SPEAKER_01` 导致纯音频判为 `B`；而同期 `LR-ASD` 经 sigmoid 转换后给出 `av={'A': 0.8727, 'B': 0.6017}`，直观展现了辅助视觉证据在边界处的纠偏潜力。
   - 同时也观察到 `LR-ASD` 原始输出为未归一化的正类 logit（`mvp_full` 区间 `[-3.8939, +5.1864]`），且未说话人物若使用低能量说话帧做空镜循环仍可能因共享音轨而获得偏高分数（左脸 Turn B 均值 `+1.850`，右脸 Turn A 均值 `+0.322–+0.600`），这验证了阶段 02 需提取闭口静止帧、阶段 03 需做分面归一化与独立嘴部运动校验的必要性。
3. **退化与回退验证**：
   - `--audio-only` 模式跳过视频流读取，纯音频完成 `SPEAKER_00/01` 切分并生成完整 `[A]`/`[B]` `.ass`/`.srt` 字幕与中间 JSON（16/16 单元）。
   - `mvp_one_face_masked.mp4` 遮挡右侧说话人 B 全部人脸后，`LR-ASD` 仅追踪到左侧 `face_00`（559 帧），不崩溃且管线仍成功产出完整的 16 单元 `[A]`/`[B]` 硬字幕视频 `outputs/stage01_mvp/mvp_masked_face_subtitled.mp4`。

## 实验结果

| 测试 | 输入与运行命令 | 环境、耗时和峰值资源 | 输出或证据 | 状态 |
| --- | --- | --- | --- | --- |
| Qwen3-ASR 与 ForcedAligner（22.4 s 样片） | `.venv/bin/python scripts/run_mvp.py --clip-id mvp_01 --condition-id mvp_full --video data/mvp/mvp_two_speaker.mp4 --audio data/mvp/mvp_two_speaker.wav --ref-json data/mvp/mvp_reference.json --out-dir outputs/stage01_mvp` | RTX 5060 (`bfloat16`)；ASR 加载 `6.33 s`、推理 `3.61 s`、峰值显存 `1789.16 MB`；Aligner 缓存后加载 `6.35 s`（首次含下载 `136.57 s`）、推理 `0.22 s`、峰值显存 `1941.17 MB` | [mvp_full_bundle.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage01_mvp/mvp_full_bundle.json)（16 单元，96/96 字对齐） | 已完成 |
| pyannote Community-1 | 同上流水线调用 `src/voice_final/diarize_pyannote.py`（`num_speakers=2`） | RTX 5060；加载 `1.46–7.90 s`、推理 `0.91–7.41 s`、峰值显存 `2723.37 MB` | 同上 bundle `diarization_tracks`（9 standard + 9 exclusive） | 已完成 |
| LR-ASD（S3FD + ASD `pretrain_AVA.model`） | 同上流水线调用 `src/voice_final/asd_lrasd.py` | RTX 5060；FFmpeg 预处理 `1.08 s`、加载 `0.21 s`、S3FD 检测 `12.58 s`、ASD 推理 `7.81 s`、峰值显存 `4270.97 MB`；进程峰值 RSS `4451.06 MB` | 同上 bundle `face_asd_frames`（2 轨迹 1118 帧，pre-smoothing raw logit） | 已完成 |
| 双人字幕 MVP 与双退化检查 | 上述 `mvp_full` + `--audio-only` (`mvp_audio_only`) + 遮挡半脸 (`mvp_masked_face`) | 遮挡样例仅检出 1 条人脸轨迹（559 帧），纯音频跳过视频（0 轨迹），均正常输出 16 条字幕 | [mvp_full_subtitled.mp4](file:///home/liudc/Lesson_Project/voice_final/outputs/stage01_mvp/mvp_full_subtitled.mp4)、[frame_success_A.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage01_mvp/frame_success_A.png)、[frame_success_B.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage01_mvp/frame_success_B.png)、[frame_masked_fallback.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage01_mvp/frame_masked_fallback.png) | 已完成 |
| 真实互动对话 Demo 升级验证（86.8 s） | `.venv/bin/python scripts/run_mvp.py --clip-id demo_et_01 --condition-id demo_et_01 --video data/benchmark_v1/demo_real/demo_et_01/clean.mp4 --audio data/benchmark_v1/demo_real/demo_et_01/clean.wav --ref-json data/benchmark_v1/demo_real/demo_et_01/reference.json --out-dir outputs/stage01_mvp` | RTX 5060；ASR 加载 `7.37 s` / 推理 `17.34 s` / `2146 MB`；Aligner 加载 `7.30 s` / 推理 `0.44 s` / `2416 MB`（`400/400` 字对齐）；pyannote 加载 `1.67 s` / 推理 `2.74 s` / `2723 MB`；LR-ASD 预处理 `3.15 s` / S3FD `42.10 s` / ASD `22.68 s` / `4271 MB`；RSS `4320.41 MB` | [demo_et_01_bundle.json](file:///home/liudc/Lesson_Project/voice_final/outputs/stage01_mvp/demo_et_01_bundle.json)（Clean CER `0.0397`，50 单元）、[demo_et_01_subtitled.mp4](file:///home/liudc/Lesson_Project/voice_final/outputs/stage01_mvp/demo_et_01_subtitled.mp4)、[demo_et_01_frameA.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage01_mvp/demo_et_01_frameA.png)、[demo_et_01_frameB.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage01_mvp/demo_et_01_frameB.png) | 已完成 |

## 分析与报告素材

- **最耗时步骤**：在已有权重缓存后，单条 22.4 s 视频最耗时的是 S3FD 逐帧人脸检测（`12.58 s`，占全程约 35%），其次是 LR-ASD 多窗推理（`7.81 s`）与 Qwen3-ASR/Aligner 模型冷加载（各约 `6.3 s`）；而 ForcedAligner 推理极快（`0.22 s`）。
- **显存与内存管理**：三组模型串行加载并显式 `gc.collect()` + `torch.cuda.empty_cache()`，峰值显存最高出现在 LR-ASD 阶段 `4.17 GiB`（< 8 GiB 上限），进程峰值 RSS `4.35 GiB`（< 13 GiB WSL2 上限），可在本地 RTX 5060 稳定跑通。
- **截图与日志证据**：初版 22.4 s MVP 成功帧（[frame_success_A.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage01_mvp/frame_success_A.png)、[frame_success_B.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage01_mvp/frame_success_B.png)）与遮挡回退帧（[frame_masked_fallback.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage01_mvp/frame_masked_fallback.png)）验证了 `Noto Sans CJK SC` 渲染；升级后的 `BAAI/Emotiontalk` 86.8 s 真实对话 Demo（[demo_et_01_frameA.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage01_mvp/demo_et_01_frameA.png)、[demo_et_01_frameB.png](file:///home/liudc/Lesson_Project/voice_final/outputs/stage01_mvp/demo_et_01_frameB.png)）实现了同房间自然灯光、对齐眼线与 3.97% Clean CER。同时也观察到两处关键 Stage 03 设计动机：① 短停顿单字句 `u_0007 [10.80, 10.84) "呢？"`（40 ms）因落入 pyannote 轨道间隙被标为 `UNK`；② 情绪活跃的听众 A 在 B 发言时（`t_004`、`t_008`）仍从共享音轨的 `LR-ASD` 获分 `+1.04..+1.47`，说明阶段 03 必须加入独立嘴部运动同步校验与分面基线校准。

## 遇到的问题与解决方案

| 日期 | 现象和复现条件 | 原因或证据 | 方案与验证结果 | 后续影响 |
| --- | --- | --- | --- | --- |
| 2026-12-03 | 先导入 `qwen_asr` 后再导入 `LR-ASD` 报 `ModuleNotFoundError: No module named 'model.faceDetector'; 'model' is not a package` | `qwen_asr` 依赖 `nagisa`，导入时在 `sys.modules` 注册 `nagisa/model.py`；且 PEP 420 规则下常规模块 `model.py` 优先级高于无 `__init__.py` 的命名空间目录 `repos/LR-ASD/model` | 在 `src/voice_final/asd_lrasd.py` 的 `_ensure_lrasd_imports()` 中暂存并清理冲突的 `sys.modules['model']` 与 `sys.path` 中的 `nagisa` 路径后再导入 `LR-ASD` 并缓存引用，随后恢复现场 | 无需改写第三方库源码即可在单环境兼容运行 |
| 2026-12-03 | `S3FD` 调用 `box_utils.nms_` 时在 NumPy 2.3.5 下兼容风险及 `s3fd/__init__.py` 在非仓库根目录调用 `gdown --id` 失败 | 上游 `box_utils.py:38` 使用已废弃的 `np.int`；`s3fd/__init__.py` 用相对路径检查 `model/faceDetector/s3fd/sfd_face.pth` 且 `gdown` 5.x 取消了 `--id` | 权重用 `.venv/bin/gdown <id>` 预下载；封装层替换为整数类型的 `_nms_safe`，导入前临时切换工作目录至 `repos/LR-ASD`，并使用 `weights_only=False` 显式加载 | 彻底消除 NumPy 2.x 与 PyTorch 2.11 兼容隐患 |
| 2026-12-03 | 上游 `Columbia_test.py:211` 长度对齐存在帧/秒单位混用 | 上游写成 `min((audioFeature.shape[0] - %4)/100, videoFeature.shape[0])` 未将 25 fps 视频帧数除以 `25.0` | 在 `src/voice_final/asd_lrasd.py` 中修正为 `video_feat_arr.shape[0] / 25.0`，并跳过 5 帧移动平均与 1 位小数四舍五入，直接输出原始逐帧 logit | 保证阶段 03 获取无失真逐帧视觉得分 |
| 2026-12-03 | 非说话时段使用纯音频能量最低窗截取 `TalkVid` 片段做循环，仍录得较高 `asd_score` | 5 秒网络切片全段口型活动较密集，且 `LR-ASD` 联合使用同一段共享音轨，静止微动也会受他人口语音激活 | 在阶段 02 改用 `Chinese-LiPS` 含句首/句尾闭口静止段并叠加嘴部像素运动过滤筛选空镜帧；阶段 03 按 `docs/03` 引入独立嘴部运动度与分面基线校准 | 避免阶段 03 出现假阳性视觉辅助信号 |
