# 噪声与音画失同步下的中文双人说话人归属转写

> 清华大学自动化系《智能语音处理》（2026 秋）期末大作业  
> 主线：以语音为主线（`Qwen3-ASR 0.6B` + `ForcedAligner 0.6B` + `pyannote Community-1`），融合视觉活跃说话人线索（`LR-ASD`）与独立嘴动同步/遮挡动态门控，输出带时间戳和固定人脸身份标签的中文双人访谈字幕。  
> 拓展 3A：英文 `Whisper-Flamingo`（160 条 LRS3/MuAViC）7 条件噪声、延迟与全黑嘴部遮挡配对对照。

## 核心结论速览

- **中文主线（冻结配置 `configs/fusion_v1.yaml`）**：同一音频条件下三策略严格复用同一份 ASR 文本与字级时间戳。
  - **同步噪声增益**：`test` 0 dB 下固定融合将固定身份字幕贴对率由 `91.69%` 提至 `96.44%`、cpCER 降 `2.94 pp`（`32.97% → 30.03%`）。
  - **失同步与真实脏数据零回退**：在 `test 5 dB + 0.5 s` 偏移与真实对话 `EmotionTalk et_real_02` 意外检出的原生 `−1.08 s` 失同步下，固定融合分别退化 `+1.01 pp` 与 `+3.98 pp`，而冻结动态融合实现全测试集 **`0.00 pp` 最坏回退**，并在 `EmotionTalk` 全集取得三策略最优 cpCER（`11.87%`）与最高贴对率（`99.90%`）。
  - **事后消融与帕累托权衡（P0）**：纯遮挡区门控回退率达 `47/49`（`95.9%`）；定量揭示冻结配置因 $w_{\max}\cdot u_{\mathrm{base}}=0.70\times 0.70=0.49<0.50$ 偏保守的根因，去掉 $u_{\mathrm{base}}$ 折扣并在保留双门控下取 $w_{\max}=0.60$ 可将联合同步带噪收益由 `+0.38 pp` 提至 `+2.64 pp`（同时恪守科研纪律，保持冻结主结果不变）。
- **拓展 3A 英文 AVSR（P1，160 条配对 / 1,268 词）**：`0 dB` MuAViC Babble 同步将 WER 由 `16.40%` 降至 `10.49%`（`−5.91 pp`），但 `+0.52 s` 偏移即抹去过半增益（`+3.31 pp`），全黑嘴部遮挡完全归零（`16.48%`，`+5.99 pp`）并在个例中干扰原本 0 错的纯音频识别，反向印证显式门控回退的价值。
- **硬件效率剖面**：本地 8 GB RTX 5060 即可完成 86.8 s 中文访谈全链路推理（`RTF ≈ 1.02`，峰值显存 `4.27 GB`）；批量特征提取中 **S3FD 人脸检测占 72.0% 总耗时**，而非语音骨干模型。

---

## 项目目录结构

```text
voice_final/
├── README.md                          # 项目总说明（本文件）
├── pyproject.toml                     # Python 3.11 依赖声明
├── configs/
│   ├── dataset_v1.yaml                # Tier 1 数据构建与扰动配置
│   ├── fusion_v1.yaml                 # Stage 03 dev 冻结融合参数（中文主实验唯一配置）
│   ├── stage05_avsr.json              # 拓展 3A 英文首轮配置
│   └── stage05_avsr_ext.json          # 拓展 3A 英文 7 条件扩展配置（含 Babble 与全黑遮挡）
├── src/voice_final/                   # 核心算法库
│   ├── asr_qwen.py                    # Qwen3-ASR 0.6B + ForcedAligner 封装
│   ├── diarize_pyannote.py            # pyannote Community-1 双轨切分封装
│   ├── asd_lrasd.py                   # S3FD 追踪 + LR-ASD 解耦缓存推理
│   ├── visual_sync.py                 # 独立语音包络-嘴部帧差互相关同步自检
│   ├── fusion.py                      # 防泄漏校准、纯音频/固定/动态三策略融合
│   ├── eval_metrics.py                # CER / cpCER / 固定身份贴对率评测
│   ├── perturbations.py               # 确定性加噪、音画偏移与遮挡生成
│   └── subtitles.py                   # ASS / SRT 字幕生成与 FFmpeg 烧录
├── scripts/
│   ├── run_project.py                 # 【统一命令行入口】聚合常用运行、评测、绘图与报告编译
│   ├── run_mvp.py                     # 单视频端到端中文归属转写与字幕渲染
│   ├── eval_stage04_experiments.py    # 中文主线全量离线评测（CPU）
│   ├── run_stage04_ablation.py        # 补充实验 P0：组件消融与 Safety-Gain 帕累托分析（CPU）
│   ├── plot_stage04_figures.py        # Stage 04 论文级对比图绘制
│   ├── plot_stage05_figures.py        # Stage 05 7 条件配对 WER 对比图绘制
│   ├── plot_architecture_diagram.py   # 报告系统架构图与 Demo 预览拼图绘制
│   ├── summarize_system_efficiency.py # 阶段 01-05 跨硬件效率/显存/CU 总账汇总
│   └── ...                            # 数据构建、Colab 监督器与各阶段辅助脚本
├── report/
│   ├── main.tex                       # XeLaTeX 报告源码（提交前请在 \author 处填姓名学号）
│   ├── voice_final_report.pdf         # 编译完成的 10 页最终 PDF 报告
│   └── figures/                       # 报告专用架构图与 Demo 预览拼图
├── docs/
│   ├── README.md                      # 阶段 01-06 执行总览与追踪索引
│   ├── 01-environment-and-mvp.md      # 各阶段实验记录、配置、结果与排错详单（01-06）
│   ├── ...
│   └── ppt-outline.md                 # 课堂展示 PPT 完整制作思路大纲（14 主片 + 2 备片）
└── outputs/                           # 各阶段可追溯指标、图表、缓存摘要与 4 条展示 Demo 视频
```

---

## 统一入口快速使用（`scripts/run_project.py`）

环境使用本地 `.venv`（Python 3.11 + PyTorch 2.11 + CUDA 13.0）：

```bash
# 查看全部子命令与交付物清单核验
.venv/bin/python scripts/run_project.py --help
.venv/bin/python scripts/run_project.py inventory

# 1. 单视频端到端中文归属转写与硬字幕渲染（支持 --audio-only）
.venv/bin/python scripts/run_project.py mvp -- \
  --clip-id demo_et_01 --condition-id demo_et_01 \
  --video data/benchmark_v1/demo_real/demo_et_01/clean.mp4 \
  --audio data/benchmark_v1/demo_real/demo_et_01/clean.wav \
  --out-dir outputs/stage01_mvp

# 2. 基于离线缓存秒级复现中文主表、P0 消融与全部图表（纯 CPU）
.venv/bin/python scripts/run_project.py stage03-checks
.venv/bin/python scripts/run_project.py eval-zh
.venv/bin/python scripts/run_project.py ablation-zh
.venv/bin/python scripts/run_project.py plot-zh
.venv/bin/python scripts/run_project.py plot-en
.venv/bin/python scripts/run_project.py efficiency

# 3. 重新绘制架构图并用本机 XeLaTeX 编译最终 PDF 报告
.venv/bin/python scripts/run_project.py build-report
```

---

## 核心交付物与展示 Demo 索引

| 交付物 | 路径 | 说明 |
| --- | --- | --- |
| **PDF 作业报告（9 页正文 + 1 页附录）** | `report/voice_final_report.pdf` | 本机 XeLaTeX 编译，黑白灰学术风格，含 7 图 5 表（提交前在 `report/main.tex` 填入姓名学号重编） |
| **PPT 制作思路大纲** | `docs/ppt-outline.md` | 14 页主片 + 2 页备用片逐页内容、素材路径与 Demo 播放编排 |
| **中文 Demo 1（24 s）** | `outputs/stage04_exp/demos/demo1_noisy_visual_rescue.mp4` | `test_02 0 dB` 强噪下视觉挽回错归属 |
| **中文 Demo 2（26 s）** | `outputs/stage04_exp/demos/demo2_desync_occlude_fallback.mp4` | `test_01 5 dB + 0.5 s` 人工失同步下固定融合翻车与动态安全回退 |
| **中文 Demo 3（28 s）** | `outputs/stage04_exp/demos/demo3_real_dialogue_showcase.mp4` | `EmotionTalk et_real_02 0 dB` 真实互动与原生 `−1.08 s` 偏移防护 |
| **英文 Demo（5.36 s）** | `outputs/stage05_ext/colab-20261205-120650/result/author_demo.mp4` | Whisper-Flamingo `−5 dB` babble 纯音频 vs 音视频对比 |

---

## 数据集与模型许可说明

本项目全部使用公开开源模型与数据集，按各自许可协议用于学术课程作业：
- **模型**：`Qwen/Qwen3-ASR-0.6B`、`Qwen/Qwen3-ForcedAligner-0.6B`、`pyannote/speaker-diarization-community-1`（HF 鉴权协议）、`Junhua-Liao/LR-ASD`、`Whisper-Flamingo` + `AV-HuBERT`。
- **数据**：`BAAI/Chinese-LiPS`（CC BY-NC-SA 4.0）、`BAAI/EmotionTalk`（CC BY-NC-SA 4.0）、`FreedomIntelligence/TalkVid`（CC BY-NC 4.0）、`MUSAN`（Public Domain）、`LRS3/MuAViC` 英文测试子集（CC BY 4.0）。原始受限媒体与本地 Hugging Face 凭据均保留于本地且不纳入公开分发。
