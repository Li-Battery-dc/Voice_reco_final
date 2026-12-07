# 05 拓展 3A 英文 AVSR 复现

计划时间为 2026 年 12 月 11–12 日。**已完成**。2026 年 12 月 5 日在 Colab L4 完成作者示例复现和 160 条独立评测片段的成对对照，已回传数据清单、预测、资源记录和课堂备用 Demo。

## 目的与核心论证

用作者发布的推理代码和权重验证能否在英文带噪语音中观察到音视频识别的收益，再看视频偏移或遮挡如何改变结果。中文主线回答「谁说的」，本阶段回答「说了什么」。两个任务的改进分别统计。

## 资源

| 资源 | 用途 |
| --- | --- |
| [Whisper-Flamingo 论文](https://arxiv.org/abs/2406.10082) | 理解门控交叉注意力、带噪实验及原作者对照。 |
| [源码、检查点与作者演示](https://github.com/roudimit/whisper-flamingo) | 优先跑同一配置系列的英文纯音频及音视频权重，核对尺寸、训练数据和带噪微调设置。记录 AV-HuBERT、视频预处理与其他依赖。若本地 RTX 5060 (8 GB) 显存或内存紧张，可使用 Colab L4 (24 GB) 运行。 |
| [作者发布的 MuAViC 英文测试包](https://data.csail.mit.edu/public-release-sls/whisper-flamingo/muavic.tar.gz)与[原始 LRS3 说明](https://mmai.io/datasets/lip_reading/) | 使用包内的 `test.tsv`、`test.en`、单路音频及已对齐的嘴部 ROI。LRS3 数据说明采用 CC BY 4.0 并保留原始视频权利归属。 |
| [FreedomIntelligence/TalkVid](https://huggingface.co/datasets/FreedomIntelligence/TalkVid)（CC BY-NC 4.0，修订 `11145b122686d7c4d5f7f9294564dd5b467378a7`） | 英文视频清单可公开下载，`test_language.json` 提供语种、来源和画面质量等字段。缺少与各片段配套的独立参考转写，保留为域外展示候选。 |

## 实验设计与退出条件

1. 跑通作者示例，记录模型版本、下载来源、实际音视频输入、耗时和峰值资源。作者演示运行成功与完成对照实验分别登记。
2. 在成对样本上比较匹配尽可能一致的纯音频与音视频检查点。核对大小、训练设置、音轨、解码和文本规范化。如存在检查点设置差异，在结果中列明；对照结果按模型组比较，模态因果结论以能控制的变量为限。
3. 最小比较包含干净同步、带噪同步、带噪且画面偏移或遮挡。固定音频时复用纯音频结果记录，按同一参考计算 WER。若追加多个条件，记录每个片段的 SNR、偏移量和覆盖时间。
4. 报告核心内容是预训练推理对照的复现范围。小样本的 WER 与失败例用来验证现象，文献中的基准分数单独引用。到本阶段截止时按已获得的证据整理。

## 冻结配置与复现入口

- 作者示例沿用原始 `0gks6ceq4eQ/00007`、预处理嘴部和作者提供的 LRS3 babble，分别复核原声与 `−5 dB`。参考文本来自同名的 `test.en` 条目。该讲者所属视频与作者提供的第二条演示视频一同从正式集合排除。
- 正式集合从 `test.tsv` 的 1,321 条记录按种子 `3407` 和片段 ID 的 SHA-256 排序，每个 TED/TEDx 源视频取至多一条。固定 160 条，要求音轨长度 1–30 秒且 ROI 至少 25 帧。以作者 `test.en` 为参考。三个 MUSAN 环境底噪文件及偏移量见 [stage05_avsr.json](../configs/stage05_avsr.json)。测试用全片 RMS 混到 `0 dB`，画面延迟 `13 / 25 = 0.52 s`，前 13 帧以首帧补齐。同步与延迟条件复用逐样本相同的带噪音轨和纯音频预测。
- 比较作者发布的 `whisper_en-x_small.pt` 与 `whisper-flamingo_en-x_small.pt`。两者的 Whisper 骨干规模均为 Small，音视频模型额外使用 AV-HuBERT 和门控交叉注意力。统一 English 转写、beam 1、FP16 解码和 Whisper `EnglishTextNormalizer`。WER 按全部参考词微平均，以源视频为单位配对 bootstrap 报告差值区间。
- [推理入口](../scripts/run_stage05_avsr.py)支持 `--preflight` 和 `--pilot`。本地提交命令为 `bash scripts/launch_stage05_colab.sh`。它打包代码与噪声，生成 `outputs/stage05_cloud/job.json`，由 [Colab 通用监督器](../scripts/colab_gpu_supervisor.py)申请 L4。[云端入口](../scripts/run_stage05_colab.sh)负责环境、冒烟、正式实验和结果打包。[本地验证](../scripts/collect_stage05_colab.py)检查预测覆盖和视频流。
- 本地输入校验通过 160 条。实测 ROI 均为 25 fps、96×96，152 条帧数与 TSV 一致，8 条实际比 TSV 多一帧。正式推理使用原视频解出的实际帧数，逐条核对媒体读取和条件配对。

## Colab 运行与恢复

监督器使用作业 JSON 定义 GPU 类型、算力余额下限、上传包、远端命令、检查时间、检查点文件和本地验收命令。通用入口为 `.venv/bin/python scripts/colab_gpu_supervisor.py launch <job.json>`。远端命令在解包目录运行，通过 `status` 写入阶段，终止时打包 `results.tar.gz`。监督器记录 `supervisor.json`，每次申请前核验剩余 CU，Stage 05 沿用 Stage 04 的 50 CU 下限。

L4 分配阶段使用有上限的退避重试。成功提交后约 10 分钟触发首次一次性检查，未结束时到下一预计时间再查。定时检查只回传新增的已写完预测，用本地 `checkpoint.tar.gz` 保存最近一次已回传状态。若 Colab 回收实例，最多重新申请两次。恢复时核对数据、权重和噪声 SHA-256，以及每条旧预测的波形和参考文本。回收前尚未回传的计算需要补跑。最终结果与 Demo 保存并通过本地验收后才释放对应会话。

会话 `voice-stage05` 于 02:06:43 提交。首次检查实际于 02:17:53 启动，02:18:04 验收通过，02:18:08 确认停机（北京时间）。本次完成一次定时检查，Colab 没有回收或重启实例。监督器的增量回传与续跑另外通过本地模拟检查。Colab 余额从 102.47 CU 降至 102.06 CU，停机后服务端显示 0 个活动会话。提交与退避见 [launcher.log](../outputs/stage05_cloud/launcher.log)，回传和释放见 [supervisor.json](../outputs/stage05_cloud/supervisor.json) 与 [停机后额度](../outputs/stage05_cloud/colab_usage_after.txt)。

## 实验结果

### 作者示例本地验证

使用 `/tmp/voice-stage05-compat/bin/python scripts/run_stage05_avsr.py --author-demo-cpu --data data/raw/whisper_flamingo --noise-dir data/raw/musan_noise/noise/free-sound --models data/raw/whisper_flamingo/models --output outputs/stage05_local_smoke/official` 完成作者提供的 LRS3 样例。环境为 Python 3.10.12、Torch 2.5.1 CPU、FP32、beam 1。两组权重均无缺失键。计入模型加载，纯音频组 2.27 秒，音视频组 13.89 秒，进程峰值 RSS 6,019 MiB。

| 作者示例条件 | 参考词数 | 纯音频 WER | 音视频 WER |
| --- | ---: | ---: | ---: |
| 干净同步 | 14 | 0.0%（0 词错误） | 0.0%（0 词错误） |
| 同步、−5 dB LRS3 babble | 14 | 78.6%（11 处替换） | 7.1%（1 处替换） |

[逐条件预测](../outputs/stage05_local_smoke/official/author_demo.json)、[资源记录](../outputs/stage05_local_smoke/official/resources.json)、[权重 SHA-256](../outputs/stage05_local_smoke/model_sha256.txt)与[课堂备用 Demo](../outputs/stage05_local_smoke/official/author_demo.mp4)已保存。视频为 5.36 秒，含原样例画面、同一带噪音轨和两组预测，适合附加一页解释英文识别任务。作者选出的这条样例用于链路核验，正式子集另行报告。

### 正式 L4 对照

作者示例和三条评测片段先在 L4 通过冒烟，随后跑完 160 条正式片段。正式集逐条件各有 1,268 个规范化参考词，语音总长 380.8 秒。表内误差分解按替换、插入、删除排列，区间采用 5,000 次按片段配对的 bootstrap。

| 条件 | 纯音频 WER（S/I/D） | 音视频 WER（S/I/D） | 音视频相对纯音频的差值（百分点，95% CI） | 音视频优于 / 劣于 / 等于纯音频的片段数 |
| --- | ---: | ---: | --- | ---: |
| 干净同步 | 1.18%（8/0/7） | 1.10%（7/0/7） | −0.08 [−0.42, +0.25] | 3 / 2 / 155 |
| 0 dB 带噪同步 | 5.84%（50/12/12） | **3.23%（31/2/8）** | **−2.60 [−4.36, −1.04]** | 17 / 3 / 140 |
| 0 dB 带噪、视频延迟 0.52 秒 | 5.84%（复用同步组） | 3.86%（31/7/11） | −1.97 [−3.48, −0.70] | 13 / 2 / 145 |

- **资源与版本。** NVIDIA L4，驱动 `580.82.07`，Python `3.10.22`，Torch `2.5.1+cu124`。正式组的模型加载与推理分别耗时 69.72 秒（音频）和 181.79 秒（音视频），峰值已分配显存分别为 1,018 和 2,502 MiB，进程峰值 RSS 为 6,701 MiB。两组权重均无缺失键。Whisper-Flamingo 修订 `a0e7e47`、AV-HuBERT `e8a6d42`、Fairseq `272c4c5`。完整标识和下载摘要见 [资源记录](../outputs/stage05_cloud/colab-20261205-021802/result/resources.json)、[包版本](../outputs/stage05_cloud/colab-20261205-021802/result/python_packages.txt)及[输入与权重 SHA-256](../outputs/stage05_cloud/colab-20261205-021802/result/input_sha256.txt)。
- **复核与产物。** 逐片重新计算 WER，和汇总中各组的 S/I/D 一致。本地和 L4 的 160 个片段 ID 完全一致，各条件的音频 SHA-256 一致，带噪失同步逐片复用带噪同步的纯音频预测。见 [完整汇总](../outputs/stage05_cloud/colab-20261205-021802/result/summary.json)、[清单](../outputs/stage05_cloud/colab-20261205-021802/result/manifest.json)、[逐片预测](../outputs/stage05_cloud/colab-20261205-021802/result/scored_predictions.json)和[运行日志](../outputs/stage05_cloud/colab-20261205-021802/run.log)。
- **L4 演示。** 作者示例的四条输出与本地 CPU 冒烟一致。已在停机前回传 [课堂备用 Demo](../outputs/stage05_cloud/colab-20261205-021802/result/author_demo.mp4)，并验证视频含有效音频流和视频流。

## 分析与报告素材

- [原论文表 4](https://arxiv.org/html/2406.10082v3)的 En-X Small 模型组在干净英语转写上均为 2.0% WER，0 dB MuAViC babble 下为 17.3%（音频）和 10.7%（音视频）。本阶段采用 LRS3 子集、MUSAN 环境底噪、beam 1 与 Whisper 英文规范化，另加受控视频延迟。论文数字只用于说明原实验设置和方向。
- **同步画面在这组底噪下改善转写。** 0 dB 时总错误由 74 降至 41，其中替换少 19 处、插入少 10 处、删除少 4 处。`MvXZzKZ3JYQ/00001` 的 20 个参考词中，纯音频错 5 个，音视频为 0；例如模型把误听的 “the doctor could sound” 恢复为 “doctors had found”。同步条件也有反例，`IWdzrZdRa38/00006` 从 0 处错误变为 3 处，视觉输入改变了原本正确的 “trust the law”。
- **0.52 秒偏移削弱部分样例的收益。** 在相同带噪音轨下，音视频 WER 从 3.23% 升至 3.86%，上升 0.63 个百分点，95% CI 为 [−0.39, +1.67]，还有 4 条片段因偏移减少错误，9 条增加错误，147 条不变。`FKxaL8Iau8Q/00007` 的画面同步时将 “what do we do” 纠正为 “what's the joke”，延迟后重新识别成前者。当前测得的总体变化仍有不确定性，不能外推到其他偏移量、遮挡或音频回退机制。
- **课堂展示定位。** 用作者 Demo 和这张 WER 表说明英文识别拓展的结论。课程答辩重点仍是中文双人归属和动态回退。英文结果补充说明视觉线索也能帮助识别词内容，同时展示受扰后收益的边界。

## 遇到的问题与解决方案

| 日期 | 现象和复现条件 | 原因或证据 | 方案与验证结果 | 后续影响 |
| --- | --- | --- | --- | --- |
| 2026-12-05 | 旧版 Fairseq 构建尝试编译不适用于复现环境的 CUDA 扩展 | 官方子模块 `272c4c5` 的构建受 `CUDA_HOME` 影响 | 使用 `READTHEDOCS=1` 跳过可选扩展，CPU 导入和作者例通过 | Colab 使用相同 Fairseq 版本和 CUDA 版 Torch 2.5.1，冒烟及正式运行通过 |
| 2026-12-05 | Colab 可查询会话与 102.47 CU 余额，申请 L4 的 POST 多次返回 503 | 服务端未给出具体原因，同样的请求表现见 [Colab CLI issue #282](https://github.com/googlecolab/google-colab-cli/issues/282) | WSL 用户服务按间隔重试，02:06 取得 L4 | 正式推理完成，一次性检查成功回传并停机 |
| 2026-12-05 | 加载英文文本规范化和 AV-HuBERT 官方检查点时出现缺包 | 规范化模块引用 `more_itertools`，检查点序列化对象引用 `sentencepiece` | 显式固定两项依赖后，CPU 作者示例的原声及带噪两组推理全部通过 | Colab 包同步使用相同依赖 |
| 2026-12-05 | Stage 05 扩展首次云端运行在 `clean_sync` 音频阶段触发 `KeyError: 'clean'` | `run_stage05_avsr.py` 第 266 行直接按 `row[kind]` 读取波形，但 `load_manifest()` 将干净音轨路径存为 `row["audio"]` | 修正为 `row["audio"] if kind == "clean" else row[kind]`，新增 `--cpu-smoke-one` 并完成本地 CPU 单条全流程冒烟验证后重投；失败现场归档于 `outputs/stage05_ext/failed_attempt_1/` | 扩展正式复跑一次性通过 |

## 补充实验 P1：嘴部全黑遮挡与 0 dB MuAViC Babble 对照

为了直接对齐 Whisper-Flamingo 原论文的 **0 dB MuAViC babble** 基准并补充**嘴部全黑遮挡**退化对照，在不改动冻结配置 [stage05_avsr.json](../configs/stage05_avsr.json) 与首轮结果目录的前提下，新增扩展配置 [stage05_avsr_ext.json](../configs/stage05_avsr_ext.json)，在同一批 **160 条配对 LRS3/MuAViC 片段（1,268 个规范化参考词）**上完成 7 条件对比。

### 实验设置与复现入口

- **受控条件扩展**：保留 v1 的 `clean_sync`、`noisy_sync`（MUSAN 0 dB）、`noisy_delayed`（MUSAN 0 dB + 0.52 s 视频延迟）与 `author_demo`，新增 4 个音视频条件及对应的 1 组 `babble_0db_sync` 纯音频基线：
  1. `noisy_occluded`：在 MUSAN 0 dB 带噪音轨下，对全部嘴部 ROI 帧施以原始灰度像素 `0.0` 全黑遮挡；按 `repos/whisper-flamingo/utils.py` 中 AV-HuBERT 视觉输入标准化 `(x / 255.0 - 0.421) / 0.165` 映射，精确对应填充值 **`-2.551515`**。
  2. `babble_0db_sync`：使用作者噪声包内 `noise/babble/muavic/babble_all.wav`（全片 RMS 混合至 **0 dB**），配同步嘴部 ROI。
  3. `babble_0db_delayed`：同一 `babble_0db_sync` 音轨配延迟 `13` 帧（`0.52 s`）的嘴部 ROI（首帧复制补齐）。
  4. `babble_0db_occluded`：同一 `babble_0db_sync` 音轨配全黑遮挡（`0.0` 像素）嘴部 ROI。
- **断点续跑与一致性核验**：预制 `outputs/stage05_ext/checkpoint.tar.gz` 复用首轮 L4 运行的 `result/audio.jsonl`（322 条）与 `result/av.jsonl`（482 条），经本地逐条比对，与首轮 `colab-20261205-021802` 在重叠条件上的原始文本、规范化结果和逐条 `audio_sha256` 保持 **100% 一致（0 缺失、0 差异）**。
- **复现与绘图命令**：
  - 提交与回收：`bash scripts/launch_stage05_ext_colab.sh L4`（后台监督器自动完成检查点续跑与本地验收 `.venv/bin/python scripts/collect_stage05_ext_colab.py`）
  - 绘图与效率汇总：`.venv/bin/python scripts/plot_stage05_figures.py`、`.venv/bin/python scripts/summarize_system_efficiency.py`

### 7 条件配对 WER 与扰动退化区间

下表使用 Whisper `EnglishTextNormalizer` 与全部参考词微平均 WER，95% 置信区间由 5,000 次按片段配对 bootstrap 计算，数据源自 [summary.json](../outputs/stage05_ext/colab-20261205-120650/result/summary.json)。

| 条件 | 纯音频 WER（S/I/D） | 音视频 WER（S/I/D） | 配对差值 AV − Audio（百分点，95% CI） | 优 / 劣 / 平局片段数 |
| --- | ---: | ---: | --- | ---: |
| 干净同步 (`clean_sync`) | 1.18%（8/0/7） | 1.10%（7/0/7） | −0.08 [−0.42, +0.25] | 3 / 2 / 155 |
| MUSAN 0 dB 同步 (`noisy_sync`) | 5.84%（50/12/12） | **3.23%（31/2/8）** | **−2.60 [−4.36, −1.04]** | 17 / 3 / 140 |
| MUSAN 0 dB + 0.52 s 延迟 (`noisy_delayed`) | 5.84%（复用同音轨） | 3.86%（31/7/11） | −1.97 [−3.48, −0.70] | 13 / 2 / 145 |
| MUSAN 0 dB + 全黑遮挡 (`noisy_occluded`) | 5.84%（复用同音轨） | 5.52%（44/8/18） | −0.32 [−1.09, +0.48] | 11 / 4 / 145 |
| MuAViC Babble 0 dB 同步 (`babble_0db_sync`) | 16.40%（138/39/31） | **10.49%（80/33/20）** | **−5.91 [−8.35, −3.66]** | 50 / 9 / 101 |
| MuAViC Babble 0 dB + 0.52 s 延迟 (`babble_0db_delayed`) | 16.40%（复用同音轨） | 13.80%（111/34/30） | −2.60 [−4.63, −0.55] | 39 / 12 / 109 |
| MuAViC Babble 0 dB + 全黑遮挡 (`babble_0db_occluded`) | 16.40%（复用同音轨） | 16.48%（142/27/40） | +0.08 [−1.44, +1.70] | 19 / 17 / 124 |

**视觉扰动相对各自同步音视频基线的退化效应（正值表示扰动使 AV WER 升高）**：
- **MUSAN +0.52 s 延迟**（`noisy_delayed − noisy_sync`）：**+0.63 pp**，95% CI **[−0.39, +1.67]**（4 优 / 9 劣 / 147 平）
- **MUSAN 全黑遮挡**（`noisy_occluded − noisy_sync`）：**+2.29 pp**，95% CI **[+0.73, +4.06]**（4 优 / 16 劣 / 140 平）
- **Babble +0.52 s 延迟**（`babble_0db_delayed − babble_0db_sync`）：**+3.31 pp**，95% CI **[+1.66, +5.18]**（9 优 / 30 劣 / 121 平）
- **Babble 全黑遮挡**（`babble_0db_occluded − babble_0db_sync`）：**+5.99 pp**，95% CI **[+3.89, +8.36]**（10 优 / 49 劣 / 101 平）

可视化汇总见 [图 fig_stage05_avsr_comparison.png](../outputs/stage05_ext/figures/fig_stage05_avsr_comparison.png)。

### 典型样例与跨任务机制对照

具体逐条错误记录见 [cases.json](../outputs/stage05_ext/colab-20261205-120650/result/cases.json)：
- **强多说话人 Babble 下的显著唇读挽回**（`7ZymFMmpOa0/00007`，“you would be issuing orders from above”，7 词）：`babble_0db_sync` 下纯音频完全识别失败（7 词错，“people are being issued orders to go up”），音视频降至 2 词错（“you will be showing orders from above”）；施加 +0.52 s 延迟后错词升至 5 处，全黑遮挡后错回 7 处（“european is showing orders to go up”）。
- **视觉失配反而拉坏原本准确的音频**（`PYHd7rpOTe8/00003`，“then they had to bring them in”，7 词）：该片段在干净、MUSAN 与 `babble_0db_sync` 下纯音频均为 0 词错；但在 `babble_0db_delayed` 与 `babble_0db_occluded` 下，纯音频保持 0 词错，无显式门控的 Whisper-Flamingo AV 反而出现 4 处错误（输出 “then they had the green limit”）。
- **机制对照启示**：在 0 dB MuAViC babble 上，同步 AV 将 WER 从 `16.40%` 压低到 `10.49%`（−5.91 pp，方向与原论文 En-X Small 的 `17.3% → 10.7%` 一致）；但 +0.52 s 失同步即可抵消一半以上增益（+3.31 pp 退化），全黑嘴部遮挡更是让平均 WER 完全退回甚至略劣于纯音频基线（+0.08 pp，[−1.44, +1.70]），且在个例中产生跨模态幻觉干扰。这与中文主线（Stage 04 补充实验 P0）通过显式 `sync_confidence` 与 `lip_visibility` 门控在失同步与遮挡区间自动回退到音频基线形成了清晰的架构方法论互补。

### 扩展实验资源与过程记录

- **尝试 1 失败记录与本地核验**：首次云端任务因 `KeyError: 'clean'` 在推理入口第 266 行中止（现场归档于 [failed_attempt_1/run.log](../outputs/stage05_ext/failed_attempt_1/run.log)）。修复并增加 `--cpu-smoke-one` 后，先在本地 CPU 环境验证 7 条件全流程通过，再行重投。
- **尝试 2 完成记录**：`voice-stage05-ext`（L4 `23,034 MiB`，驱动 `580.82.07`，Torch `2.5.1+cu124`，Whisper-Flamingo `a0e7e47f` / AV-HuBERT `e8a6d420` / Fairseq `272c4c51`）于 `11:56:42` 提交、`12:06:55` 完成回传验收并停机，0 次抢占重启；断点续跑新增推理耗时音频组 `37.52 s`（峰值分配显存 `1,018.29 MiB`）、音视频组 `226.58 s`（峰值分配显存 `2,502.16 MiB`），进程峰值 RSS `6,701.09 MiB`（详见 [resources.json](../outputs/stage05_ext/colab-20261205-120650/result/resources.json)）。本次成功运行额度由 `101.55 CU` 降至 `101.14 CU`（消耗 **`0.41 CU`**），停机后经 `colab sessions` 核验活动会话数为 **0**（见 [supervisor.json](../outputs/stage05_ext/supervisor.json)、[colab_usage_before.txt](../outputs/stage05_ext/colab_usage_before.txt)、[colab_usage_after.txt](../outputs/stage05_ext/colab_usage_after.txt)）。
- **跨阶段效率总账**：结合阶段 01–05 全周期采集日志汇总生成的 [system_efficiency_summary.json](../outputs/stage06_prep/system_efficiency_summary.json) 已就绪，将用于 Stage 06 报告系统开销与部署瓶颈分析。
