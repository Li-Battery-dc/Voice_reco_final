# 课堂展示 PPT 制作思路大纲

> **对应课程要求**：清华大学自动化系《智能语音处理》期末大作业课堂展示（提交截止：**2026 年 12 月 16 日 24:00**，汇报暂定 **12 月 21 日或 12 月 28 日**，课堂展示严格使用已提交附件）。
> **建议节奏**：口头汇报 **8–10 分钟**（含 **≤ 40 秒**穿插视频 Demo）+ **1–2 分钟 Q&A**，共 **14 页主片 + 2 页备用 Q&A 片**。

---

## 一、全篇叙事主线（一句话核心）

> **噪声下视觉辅助能稳定改善归属与识别，但无门控融合在音画失同步或遮挡下会引发显著负迁移；显式同步自检与可见度门控可实现零回退安全保护，而消融与帕累托前沿揭示了安全性与收益之间的精确权衡边界。**

---

## 二、章节结构与时间配比

| 章节 | 页码 | 建议耗时 | 核心目的 |
| --- | --- | ---: | --- |
| 1. 开场与问题定义 | P1–P2 | 1.0 min | 讲清双人访谈真实痛点、范式定位与核心研究问题 |
| 2. 系统架构与动态门控 | P3–P4 | 1.5 min | 一张图讲清语音主线与独立同步/遮挡门控公式 |
| 3. 中文主线实验与 Demo 实效 | P5–P8 | 3.0 min | 噪声增效 → 失同步/真实偏移回退 → 2 段同屏对比 Demo |
| 4. 进阶深挖：消融与帕累托（P0） | P9 | 1.0 min | 拆解门控贡献，诚实剖析保守性数学根因与帕累托潜力 |
| 5. 拓展 3A：英文 AVSR 印证（P1） | P10–P11 | 1.5 min | 从“谁说的”延伸到“说了什么”，用反例反向印证显式门控价值 |
| 6. 工程实践、算力剖面与收获 | P12–P14 | 1.5 min | 展示真实算力瓶颈（S3FD 占 72%）、硬核排错与个人收获 |
| 备用 Q&A 片 | 备 A–备 B | 按需 | 应对追问：典型逐句案例、真实访谈长 Demo 与完整参数清单 |

---

## 三、逐页制作蓝图（P1–P14 + 备用片）

### P1｜封面：噪声与音画失同步下的中文双人说话人归属转写
- **核心信息**：主标题、副标题（含英文 AVSR 拓展对照）、姓名 / 学号 / 自动化系《智能语音处理》/ 2026 年 12 月。
- **版面建议**：左文右图（右下角放真实双人访谈带字幕裁切图点题，配色建议深紫/深蓝学术风，与 PDF 报告视觉统一）。
- **调用素材**：[preview_demo3.png](../outputs/stage04_exp/demos/preview_demo3.png)（局部裁切）。

### P2｜问题定义与技术范式定位
- **一句话 Takeaway**：纯音频在强噪/同性别下易串人，但盲目引入视觉在失同步或遮挡下反而“帮倒忙”。
- **版面建议**：
  - **左栏（实际痛点）**：双人单机位访谈/播客的 3 类现实干扰——环境噪声、采集/剪辑音画延迟、低头遮挡。
  - **右栏（范式定位短对比）**：三行卡片对比 ① MISP 2025（远场 AV 归属与 cpCER）、② 端到端 AVSR（Whisper-Flamingo 隐式特征融合）、③ GPT-Live / Gemini Live API（原生流式对话生成），说明离线访谈字幕为何需要**词级精确时间戳 + 固定人脸身份绑定 + 确定性安全回退**。
- **口播要点**：最后用 3 个清晰问句引出全文主线（噪声增效？失同步回退？安全性与收益权衡？）。

### P3｜系统总体架构（以语音为主线）
- **一句话 Takeaway**：同一音频条件下三策略严格复用同一份 ASR 文本与字级时间戳，确保归属对比具有严格因果可比性。
- **版面建议**：全宽展示系统架构图，底部加一条高亮强调条标注“单路音频仅提一次（Qwen3-ASR 0.6B + ForcedAligner + pyannote Community-1）；视频辅线可插拔，缺失时零报错退化”。
- **调用素材**：[fig0_system_architecture.png](../report/figures/fig0_system_architecture.png)。

### P4｜进阶机制：独立嘴动同步自检与三门控动态融合
- **一句话 Takeaway**：用零 `LR-ASD` 依赖的语音包络–嘴部像素帧差互相关自检音画偏移，叠加双脸可见度门控，失真时 $w_{\mathrm{av}}\to 0$ 精确回退纯音频。
- **版面建议**：
  - **左栏（40%）**：核心公式卡片 $w_{\mathrm{av}} = \mathrm{clip}(w_{\max}\cdot v\cdot c_{\mathrm{sync}}\cdot u_{\mathrm{audio}})$ + 三大设计要点（防泄漏开场校准、`p10/p90` 无监督视觉归一化、独立 `(0.3, 4.0) Hz` 调制带 16 s 滑窗互相关）。
  - **右栏（60%）**：放时间轴诊断图，用红框标出 `+0.5 s` 偏移与遮挡区权重自动归零的段落。
- **调用素材**：[stage03_timeline_diagnostic.png](../outputs/stage03_dev/stage03_timeline_diagnostic.png)。

### P5｜双层开源数据集与严格防泄漏评测协议
- **一句话 Takeaway**：Tier 1 `Chinese-LiPS` 管定量可控，Tier 2 `EmotionTalk` 管真实语境，全参数在 `dev` 冻结后一次性测 `test` 与外部集。
- **版面建议**：一张紧凑矩阵表（Tier 1 `dev/test` 11 说话人严格互斥 + Tier 2 `EmotionTalk` 真实双机位 + `TalkVid` 域外 + 英文 LRS3/MuAViC 160 对），下方横排 4 个指标徽章（CER / cpCER / 禁止排列的固定身份贴对率 `CharAcc` / 覆盖率）。
- **数据来源**：[02-data-and-perturbations.md](02-data-and-perturbations.md)、[fusion_v1.yaml](../configs/fusion_v1.yaml)。

### P6｜中文主结果一：噪声扫描下同步视觉显著纠偏
- **一句话 Takeaway**：0 dB 噪声与同性别对话下，同步视觉将 `test` 固定身份字幕贴对率从 `91.69%` 抬升至 `96.44%`、cpCER 降 `2.94 pp`。
- **版面建议**：左侧放噪声扫描图（约 68% 宽度），右侧放 3 个大字 KPI 卡片（`test 0 dB`：`cpCER 32.97% → 30.03%`、`CharAcc 91.69% → 96.44%`、`test_02 (F+F) 75.3% → 89.4%`），并留一个悬念：“为什么冻结动态融合增益更温和？第 9 页拆解”。
- **调用素材**：[fig1_noise_sweep_test.png](../outputs/stage04_exp/figures/fig1_noise_sweep_test.png)。

### P7｜中文主结果二：失同步/遮挡安全回退与真实数据意外发现
- **一句话 Takeaway**：独立同步器不仅准确压制全部人工偏移，还意外揪出真实数据集 `et_real_02` 的原生 `−1.08 s` 失同步，使动态融合在 `EmotionTalk` 全集取得三策略最优。
- **版面建议**：左右并排两张图——左为 `test` 视频扰动与滞后测算，右为 `EmotionTalk` 与 `TalkVid` 外部验证。底部用高亮色条点出核心对比：
  - `test 5 dB + 0.5 s`：固定融合退化 `+1.01 pp`，动态融合 **`0.00 pp`**（检出 `lag=+0.59 s`）；
  - `EmotionTalk et_real_02 0 dB`（原生 `−1.08 s`）：固定融合退化 `+3.98 pp`，动态融合自动归零保底，全集 cpCER **`11.87%`** 居首（纯音频 `12.12%` / 固定 `12.22%`）。
- **调用素材**：[fig2_video_perturb_test.png](../outputs/stage04_exp/figures/fig2_video_perturb_test.png)、[fig3_external_validation.png](../outputs/stage04_exp/figures/fig3_external_validation.png)。

### P8｜【课堂实效演示】三策略同屏对比 Demo
- **一句话 Takeaway**：直观看到同一句混音下，纯音频如何串人、固定融合如何在偏移下翻车、动态融合如何精准切换。
- **版面建议**：左右双视频播放器卡片，上方标“看什么”，底部一行字标注时间点与真值标签：
  - **左视频（强噪视觉挽回）**：[demo1_noisy_visual_rescue.mp4](../outputs/stage04_exp/demos/demo1_noisy_visual_rescue.mp4)（播核心 **10–12 s**，重点盯 `t=86.6 s` `u_0041` “的认为企业文化，”，纯音频错判 `[A]`，动态融合 `w=0.54` 拉回 `[B]`）。
  - **右视频（失同步安全回退）**：[demo2_desync_occlude_fallback.mp4](../outputs/stage04_exp/demos/demo2_desync_occlude_fallback.mp4)（播核心 **12–15 s**，重点盯 `t=36.0 s` `u_0016` “如果这些内容呢，”，固定融合被延迟画面误翻为 `[B]`，动态融合 `sync=0.00, w=0.00` 守住 `[A]`）。
- **静帧保底素材**：[preview_demo1.png](../outputs/stage04_exp/demos/preview_demo1.png)、[preview_demo2.png](../outputs/stage04_exp/demos/preview_demo2.png)。

### P9｜进阶深挖（P0）：门控组件消融与 Safety–Gain 帕累托前沿
- **一句话 Takeaway**：消融证实 `sync` 与 `vis` 双门控有效，并用精确数学解释了冻结配置的保守性来源与帕累托改进空间。
- **版面建议**：上半/左侧大图放 P0 消融与帕累托图，右侧/底部列出 3 条硬核要点：
  1. **去同步门控（`no_sync`）**：`test 5 dB+0.5 s` 与 `ET 0 dB` 立刻全面回退至固定融合的退化水平；
  2. **遮挡区精细诊断**：`47/49`（**95.9%**）遮挡单元精准触发回退（`mean w_av = 0.0013`），去可见度门控后触发跌至 `0/49`、权重跳升 100×；
  3. **保守性根因与帕累托前沿**：冻结配置 $w_{\max}\cdot u_{\mathrm{base}}=0.70\times 0.70=0.49<0.50$ 无法推翻 `pyannote` 硬 `1.0` 误判（换取全集 **0.00 pp** 零退化）；去掉 $u_{\mathrm{base}}$ 折扣取 $w=0.60$ 后，联合同步收益由 `+0.38 pp` 跃至 **`+2.64 pp`**（`test` 达 `+3.86 pp`），而固定高权重 $w\ge 0.70$ 会掉入 `+28.7 ~ +49.2 pp` 崩盘悬崖。
- **调用素材**：[fig5_ablation_and_pareto.png](../outputs/stage04_ablation/fig5_ablation_and_pareto.png)。

### P10｜拓展 3A（P1）：英文 Whisper-Flamingo 7 条件受控对照
- **一句话 Takeaway**：在“说了什么”任务上同样观察到强同步增益（Babble 0 dB 降 WER `5.91 pp`）与失同步/遮挡下的剧烈退化。
- **版面建议**：全宽展示 7 条件 WER 柱状图 + 配对 $\Delta\text{WER}$ 95% Bootstrap CI 森林图；顶部 3 个结论胶囊：
  - `Babble 0 dB 同步`：`16.40% → 10.49%`（**−5.91 pp**，对齐原论文 `17.3% → 10.7%` 方向）；
  - `Babble + 0.52 s 延迟`：退化 **`+3.31 pp`**（抹去过半视觉收益）；
  - `Babble + 全黑嘴部遮挡`：退化 **`+5.99 pp`**（`16.48%`，收益完全归零）。
- **调用素材**：[fig_stage05_avsr_comparison.png](../outputs/stage05_ext/figures/fig_stage05_avsr_comparison.png)。

### P11｜英文 Demo 与跨任务机制闭环
- **一句话 Takeaway**：即使强大的端到端跨模态注意力模型，在受扰画面下也可能破坏原本 0 错的纯音频识别——反向印证显式门控的普适价值。
- **版面建议**：
  - **左侧（5.36 s 视频演示）**：内嵌 [author_demo.mp4](../outputs/stage05_ext/colab-20261205-120650/result/author_demo.mp4)（−5 dB Babble 下纯音频 11 词错 `78.6%` → 音视频 1 词错 `7.1%`），直观听感冲击力极强。
  - **右侧（正反双案例 Diff 卡片）**：
    - 正例 `7ZymFMmpOa0/00007`：Babble 同步把 7 词全错救回 2 错，遮挡后错回 7 词；
    - 反例 `PYHd7rpOTe8/00003`：0 dB Babble + 延迟/遮挡下，**纯音频 0 词错**，无显式门控 AV 反错 4 词（`"then they had the green limit"`）。
- **数据来源**：[cases.json](../outputs/stage05_ext/colab-20261205-120650/result/cases.json)。

### P12｜硬件资源、实时率与算力瓶颈剖面
- **一句话 Takeaway**：本地 8 GB 消费级显卡即可运行全套中文流水线（`RTF ≈ 1.02`），真正的算力瓶颈不是语音大模型而是 S3FD 人脸检测（占 72.0%）。
- **版面建议**：左侧放简洁资源对比表（RTX 5060 单条 `4.27 GB` 显存、`RTF 1.02–1.46`；Colab L4 全套中文+英文云端提取/推理仅耗少量 CU 且全部 0 活跃释放），右侧放一块醒目环形图/水平条形图展示 Stage 04 耗时占比：**S3FD+ROI 72.0%** vs 音频三件套 18.3% vs LR-ASD 9.7%。
- **数据来源**：[system_efficiency_summary.json](../outputs/stage06_prep/system_efficiency_summary.json)。

### P13｜工程搭建技巧与真实排错实录
- **一句话 Takeaway**：真实语音工程的成败常决定于缓存解耦、边界校验与数据伪影排查。
- **版面建议**：2×2 卡片网格，精选 4 个最有故事性的真实排错（现象 → 根因 → 解决）：
  1. `qwen_asr` 依赖 `nagisa` 抢占 `sys.modules['model']` → 动态隔离导入，单环境零魔改共存；
  2. `dev_02` 15 帧 ping-pong 空镜引发 `0.89 Hz` 假嘴动伪影 → 改单帧闭口静音帧，动静分差恢复 `+4.91`；
  3. Colab SSH 403 / L4 503 / 长连接中断 → 无 SSH 分块传输 + 定时断点续跑监督器（50 CU 熔断）；
  4. P1 首跑 `KeyError: 'clean'` → 修复并建立本地 `--cpu-smoke-one` 单条全流程冒烟防线。

### P14｜局限性、未来工作与个人收获
- **版面建议**：左右双栏 + 底部致谢 Q&A：
  - **左栏（局限与下一步）**：① 轻量人脸检测器替代 S3FD（预计 3–4× 提速）；② 引入 SNR/后验熵软校准 `pyannote` 置信度释放帕累托潜力；③ 重叠语音分离双轨转写与多人跨镜头 Re-ID。
  - **右栏（个人收获）**：① 端到端语音工程的剖面化与模块化思维；② 多模态“边界感知与安全回退”优先于无脑叠加特征；③ 严守“冻结测试 vs 事后诊断分离”的科研实验纪律。

---

### 备用 Q&A 片（放在致谢页之后）

- **备用 A｜中文典型逐句案例 & 真实双人访谈完整展示**
  - 素材：[fig4_case_studies.png](../outputs/stage04_exp/figures/fig4_case_studies.png) + [demo3_real_dialogue_showcase.mp4](../outputs/stage04_exp/demos/demo3_real_dialogue_showcase.mp4)（28 s，展示 `et_real_02 0 dB` 原生 −1.08 s 防护完整过程）+ [preview_demo3.png](../outputs/stage04_exp/demos/preview_demo3.png)。
- **备用 B｜模型版本、冻结超参与复现入口清单**
  - 素材：[fusion_v1.yaml](../configs/fusion_v1.yaml) 完整参数表、模型 SHA 清单、以及统一脚本入口 `scripts/run_project.py` 子命令表。

---

## 四、Demo 播放编排与提交前检查清单

### 现场播放节奏（总视频播放 ≤ 40 秒，避免冷场）
1. **P8 左（`demo1`，播 10–12 s）**：快进或直接定位至含 `t=86.6 s` 的段落，口播引导观众盯底部三行字幕的 `[A] → [B]` 纠偏与右上角 `w=0.54`。
2. **P8 右（`demo2`，播 12–15 s）**：定位至含 `t=36.0 s` 的段落，口播引导观众盯右上角 `sync=0.00, w=0.00` 及固定融合翻错为 `[B]`、动态融合稳住 `[A]`。
3. **P11（`author_demo.mp4`，全片 5.36 s）**：短小精悍、听感反差极大，直接完整播完引出反例分析。
4. **`demo3`（28 s）**：留作备用 A，如现场时间充裕或评委追问真实场景原生失同步表现再播。

### 提交前核对清单（截止 2026-12-16 24:00）
- [ ] 在 `report/main.tex` 顶部填入个人姓名与学号后，运行 `.venv/bin/python scripts/run_project.py build-report` 重编最终 PDF 并核对页数与封面。
- [ ] 制作完成 PPT 后，在演示设备上逐一测试嵌入的 `demo1`、`demo2`、`author_demo.mp4`（及备用 `demo3`）音画均可正常播放；同时保留静态 `preview_demo*.png` 防止教室解码器异常。
- [ ] 确认提交包包含：① 源代码（含 `README.md` 与 `scripts/run_project.py`）；② 最终版 `voice_final_report.pdf`；③ 课堂展示 PPT（及配套视频文件）。
