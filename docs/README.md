# 大作业执行总览

拟定题目为「噪声与音画失同步下的中文双人说话人归属转写」。主线检验视觉辅助能否改善纯音频归属，以及辅助线索失真时系统能否可靠地回退。英文音视频识别对比为拓展 3A。课程要求和提交期限见 [AGENTS.md](../AGENTS.md)。

| 步骤 | 计划日期（2026 年） | 结束时应有的实物或证据 |
| --- | --- | --- |
| [01 核验模型与端到端最小链路](01-environment-and-mvp.md) | 12.03–12.06 | 三个模型的推理记录、一条中文双人字幕样例、耗时与资源记录（**已完成**） |
| [02 准备中文数据、标注和干扰条件](02-data-and-perturbations.md) | 12.03–12.07 | 公开中文音视频数据与标注清单、独立的说话人不重叠调参与测试划分、可复现的干扰配置（**已完成**） |
| [03 实现音频基线与辅助融合](03-speaker-attribution-and-fusion.md) | 12.07–12.09 | 时间线与中间接口、三组策略、已通过的退化与边界检查（**已完成**） |
| [04 执行中文主线实验](04-main-experiments.md) | 12.09–12.10 | 可追溯的指标表、对比图、典型成功与失败样例、课堂三策略对比 Demo（**已完成**） |
| [05 拓展 3A 英文 AVSR 复现](05-english-avsr-reproduction.md) | 12.11–12.12 | 匹配检查点的 WER 对比、复现范围和局限记录、备用课堂 Demo（**已完成**） |
| [06 整理源码、报告和展示](06-report-and-presentation.md) | 12.13–12.16 | 统一入口 `scripts/run_project.py`、根目录 `README.md`、10 页 XeLaTeX 报告 `report/voice_final_report.pdf`、PPT 大纲 [ppt-outline.md](ppt-outline.md)（**报告与源码整理已完成，待制作 PPT 后提交**） |

## 主线验收和取舍

1. **系统可跑。** 从混音输入生成中文转写、说话人时间线和渲染字幕。纯音频策略可单独运行。视频可用时增加人脸位置和辅助得分。
2. **变量可控。** 在同一条录音的同一噪声条件下，三组归属策略复用转写、时间戳和参考标注。保存每组配置和中间输出。
3. **结论有据。** 采用双层开源评测设计：第一层以 `BAAI/Chinese-LiPS` + `MUSAN` 构成说话人不重叠的**受控分屏消融基准**（类比 LibriMix/LRS2-2mix），严谨测量噪声、音画偏移与遮挡下的变化规律；第二层以 `BAAI/Emotiontalk` 真实双机位互动中文对话（`demo_et_01` 作为课堂展示样片，`et_real_01/02` 作为真实对话外部验证，辅以 `TalkVid` 网播跨域样例）验证真实语境下的表现与回退边界。
4. **本地主线与云端补充。** 中文主线优先在本地 RTX 5060 (8 GB VRAM) 顺序加载执行；若显存、内存或批量实验超出本机能力，通过 `.agents/skills/colab-operator/SKILL.md` 调用 Google Colab L4 (24 GB VRAM) 运行并回传结果。英文拓展到阶段截止时按实际验证范围收尾，优先保留中文实验和报告整理时间。

## 背景阅读

- [MISP 2025 联合说话人区分和识别任务](https://mispchallenge.github.io/mispchallenge2025/task3_instructions.html)，用于对齐课程题目、任务定义和 cpCER。
- [GPT‑Live 的实时语音架构](https://openai.com/index/continuous-voice-interaction-with-gpt-live/)和 [Gemini Live API](https://aistudio.google.com/docs/live-api)，用于报告背景中的原生语音、流式和多模态范式对比。

## 记录方式

各阶段文档有独立的实验、结果、分析和问题记录。更新时填写实际输入、配置、结果路径和证据。没有运行的项目标为「待运行」，跑通官方样例与完成自有数据实验分别记录。后续报告中的图表、数值与结论应能定位到对应记录。
