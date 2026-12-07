# 06 整理源码、报告和展示

计划时间为 2026 年 12 月 13–16 日。当前状态：**报告与实验已定稿（待对照大纲制作最终 PPT 后于 12 月 16 日前提交）**。

## 目的与核心论证

按作业要求整理统一源码入口、完成 17 页 XeLaTeX 大作业报告与课堂 PPT 制作大纲，形成从实际问题、开源工作复现与组合、探索中发现的问题、针对性修改、受控实验、深度消融到工程瓶颈的完整证据链，使读者与评委可直接溯源每一项图表、数值与展示视频。

## 本阶段完成项

1. **统一脚本入口与仓库整理**：新增 [scripts/run_project.py](../scripts/run_project.py) 聚合 `mvp`、`verify-data`、`stage03-checks`、`eval-zh`、`ablation-zh`、`plot-zh`、`plot-en`、`efficiency`、`build-report` 与 `inventory` 子命令，未改动任何冻结配置与历史缓存；新增根目录 [README.md](../README.md) 清晰索引结构、命令与交付物。
2. **报告插图重绘与清洗**：在 [scripts/plot_architecture_diagram.py](../scripts/plot_architecture_diagram.py) 中重绘克制黑灰学术风格的系统总体架构图 [fig0_system_architecture.png](../report/figures/fig0_system_architecture.png)（仅保留主模块与清晰数据流）、规范三场景字幕对照拼图 [fig_demos_preview.png](../report/figures/fig_demos_preview.png)，并将三案例得分拆解图 [fig6_case_studies.png](../report/figures/fig6_case_studies.png) 及裁剪冗余工程总标题后的实验图副本输出至 `report/figures/`（原始 `outputs/` 保持不变）。
3. **XeLaTeX 大作业报告重构与逐页视觉质检**：按「实际问题是什么 → 复现组合哪些已有开源工作 → 探索中发现的四类核心问题 → 针对性工程与算法修改 → 系统实验验证与机制边界」主线完成 [report/main.tex](../report/main.tex) 重构，并经本机 TeX Live 2025 `xelatex` 编译输出 [report/voice_final_report.pdf](../report/voice_final_report.pdf)（共 **17 页 A4**：7 节正文+参考文献，8 组插图、6 张数据表、20 条数学公式，**0 错误、0 警告、0 Overfull hbox**）。补全了开发集五项强制核验与三阶段参数冻结对照、双人重叠区间诊断、计算资源表以及逐图逐子图详细解析；收束 GPT-Live/Gemini Live API 为路线对比背景，将同性别设定定位为增强声学混淆度的压力干扰项。
4. **课堂展示 PPT 制作大纲**：将完整的 14 页主片 + 2 页备用 Q&A 片蓝图、素材路径映射及 ≤ 40 s Demo 播放编排固化至 [docs/ppt-outline.md](ppt-outline.md)，供后续对照制作 PPT。

## 验收结果

| 交付物 | 文件路径或版本 | 实际检查及结果 | 状态 |
| --- | --- | --- | --- |
| 统一源码入口与说明 | [scripts/run_project.py](../scripts/run_project.py)、[README.md](../README.md) | `--help` 与 `inventory` 全部 17 项核心交付物核验通过（17/17 存在）；冻结配置与源码核心未变动 | 已完成 |
| 作业报告 PDF（17 页 A4） | [report/voice_final_report.pdf](../report/voice_final_report.pdf)（源码 [main.tex](../report/main.tex)） | 本机 XeLaTeX 编译通过（0 Error、0 Warning、0 Overfull），17 页逐页目视核验公式、表格、插图均清晰对齐且已完成姓名学号（`刘东琛 / 2023011040`）填入 | 已完成 |
| 课堂 PPT 制作大纲 | [docs/ppt-outline.md](ppt-outline.md) | 包含 14 主片 + 2 备片逐页内容、素材相对路径与 Demo 播放编排（待学生对照制作 `.pptx`） | 大纲定稿 |
| 对照图表、字幕与展示 Demo | `outputs/stage04_exp/{figures,demos}/`、`outputs/stage04_ablation/`、`outputs/stage05_ext/` | 7 张核心实验/架构图与 4 条 MP4 Demo（`demo1/2/3` + `author_demo.mp4`）均存在且可播放 | 已验收 |
| 最终提交 | 课程平台提交（截止 2026-12-16 24:00） | 待填入姓名学号重编 PDF 并完成 PPT 后统一打包上传 | 待提交 |

## 遇到的问题与解决方案

| 日期 | 现象和复现条件 | 原因或证据 | 方案与验证结果 | 后续影响 |
| --- | --- | --- | --- | --- |
| 2026-12-05 | 架构图初稿中 `LR-ASD → 单元级归属决策` 弧线穿过 `独立嘴动互相关同步自检` 文本框 | `arc3` 贝塞尔曲线路径跨越中间模块区域 | 改为绕行绿色容器底部的正交折线并加白底标签，目视核验零遮挡 | 架构图清晰可读，可直接复用于 PPT P3 |
| 2026-12-05 | 报告初编存在 3 处宽表右侧微溢、表 6 漂浮至参考文献后的第 10 页及附录长路径重叠 | `tabularx` 缺少 `X` 弹性列、未设 `\FloatBarrier`，且 `\texttt` 不对长路径断行 | 为宽表配置左对齐弹性列 `L{}`/`Y`、节末加 `\FloatBarrier`、长路径改用 `\smallpath`（`\path` + 自定义断行点），重编达成 10 页 0 警告 0 溢界 | 最终 PDF 版面整洁均衡 |
