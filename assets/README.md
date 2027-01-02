# Physical RSI Gym 项目主页

用浏览器打开 [index.html](../index.html)，无需运行仿真服务或构建前端。把网页复制到其他位置时保留同级的 `assets/` 目录。页面内的动画、图表和实验录像可离线使用，论文链接打开 [arXiv PDF](https://arxiv.org/pdf/2612.50975)，代码链接打开 [RSI-Gym](https://github.com/SAIL-Research-Lab/RSI-Gym)。

![Physical RSI Gym 首页](preview.jpg)

## 阅读与交互

- **Overview** 中的 Panda 位于 RS 铭牌上。I 碰到槽沿后跌落，画面变暗并静止 0.5 秒，随后重新抓取并安装。动画只自动播放一次，开启“减少动态效果”时显示完成帧，可随时手动播放。
- **Abstract** 使用精简版英文摘要。7 种方法共用 12 项服务，框架支持 3 个基准。论文评测在 LIBERO-PRO 和 RoboDojo 上进行，涉及 14 个任务。
- **Motivation** 展示[论文第 4 节](https://arxiv.org/pdf/2612.50975#page=7)的三条研究问题。点击问题可前往对应章节，点击 Figure 1 可放大查看完整总览。
- **Improvement dynamics** 同步绘制四种学习轨迹，终点汇合后显示回退区。IG、IS 和 EI 的定义静态展示。Figure 4(a) 保留原论文的点位和 EI 配色，点击横轴上的组名可查看解读。
- **Cross-task transfer** 左侧为 Figure 1 迁移曲线，右侧为 Figure 3 评测流程。桌面端可同步重播，手机端可分别播放。曲线中间节点沿用论文示意图，三项差值来自表 5 中 ASPIRE 配合 DeepSeek 在 LIBERO-PRO 上的八个迁移方向。点击 Task pairs 可查看各组任务的图片。
- **Cost–performance** 按论文图 5 的对数坐标还原六幅图，点位近似。桌面端所有方法图标同时显现，再用红色虚线逐段连接前沿。小屏按图触发。悬停或聚焦点位可查看配置与数值，用方向键切换点位。
- **Further analysis** 展示 Figure 6 的[任务顺序](task-order.pdf)和 Figure 7 的[执行模式](execution-modes.pdf)。在阶梯线上移动指针或拖动滑块，可比较两个基准在同一遗忘阈值下的比例。
- **Inside the Gym** 选择方法可查看更新对象、评测快照和适用基准。12 组服务图标取自[论文总览](overview.png)。[robosuite 配图](robosuite.jpg)来自本地 TwoArmLift 双臂仿真。另可查看[架构图](system.png)。
- **Explore** 包括 ReWeave 配对录像、8 段任务演示、7 个任务对、结果和 BibTeX。单任务表 22 行，迁移表 20 行。ESI 只报告单任务。ReWeave 配合 DeepSeek 在 RoboDojo 的迁移结果只覆盖 4 个方向。

## 维护

| 文件 | 用途 |
| --- | --- |
| [index.html](../index.html)、[styles.css](styles.css)、[script.js](script.js) | 首屏、作者与机构、导航、摘要、版本对比和通用样式 |
| [common.js](common.js) | 按钮组、方向键切换和弹窗 |
| [panda.mp4](panda.mp4)、[wordmark.png](wordmark.png) | 首屏的 8.5 秒预渲染动画和完成帧 |
| [data.js](data.js) | 录像、任务对、表 4 和表 5。表格与 CSV 共用同一组数据，保留论文四舍五入前计算的差值 |
| [learning.js](learning.js)、[learning.css](learning.css)、[findings.css](findings.css) | 四条学习轨迹和跨任务迁移曲线 |
| [protocol.js](protocol.js)、[protocol.css](protocol.css) | 图 3 的实验路径、两张迁移图的排版和重播 |
| [evidence.js](evidence.js)、[evidence.css](evidence.css) | 图 4 的散点位置、分组和热力图 |
| [analysis.js](analysis.js)、[analysis.css](analysis.css) | 图 6 和图 7 的原图数据、动画和阈值交互 |
| [pareto.js](pareto.js)、[pareto.css](pareto.css)、[logo/](logo/) | 图 5 的标记位置、前沿、方法 Logo 和交互 |
| [explore.js](explore.js)、[explore.css](explore.css) | 交互式架构图、实验浏览器、CSV 导出和引用 |
| [video/](video/)、[compare/](compare/) | 任务演示、封面和配对录像 |
| [pairs/](pairs/) | 七组任务的源任务和目标任务图片，按任务名及 a、b 后缀索引 |

## Task pairs 图片来源

双向箭头表示每对任务都按两个方向评测。点击图片可放大查看，Reverse task order 切换源任务和目标任务，不会改动论文指标。

- LIBERO-PRO 八张图使用项目内的任务定义和配套初始状态，以 MuJoCo 渲染。Spatial、Goal、Long、Object 采用的状态索引分别为 1/3、1/3、3/1、1/3。每次重置后执行 15 个静置步。Goal B 调整了相机角度，以便同时看到柜顶和碗。
- RoboDojo 的 Stacking 图来自本站的 [Stack blocks](video/blocks.mp4) 与 [Stack bowls](video/bowls.mp4) 演示。Grasping 和 Memory 取自官方仿真演示 [General Pickup](https://robodojo-benchmark.com/doc/sim-tasks/general-pickup/)、[Classify Objects](https://robodojo-benchmark.com/doc/sim-tasks/classify-objects/)、[Cover Blocks](https://robodojo-benchmark.com/doc/sim-tasks/cover-blocks/) 和 [Press by Number](https://robodojo-benchmark.com/doc/sim-tasks/press-by-number/)。

三维片头使用 [Panda 网格](Panda-LICENSE.txt)和 [Three.js](Three-LICENSE.txt) 渲染。片头解释概念，实际模拟实验录像见 Explore 中的 Case study 和 Videos。微动效参考 [Amicro](https://github.com/Subhan-code/Amicro--Micro-transitions-/tree/main/registry/ui) 的 Fade Up 和 Zoom In（[MIT 许可](Amicro-LICENSE.txt)），按钮组与缓动参考 [shadcn/ui](https://ui.shadcn.com/docs/components/radix/toggle-group) 和 [Transitions](https://transitions.dev/builder.html)。
