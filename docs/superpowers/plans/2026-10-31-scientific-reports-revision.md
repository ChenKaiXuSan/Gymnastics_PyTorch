# Scientific Reports Revision Implementation Plan

执行状态：用户已授权执行；2026-11-01 已完成修订、三数据集验证、独立审阅修复及 PDF 构建。原始清单保留作为设计记录，实际结果、测试与例外以 `local/runs/paper_revision/scientific_reports_20261031/progress.md` 为准。作者声明依用户要求保留 Pending。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. This document is a proposed plan, not authorization to start training or change the manuscript in this turn.

**Goal:** 修复分析错误并补齐与队列一致的测量验证，形成证据范围清晰的 Scientific Reports 修订稿。

**Architecture:** 保留现有模型与检查点，修复既有 analysis 入口；共享原生时间重建及队列指标实现，将参考限定在评估层。先固定分析协议并产生可追踪结果，再更新论文的相关表格和结论。

**Tech Stack:** Python / NumPy / PyTorch / pytest；conda sam_3d_body；LaTeX / latexmk。

**Spec:** [修改方案](../specs/2026-10-31-scientific-reports-revision-design.md)

## Global Constraints

- 所有项目 Python 命令使用 `PYTHONPATH=src conda run -n sam_3d_body`；如 shell 的 conda 指向系统安装，使用 `/home/SKIING/chenkaixu/miniconda3/bin/conda`。
- 保持 v1.2、现有检查点、五折和 alpha=0.8；本轮不启动重新训练，不修改归档 rotation-aware 模型。
- 新分析代码位于 `src/fusion/`，复用现有入口及队列指标实现。
- 参考数据仅由评估层读取；不得进入融合输入、残差重建或周期选择。
- 修订结果写入独立目录 `local/runs/paper_revision/scientific_reports_20261031/`；保留原始报告供比较。
- 不根据验证结果挑选有利的指标定义、滤波参数、受试者或方法。
- 本轮只编制计划；论文修改、代码实现和计算任务在后续执行。

## Review Focus

- 人员 ID 缺失、135 缺失记录、边界 80/81：不得静默落入错误组（Task 1）。
- 相位中点、周期边界、无有效中点：正确分层或标为不可分层（Task 1）。
- 非均匀时间戳和缺失间隙：不得以固定 60 Hz 求导或跨长缺口插值（Task 3）。
- 窗口重叠和折归属：一个物理周期只计一次且使用对应测试检查点（Task 3）。
- 参考变换和不同可见关节：不得依赖目标校正预测或给某方法更容易的有效样本（Task 3）。

## Task 0: 锁定结果来源与测量协议

**Files:** 读取 `paper/scientific_reports/README.md`、`src/fusion/analysis/cohort_cycle/model_export.py`、`features.py`、`src/fusion/external/published/model_rows.py` 及现有结果；创建修订输出目录中的 `manifest.json` 和 `measurement_protocol.json`。

**Interfaces:** 产生各数据集 run、fold、实际 checkpoint 路径/哈希、选择规则、参考来源、代码版本和测量配置；后续任务消费该清单。

- [ ] 记录 private/FreeMan 的 `*_v1_1_equal_reliability_5fold_seed0` 与 Fit3D `fit3d_v1_2_5fold_seed0` 实际检查点来源，核实 private best-validation 与 SI last-epoch 的差异。
- [ ] 核查三个数据集的原生 keypoints、reference、时间戳和周期记录覆盖；列出实际可验证的周期及排除原因。缓存缺失不以64点窗口升采样替代原生数据。
- [ ] 在批量评估前写出测量协议：关节映射、独立解剖坐标系、角度/导数定义、时间匹配、缺失处理、指标单位、聚合及比较族。
- [ ] 验收：每个论文结果能找到来源；每个数据集明确采样率、参考类型和可评估指标。原生数据不全时记录缺口并限制相应结论。

## Task 1: 修复 S5 分组及相位分析

**Files:** 修改 `src/fusion/external/published/analysis_rows.py`、必要时修改其 `cli.py` 路由；复用 `src/fusion/analysis/cohort_cycle/cohorts.py`；新增 `tests/fusion/external/test_analysis_rows.py`。

**Interfaces:** `frame_strata` 增加显式 cohort 映射输入，调用处使用 `load_cohort_records`；CLI 增加 `--output-dir`，将修订输出定向至清单目录。

- [ ] 添加回归测试：ID1/80→elderly，81/138→student；未知 ID/135 不作为有效对象静默归组；映射人数为80/57。
- [ ] 添加相位测试：phi=0/0.5 为 turn-around，0.25/0.75 为 mid-swing，0.125/0.375 为 between；无有效相位/中点时不给语义标签。
- [ ] 用半周期归一化距离统一阈值：`q=2*phi mod 1`，`d=min(q,1-q)`；`d<0.15` 为转折、`d>0.35` 为中段，其余为 between。同步 S5 图注说明阈值按半周期定义，避免保留原全文周期的阈值含义。
- [ ] 先运行失败回归，再替换硬编码分组和相位规则，运行 `PYTHONPATH=src conda run -n sam_3d_body python -m pytest tests/fusion/external/test_analysis_rows.py tests/fusion/analysis/cohort_cycle/test_cohorts.py tests/fusion/test_velocity_phase_sample.py -q`。
- [ ] 使用 `python -m fusion external-published analysis --dataset <dataset> --run <manifest-run> --what strata --joints comparison12 --output-dir <revision-dataset-dir>` 重算三数据集相位分层及 private 人群分层；此命令的 output-dir 为本任务新增参数。
- [ ] 验收：总有效帧未因重分组意外增减，各分层计数闭合；保存更正前后差异，更新 SI S5 和正文引用该表的句子。

## Task 2: 修正文中确定性错误及统计口径

**Files:** `paper/scientific_reports/manuscript.tex`、`supplementary_information.tex`、`cover_letter.tex`、`README.md`。

**Interfaces:** 消费现有统计 JSON 和 Task 0 清单；此任务不产生新的实验精度。

- [ ] 主文239行附近说明 alpha 选择接触全部 FreeMan 参考；315、557、399、865行附近统一每折选择与全局架构开发的区别；摘要的 label-free 明确限定融合训练。
- [ ] 528行附近及摘要/结论/投稿信：ties/matches 改为未检测到统计差异；832行附近的 equal/same 改为未检测到范围/时长差异，不推导严格相等。
- [ ] 485行附近同时标注 Fit3D raw/Holm p，主表比较如 raw .0078125、Holm .109375；保留残差腐蚀比较因检验族不同而可显著的事实。
- [ ] 231–244行及 SI S2：明确归一化精度和下界0.25，未归一化下界0.5；不改融合算法。
- [ ] 训练选择规则以实际清单为准，修正 SI S2、README 对 private last-epoch 的笼统说法。
- [ ] Methods 腐蚀设置明确坐标系/光轴/周期来自损坏前输入；Discussion 对真实失败及原始流程的推广限制与之对应。
- [ ] 验收：术语、p值比较族、权重约定、checkpoint规则在主文/SI/投稿信/README一致。仅文字修订不添加镜像实现的测试。

## Task 3: 补充与队列一致的原生时间测量验证

**Files:** 新增 `src/fusion/analysis/native_measurement.py` 和 `tests/fusion/analysis/test_native_measurement.py`；修改 `src/fusion/external/published/analysis_rows.py` 及必要 CLI 转发；复用并按需提取 `src/fusion/analysis/cohort_cycle/model_export.py` 的原生重建与 `features.py` 的描述量计算。

**Interfaces:** 新评估通过现有 `fusion external-published analysis --what native-measurement` 调用；输入 dataset/run/protocol/output-dir，输出 `cycles.csv`、`subjects.csv`、`summary.json` 和 `exclusions.csv`。不增加新的顶层入口。

- [ ] 实现前固定四种输出：view A、view B、prior alone、full model；保存周期键 `(dataset, subject, sequence, cycle)` 及 fold/checkpoint 来源。
- [ ] 提取“原生 prior + 周期内物理时间插值 residual”的共享计算；reference 不传入该函数。private 现有原生输出与新路径进行一致性比较。
- [ ] 用现有队列角度、导数、Q95−Q05 ROM、P95速度和 log jerk 实现做唯一测量路径；若其几何定义有缺陷，统一修改并重算实际队列，不能在评估端换定义而保留旧队列数字。
- [ ] 在对应原生时间戳对齐预测与参考，使用四种方法和参考的共同有效周期/帧；按冻结规则处理缺失并记录排除数量。
- [ ] 添加解析旋转轨迹测试：角度幅值/方向已知，真实时间缩放正确改变速度；一致重建产生零误差；坐标轴和关节顺序变换不改变同一定义指标。
- [ ] 添加协议测试：非递增时间戳拒绝；长缺口不跨越求导；重叠窗口不重复计周期；重复/错误测试折来源拒绝；改变参考只改变误差，不改变预测或周期选择。
- [ ] 添加 private 共享指标回归：同一原生输入从队列路径与新评估路径得到相同 ROM/P95速度/jerk；先验证失败测试再实现，运行相应定向测试。
- [ ] 小样本仅核查时间戳、单位、对齐与有效掩码后，按固定协议批量评估所有可用测试对象；不得根据性能调整协议。
- [ ] 保存每受试者的偏差/MAE，受试者聚类 bootstrap CI（10,000次、固定seed=0）；每数据集固定检验族为三个指标×三个配对比较（full vs view A、view B、prior alone），共9项，统一保存 raw/Holm p。其他方法间差异仅作描述，新增检验须另行标明探索性。
- [ ] 对 jerk 做预先声明的噪声/时间采样敏感性检查；参考导数不可靠时标明局限，不据有利滤波设定宣称优势。
- [ ] 验收：private只报告一致性；FreeMan/Fit3D报告对各自参考的测量误差；不把跨周期重复量当独立受试者，不假定所有数据均60 Hz。

## Task 4: 根据验证结果重写表格与论证

**Files:** 主文 Table 1/3、摘要、Results/Discussion/Conclusion；SI、投稿信、README；仅在数据改变时更新现有绘图文件。

**Interfaces:** 消费 Tasks 1–3 的冻结输出，不人工挑选最佳版本。

- [ ] Table 1 增加/明确 prior-alone 行，以“最佳先验＋受损输入残差”呈现贡献；取消将自身更优的纯先验排除后笼统称 full model 最准确的表述。
- [ ] Table 3 优先更新为实际队列指标的验证；旧 max/min 与 peak 指标移入 SI 并写清定义，正文保持5图3表共8项。
- [ ] 若融合在某指标更准确，报告效应量和 CI；若不优于单目，明确该指标无精度收益；若 jerk 验证不稳定，保留为探索性关联，不能改滤波追求显著。
- [ ] 群体比较使用“融合表示下的组间关联”；不将一个表示显著、另一个不显著作为两者效应差异的检验。确需声称来源差异时，另以同一批受试者配对的 source×cohort 检验支持，并纳入多重比较。
- [ ] 即使公共集指标验证通过，也不宣称 private 年龄效应得到独立确认；保留无核实年龄/人体测量、同源参考和横断面设计的边界。
- [ ] 验收：每项摘要/结论均对应明确表格或分析，不承诺未检验的临床可用性。

## Task 5: 作者事实与提交前验证

**Files:** `manuscript.tex` 的单位、Ethics、LLM、Acknowledgements；`cover_letter.tex`；`figures/architecture.tex`。

- [ ] 将伦理批准机构/编号、参与及影像公开发表同意、作者单位、经费与计算资源、实际LLM用途汇总成一次作者待填清单；在这些信息等待期间完成所有可独立执行任务。
- [ ] 放大 Fig.1 关键文字；核对 Fig.5 影像发表授权，缺少授权则采用不含相关影像的呈现方案。
- [ ] 运行受改动影响的 tests、`git diff --check`；记录通过/失败，不启动训练或未经必要性说明的全量测试。
- [ ] 在临时构建目录分别运行 `latexmk -pdf -interaction=nonstopmode -halt-on-error` 编译主文/SI/投稿信，检查引用、数学符号、图表、字体和占位文字；逐页查看渲染 PDF。
- [ ] 交付修订稿、结果来源清单、重算对照、定向测试记录及仍待作者提供的事实；未完成事实不得称可直接投稿。

## 执行顺序与条件性扩展

顺序：Task 0 → Task 1/2 → Task 3 → Task 4 → Task 5。Task 1和2逻辑独立，可依次完成；优先保证数值正确后再润色。

默认使用现有缓存和检查点，不重跑 SAM3D 或训练。若要保留“原始估计失败下的流程鲁棒性”强主张，另加相机坐标下腐蚀并重新计算 body frame/optical axes 的评估；该项不是本轮主张收敛方案的前置条件。多种子、嵌套开发集、新受试者独立仪器验证列为后续研究，不伪装成已完成。
