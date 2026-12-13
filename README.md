# C3 与金桥 4S156 补充分析

工作站已经完成 C3 重算 CST 的全队列分析、原患者分折和 15e 金桥验证。此目录为只读复用旧输入的独立补充程序。三个入口都保留 mean_fdc，C3 校正 mean_sdc，金桥还校正 hgrade、group。无需重新制作输入表。程序不联网，不向仓库传输任何数据。

## 使用

在原 C3_CV 工作目录运行。使用能运行 15e 及 16a 的同一 Python 环境。首次通过 Git 获取代码。

```bash
git clone https://github.com/zhenzonglin/tran.git tran_17
bash tran_17/analysis17/run17.sh all pilot
```

默认读取最近成功的 15e 结果。若有多个版本，可在同一个终端先设 `export RUN15="$PWD/results_gb2_unified_14cov/实际目录名"`，这样试跑与正式使用同一目录。默认最多 30 个进程，每进程限制计算库为单线程。可用 `JOBS=8 bash tran_17/analysis17/run17.sh all pilot` 降低并行数。

| 入口 | 输入和选择规则 | 冻结与验证 |
|---|---|---|
| cv12 | 原等权 13 张特征。分别在三个时点，按训练折校正 12 项协变量后做 13 项 Bonferroni。沿用原 09 的逐时点训练折 PCA | 只补 C3 的 20 轮五折 CV。既有原始 11 项 CV、全队列等权九图公式与原金桥结果不变 |
| fixed9 | 预先锁定原九张图谱，每个训练折在训练患者上重估标准化和 PCA，不用结局重选 | 每种方法在全 C3 重新拟合一套公式和统一图谱，3、6、12 个月共用。应用于金桥 |
| union13 | 每一折仅用 C3 训练患者，分别在 3、6、12 个月筛选 13 张。每时点按 min(1,13×P) ≤ 0.05 入选。三个列表取并集，按固定候选顺序去重 | 用该并集在训练患者去重名单上做一次 PCA，投影三个时点的同一留出折。全 C3 按同样规则重新筛选、合并和冻结，金桥不用结局筛选或定向 |

`all` 按上述顺序依次执行，控制同时运行的进程总数。也可以分别运行。

```bash
bash tran_17/analysis17/run17.sh cv12 run
bash tran_17/analysis17/run17.sh fixed9 run
bash tran_17/analysis17/run17.sh union13 run
```

| 阶段 | 行为 |
|---|---|
| audit | 输入审计。后两个入口还拟合全样本、核对基准和构建公式，无 CV 或空间抽样 |
| pilot | 首轮五折。后两个入口另有每个方案、每个队列 99 次空间检查，不给正式空间 P |
| run | 20 轮五折。后两个入口同时完成全 C3 拟合、冻结、金桥应用以及每个方案每队列 9,999 次空间抽样 |
| cv | 仅对后两个入口运行完整 CV 和全队列模型，暂不做空间抽样 |
| spatial | 仅对后两个入口完成全队列模型与空间检验。和 cv 分开时汇总分别位于 cv、spatial 子目录 |
| show | 读取完成的汇总，默认读 run。如 `bash tran_17/analysis17/run17.sh all show pilot`、`bash tran_17/analysis17/run17.sh union13 show run --detail` |

未指定阶段只做 audit。试跑完成后可使用 `bash tran_17/analysis17/run17.sh all run`。断点按代码、输入矩阵、患者折号、参数和依赖版本分开，重复相同命令可继续，试跑的折及 99 次空间抽样可复用。不要同时启动同一个入口。不同入口是独立项目，某一入口需要排错时仍可单独执行其他入口。重复启动时检查最新完成记录的路径，失败日志在该入口的 last_error.txt。推荐检查终端退出状态后再使用 show。

## C3 重算 CST 表的患者 ID

三个入口共用同一套列名识别。临床主表、随访表和 SAS 的映射保持原样。程序将重算 CST 表的候选列按原 06 规则规范化，核对重算 CST 后第 1 轮 C3 患者名单。所选列必须非空、唯一且覆盖完整名单，允许有额外患者。程序按 ID 合并，不按行序。屏幕显示列名、匹配数、有效 CST 人数，审计目录中的 `c3_cst_mapping.json` 保存汇总。

多个候选列均匹配但患者对应不同，程序会在建模前停止。只有核实原始字段含义后才手动设置 `export C3_CST_ID_COL='实际列名'`。若患者负荷百分数列另有名称，可设置 `export C3_CST_LOAD_COL='实际百分数列名'`，该选项不改变数值单位。手动指定也会检查覆盖、重复和百分数范围。无需修改原表或旧脚本。

## 原工作目录

- C3_CV 下保留 `15e_gb2_14cov.py` 及原 `fdc_nt_cv_sas` 代码、上游 04、05、06。16a 可来自原 C3_CV 或本仓库根目录，以已核验版本为准。
- 原患者分折 `fdc_nt_cv_sas/results/sas_cv_recomputed_cst_r20/fold_assignments.csv`，原全 C3 结果 `fdc_nt_cv_sas/results_full_cohort_fixed9/recomputed_cst_both_means`。
- cv12 使用原 `tableone_outputs/s156` 的三张特征表，读取更新 CST 后的临床宽表或回退到原临床表和基线 SAS 读取流程。平均 SDC 复核 `C3/C3_SDC_NT/4S156/SDC_mean_matrix_4S156.csv`，156 区等权含零。CST 使用 `C3/C3_merged_clinical_lesion_add_CST_clinical_cst_recomputed.csv`。
- fixed9 及 union13 还使用 15e 的 `results_gb2_unified_14cov/gb2_*` 原始配置、折号、临床资料、C3 规范模板及两队列的 `FDC_SIGNED_ROI_mean_4S156.csv`，先取分区均值的绝对值，不将逐体素绝对值的均值混入。GB2 读取 15e 的原 Excel 映射和 `GB2_SDC_4S156/mean_SDC.csv`。不重新计算全脑 mean_fdc 或 mean_sdc 的权重。
- 若标准模板没有自动匹配，可加 `--atlas /实际路径/标准4S156标签图.nii.gz`。只有缺少原始 NIfTI 且已经根据来源单独确认两队列标准分区编号时使用 `--confirm-4s156`。已检测到模板不一致时，不能强制绕过。无论哪种情况都不使用其他分区尺度。
- 试跑时检查 15e 来源、C3 原始载荷回算、CST和SDC复核、13张原始特征回算、实际样本量及无效特征。旧 15e 的 11,059 人是有两项评分并匹配临床的总人数，新的 GB2 相关系数标有 analysis_union，仅含至少一个结局模型可分析者。分时点样本应与原 15e 一致。
- 旧程序没有按 mean_fdc 的极端值删除患者，新程序也不会自动截尾。需要单独检查极端值和旧结果里的皮层 Moran I 偏离。

## 两个敏感性入口的共同定义

1. **within** 将每位患者 FDC 和每张模板在各解剖层及半球内分别减去本层平均值，小脑合为一层。再合并计算相关。
2. **volume** 用每个标准分区的体素数作为权重，做全脑加权 Pearson 相关。
3. **within_volume** 每个层内先根据有效区体积计算加权均值，分别从 FDC 和模板中扣除，再按体积计算合并后的加权相关。权重固定在解剖分区，替代图谱使用相同的计算过程。

逐人逐图保留有效分区交集，相关截断至 ±0.999999 后做 Fisher Z。以原 05 的 StandardScaler 和 PCA 在去重的 C3 患者上训练。符号对齐到入选图谱的等正权方向，若正交则取候选顺序第一个非零载荷为正，记录 anchor_method。临床回归不据金桥效应方向翻转评分。每套冻结公式都保存特征、均值、尺度、载荷、截距和按 1 个 C3 SD 表达的系数。风险图沿用 15e 的构造约定，在当次入选图谱共同有效区内标准化各模板，使用新载荷加权并固定反向后再标准化。三种方法改变患者特征和图谱相似性的计算。实际与较高 mRS 的关联方向见 OR，反向不保证具有风险方向。并集变化时共同支持区随之变化，不强制 152。

C3 的 12 项是 gender、age、a_nihss、h_mrs、h_stroke、log_volume、d_hypt、d_diab、d_lipid、cst_load(%)、mean_fdc、mean_sdc。GB2 在这 12 项基础上加分类 hgrade 和 group。不得按 P 删除协变量。每次训练与留出按患者划分，三个时点使用同一患者折号，C3 训练期的任何筛选、标准化、PCA 和图谱均不访问留出结局。GB2 直接使用全 C3 冻结特征变换、载荷和图谱，重新拟合金桥临床回归。PC1 的 OR 按 1 个 C3 冻结 SD，MapScore 按本队列、该时点的建模样本 SD，CV 用训练折的尺度。

M0 为基础，M1 加 PC1，M2 加图谱相似性，M3 同时加入。报告 OR、95% Wald CI、双侧未校正 Wald P、嵌套 LRT、扩展减参照的 ΔAIC、折外 log loss 及增益。M2 对 M1 为非嵌套比较，不做 LRT。对患者先跨轮次平均损失，再做 2,000 次固定预测的患者配对重抽样；区间未纳入重新拟合的不确定性。联合模型不可估计时标注 unavailable，不用残余样本给联合增益。训练折不足两张时保留该折，按基础模型回退。全 C3 并集不足两张时不凑数、不生成公式或空间 P，检查 methods.csv 中的 no_freeze_lt2。13 项筛选无效时会停下而不减少校正分母。

空间检验按 16a 的解剖分层联合随机化。皮层联动 Spin，非皮层联合 Moran 谱随机化，过小层固定。保留原有缺失结构，体积加权会改变加权矩，不能宣称替代图精确保留加权的层均值和协方差。C3 与 GB2 以新冻结的特征集合、PCA 系数和载荷为条件。检验 M1 对 M0 与 M2 对 M0，未对 M3 做空间检验。计算每方案六项 Holm、maxT 以及同一入口、同一队列三方案共 18 项的 Holm。原等权研究证据保留。各入口之间不能按最小 P 选主结果。固定九图 CV 以历史九图为条件；并集 CV 评价整个重新筛选过程，但空间检验本身不重训。13 项 Bonferroni 为各时点内校正，不控制跨时点并集的 39 项整体错误率。金桥结果已用于提出这些敏感性假设，按探索性补充证据解释。

## 输出读取

所有患者级数据留在本地 `C3_CV/results_17_4S156/`，三个入口、每种输入指纹和阶段分目录，不修改原等权结果。优先用 `bash tran_17/analysis17/run17.sh all show run` 读取汇总。

- cv12 的 gain_by_timepoint、nt_selection_by_timepoint、pca_stability 与原 09 比较。其 m3_logloss、m4_logloss 是旧代码中基础与加 PC1 模型的名字，不代表 3 个月、4 个月。
- fixed9、union13 的阶段目录包含 methods、frozen_formulas、effects、comparisons、oof_gain、score_correlations、spatial_results。pilot 只输出 pilot_diagnostics。p_holm18 在阶段总表中。折内 2.5% 到 97.5% 分位区间是训练折分布，不是置信区间。
- 方法子目录包含 frozen_formula、frozen_risk_map_4S156、frozen_C3_templates、各队列 patient_scores、cv20、formal_9999。union13 另有 full_c3_screening 和 C3/cv20/selection_rates。stability 的余弦相似度把未选中的图谱权重补零计算。formal_9999/moran_diagnostics.csv 用于查看空间质量。
- 建议截图只包含汇总表。不要上传临床表、折号、逐人评分、日志或结果文件到公开仓库。
