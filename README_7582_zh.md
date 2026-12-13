# C3 7,582 人 Analysis17 更新

上传 `C3_7582_analysis17.zip`，使用之前运行 `15e` 和 `16a` 的 `r2sn` 环境。脚本默认绑定以下已完成的 C3 运行目录。

```text
/data02/linzhenzong/GB2/Pan-neuro/C3_CV/results_c3_7582/run_20261213_154153
```

```bash
conda activate r2sn
python -m zipfile -e C3_7582_analysis17.zip c3_7582_analysis17
cd c3_7582_analysis17

python -Bu run17_7582.py all audit --jobs 8
python -Bu run17_7582.py all pilot --jobs 8
python -Bu run17_7582.py all run --jobs 8
python -Bu run17_7582.py all show run
```

`audit` 检查新版临床、CST、随访特征、mean SDC、原分折、历史 15e/16a 来源及两队列输入。`pilot` 运行首轮五折，后两个入口还分别做 99 次空间试跑。`run` 完成 20 轮五折，`fixed9` 与 `union13` 同时执行每种方法、每队列 9,999 次空间抽样。再次运行同一命令可从匹配的折内和空间检查点继续。

| 入口 | 本次更新 |
|---|---|
| `cv12` | 使用新版 4S156 ABS 的 13 项原始特征，在 3、6、12 月分别进行训练折筛选及 PCA。基础回归调整 9 项临床参数、CST、mean FDC 与 mean SDC。复用截图中成功运行的 C3 `cv/fold_assignments.csv`。 |
| `fixed9` | 固定历史九张模板，按 `within`、`volume`、`within_volume` 计算敏感性分析。在新版 C3 训练折重估公式，在扩展 C3 全分析名册重新冻结公式并应用于原金桥队列。 |
| `union13` | 每个 C3 训练折对 3、6、12 月各做 13 项 Bonferroni 筛选，取递质并集后训练共同 PCA。随后在扩展 C3 重筛、合并、冻结，再应用于原金桥队列。使用同样的三种敏感性方法。 |

三个入口共用新版程序准备的临床和随访快照。C3 以三张随访特征表的实际患者并集作为分折名册，回归再按每个时点的有效 mRS 和完整协变量筛选。7,582 是临床名册人数。请核对 `c3_cv_input_counts.csv` 和审计目录中的新增病例匹配统计。固定九图谱和并集的研究定义、基础模型、PCA／图谱计算、金桥 14 项协变量及空间随机化沿用原 Analysis17，方法细节见包内 `README.md`。

## 服务器依赖

`--legacy-root` 默认 `/data02/linzhenzong/GB2/Pan-neuro/C3_CV`。该目录需要原 `15e_gb2_14cov.py` 和 `fdc_nt_cv_sas/`。CV 代码默认也从 `fdc_nt_cv_sas/` 读取，包括上游 04、05、06 与 `16_cv_fdc_sdc_incremental.py`。如果代码在上次解压的 `c3_7582_analysis` 目录中，使用 `--cv-code-dir` 指向该目录。原版 `16a_fdc_spatial_null_4S156.py` 可位于 C3_CV、其 `tran_17/` 子目录，或通过 `--script16` 显式指定。脚本核对原 16a 的 SHA-256。

`fixed9` 和 `union13` 使用原 15e 的冻结、空间质控和金桥验证文件作为校验基准。建议用 `--run15 /实际路径/gb2_原成功运行` 绑定与原 Analysis17 一致的 15e 目录。原 C3 冻结结果默认在 `fdc_nt_cv_sas/results_full_cohort_fixed9/recomputed_cst_both_means/`，位置有变化时可用 `--legacy-ref`。原 15e 的分区核验、两个队列原始 4S156 分区 FDC 表及 PET 模板仍需可读。若已核验的扩展 C3 `FDC_SIGNED_ROI_mean_4S156.csv` 存在另一目录，可用 `--c3-fdc-roi` 指定。必要时用 `--atlas` 指定原标准 4S156 标签图。

以下命令可分别执行交叉验证与空间检验。

```bash
python -Bu run17_7582.py cv12 run --jobs 8
python -Bu run17_7582.py fixed9 cv --jobs 8
python -Bu run17_7582.py fixed9 spatial --jobs 8
python -Bu run17_7582.py union13 run --jobs 8
python -Bu run17_7582.py fixed9 show spatial --detail
```

如需绑定另一轮成功的 7,582 人运行，用 `--source-run` 指定。若存在多个候选的正式 `pipeline_status.json`，可用 `--pipeline-status` 指定本次应追溯的文件。

## 看结果

默认输出在源运行的 `analysis17_4S156/` 下，`cv12`、`fixed9`、`union13` 各有独立子目录。`launch_logs/` 保存入口日志、完成状态和真实结果目录。`--output-root` 可以另外指定结果父目录。

- `cv12` 查看 `c3_cv_input_counts.csv`、`gain_by_timepoint.csv`、`nt_selection_by_timepoint.csv`、`pca_stability.csv`。
- `fixed9` 和 `union13` 查看 `methods.csv`、`frozen_formulas.csv`、`effects.csv`、`comparisons.csv`、`oof_gain.csv` 和 `spatial_results.csv`。
- 某种方法的全 C3 并集不足两张时，`methods.csv` 标为 `no_freeze_lt2`。训练折筛选、回退及覆盖统计仍可检查。
