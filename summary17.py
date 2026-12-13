#!/usr/bin/env python3
"""Read completed aggregate results without reading source images or patient scores."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

p=argparse.ArgumentParser()
p.add_argument('entry',choices=['cv12','fixed9','union13'])
p.add_argument('stage',nargs='?',default='run',choices=['pilot','run','cv','spatial','audit'])
p.add_argument('--detail',action='store_true')
p.add_argument('--output-root',type=Path,help='入口结果目录的共同父目录')
a=p.parse_args()
here=Path(__file__).resolve().parent
root=a.output_root or next((u/'results_17_4S156' for u in (here,*list(here.parents)[:3],Path.cwd())
           if (u/'results_17_4S156').is_dir()),None)
if not root:raise SystemExit('未找到 results_17_4S156')
def j(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def show(df,cols=None):
    if cols is not None:df=df[cols.split()]
    print(df.to_string(index=False,float_format=lambda x:f'{x:.6g}',na_rep='—'))
mark=root/a.entry/('latest_'+a.stage+'.json')
if not mark.is_file():raise SystemExit(f'尚未成功完成 {a.entry} {a.stage}，请查看日志')
meta=j(mark)
d=Path(meta['path'])
if meta!=j(d/'completed.json'):raise SystemExit('目录状态和完成标志不一致')
print(d,meta['status'])
if a.entry=='cv12':
    print('C3 等权，逐时点 13 项独立筛选，基础协变量含平均 SDC')
    n=pd.read_csv(d/'c3_cv_input_counts.csv')
    extra=' n_new_fdnt n_new_valid_mrs n_new_complete12' if 'n_new_complete12' in n else ''
    show(n,'month n_complete11 n_complete12 n_lost_sdc'+extra)
    if a.stage=='audit':raise SystemExit()
    g=pd.read_csv(d/'gain_by_timepoint.csv')
    show(g,'timepoint n_repeats n_full_coverage_repeats n_fallback_folds n_failed_folds delta_logloss')
    show(pd.read_csv(d/'pca_stability.csv'),'timepoint n_folds median_variance cosine_median cosine_p10')
    rates=pd.read_csv(d/'nt_selection_by_timepoint.csv')
    print('训练折入选百分比')
    print(rates.pivot(index='feature',columns='timepoint',values='selection_pct')[['m3','m6','m12']].round(2))
    raise SystemExit()
meth=pd.read_csv(d/'methods.csv')
show(meth.drop(columns='selected'))
coverage=d.parent/'audit/expanded_c3/c3_sensitivity_model_counts.csv'
if coverage.is_file():
    show(pd.read_csv(coverage),'timepoint n_model_ready n_new_model_ready')
for row in meth.itertuples():
    if a.entry=='union13':print(row.variant,'全 C3 并集',row.selected)
if a.stage in ('pilot','cv','run'):
    for v in meth.variant:
        rootcv=d.parent/v/'C3'/('pilot_cv' if a.stage=='pilot' else 'cv20')
        if (rootcv/'stability.csv').is_file():show(pd.read_csv(rootcv/'stability.csv'))
        if a.detail and (rootcv/'selection_rates.csv').is_file():
            print(v,'训练折入选比例（0到1）')
            show(pd.read_csv(rootcv/'selection_rates.csv'))
    g=pd.read_csv(d/'oof_gain.csv')
    print('折外增益为参照模型减新模型损失，区间为患者配对重抽样')
    show(g if a.detail else g[g.comparison.eq('M1_vs_M0')],
         'cohort variant timepoint comparison n n_fallback n_positive gain ci_low ci_high status')
if not (d/'effects.csv').is_file():raise SystemExit('本分支无可冻结评分，见 methods.csv')
fx=pd.read_csv(d/'effects.csv')
cm=pd.read_csv(d/'comparisons.csv')
r=fx[fx.model.isin(['M1','M2'])].copy()
r['comparison']=r.model+'_vs_M0'
r=r.merge(cm[['cohort','variant','timepoint','comparison','lrt_chi2','delta_aic']],
          on=['cohort','variant','timepoint','comparison'],validate='1:1')
print('单项 OR。PC1 为 1 个 C3 冻结 SD，图谱为当前样本 1 SD。P 为双侧 Wald 原值')
sp=d/('pilot_diagnostics.csv' if a.stage=='pilot' else 'spatial_results.csv')
columns='cohort variant timepoint term n or_higher_mrs ci_low ci_high p_wald delta_aic'
if sp.is_file():
    spatial=pd.read_csv(sp)
    formal=a.stage!='pilot'
    if formal:
        for co,u in spatial.groupby('cohort'):
            pval=(1+u.exceed.to_numpy())/10000
            h=multipletests(np.r_[pval,np.ones(18-len(u))],method='holm')[1][:len(u)]
            if not (u.n_null.eq(9999).all() and np.allclose(pval,u.p_spatial) and np.allclose(h,u.p_holm18)):
                raise SystemExit(co+' 空间校正核对失败')
        columns+=' p_spatial p_holm18'
    else:columns+=' lrt null_p95'
    r=r.merge(spatial.rename(columns={'score':'term'}),on=['cohort','variant','timepoint','term','n'],validate='1:1')
    if len(r)!=len(spatial) or not np.allclose(r.lrt,r.lrt_chi2,atol=1e-5,rtol=1e-5):
        raise SystemExit('回归与空间检验不符')
    print('每队列、每分支 18 项 Holm 校正' if formal else '99 次仅试跑，不报告空间 P')
show(r,columns)
if a.detail:
    print('各方法的新载荷、评分系数与截距')
    show(pd.read_csv(d/'frozen_formulas.csv'),'variant feature oriented_pc1_weight unit_pc1_fisher_z_weight unit_pc1_intercept')
    print('各时点评分相关')
    show(pd.read_csv(d/'score_correlations.csv'),'cohort variant timepoint n pearson spearman pair_vif')
    print('联合模型')
    show(cm[cm.comparison.eq('M3_vs_M1')],'cohort variant timepoint delta_aic p_lrt p_lrt_holm3 status')
    if sp.is_file():
        for (co,v),g in spatial.groupby(['cohort','variant']):
            folder=d.parent/v/co/('formal_9999' if formal else 'pilot_99')
            q=pd.read_csv(folder/'moran_diagnostics.csv')
            print(co,v,'Moran I 诊断超界',int(q.outside.sum()),'/',len(q))
            if q.outside.any():show(q[q.outside],'stratum score observed_I null_p025 null_p975')
