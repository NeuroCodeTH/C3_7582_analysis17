#!/usr/bin/env python3
"""Three independent entry points for the revised C3 / GB2 4S156 analyses."""
from __future__ import annotations
import sys, argparse, traceback, shutil, tempfile, os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
sys.dont_write_bytecode=True
os.umask(0o077)
from s17_common import (s, ROOT, TAGS, ATLAS, METHODS, np, pd, require, save, fingerprint,
                        fit_pca, projection, build_basis, projected)
from s17_inputs import load
from s17_models import evaluate
from s17_train import select, cv
from s17_space import spatial, combine_spatial

def load_state(a,out,tmp):
    run=s.find_run(a)
    source_run=getattr(a,'run_dir',None)
    ok=s.geo_check(a,tmp,s.ASSETS)
    if a.stage not in ('pilot','audit'):
        require(ok,"请用 --atlas 指定两队列使用的标准 4S156 原分区")
    if source_run:
        from s17_7582_sensitivity import load_sensitivity
        data=load_sensitivity(a,run,tmp)
    else:
        data=load(s,run,tmp,all13=a.entry=='union13')
    config=dict(entry=a.entry,variants=METHODS,seed=a.seed,run15=str(run),candidates=data['features'],
        folds=5,repeats=20,spatial_n=9999,spatial_null='mixed, conditional on frozen C3 formula',
        covariates={co:data[co]['cov'] for co in ('C3','GB2')},mask='finite pairs per template',
        common_map='z on common support, negative oriented loadings, z again',
        rule='fixed C3 nine' if a.entry=='fixed9' else '13 tests per visit, Bonferroni 0.05, union >=1 visit')
    if source_run:
        config.update(source_run=str(source_run), expanded_inputs=data.get('sensitivity_meta',{}))
    arrays={'pet':data['pet']}
    for co in ('C3','GB2'):
        for k in ('d','folds','x'):arrays[co+'_'+k]=data[co][k]
    state=fingerprint(config,arrays)
    base=out/state['digest'][:16]
    base.mkdir(exist_ok=True)
    state['geometry_verified_or_confirmed']=ok
    s.dumpj(base/'model_manifest.json',state)
    shutil.copytree(tmp,base/'audit',dirs_exist_ok=True)
    save(ATLAS,base/'audit/atlas_geometry.csv')
    print('当前分支',a.entry,' 结果目录',base,flush=True)
    return data,base,state

def features(data,variant,folder):
    out={}
    rows=[]
    for tag in ('C3','GB2'):
        c=data[tag]
        pet=data['pet']
        proj=projection(c['x'],pet,variant)
        z=pd.DataFrame(proj.transform(pet),index=c['d'].index,columns=data['features'])
        for j,key in enumerate(data['features']):
            rows.append(dict(cohort=tag,feature=key,min_valid_pairs=int(proj.count[:,j].min()),
                            max_valid_pairs=int(proj.count[:,j].max()),n=len(z),missing=int(z[key].isna().sum()),
                            mean=z[key].mean(),sample_sd=z[key].std()))
        out[tag]=z
    save(pd.DataFrame(rows),folder/'feature_quality.csv')
    require(np.isfinite(out['C3'].values).all(),
            f'{variant} C3 候选缺失，详见 {folder}/feature_quality.csv。没有补零或改变样本。')
    return out

def validate_implementation(data,base):
    ix=[data['features'].index(k) for k in data['nine']]
    pet=data['pet'][:,ix]
    orig=pd.read_csv(s.REF/'frozen9_formula.csv').set_index('feature').loc[data['nine']]
    Y=np.column_stack((pet,s.build_map(pet,orig.oriented_pc1_weight.to_numpy())))
    c=data['C3']
    z=pd.DataFrame(projection(c['x'],pet,'all').transform(pet),columns=data['nine'],index=c['d'].index)
    refit=fit_pca(z,data['nine'])
    referr=float(np.abs(refit.oriented_pc1_weight.to_numpy()-orig.oriented_pc1_weight.to_numpy()).max())
    print('原等权 C3 九图 PCA 载荷回算最大差',referr)
    require(referr<1e-4,'等权 PCA 重估与原冻结载荷差异过大，请核对名单、特征顺序与版本')
    checks=[]
    for tag in ('C3','GB2'):
        c=data[tag]
        for v in ('all','volume','within'):
            args=(Y,orig.unit_pc1_fisher_z_weight.to_numpy(),float(orig.unit_pc1_intercept.iloc[0]))
            fixed=s.Projection(c['x'],Y,ATLAS,v).score(*args)
            current=projection(c['x'],Y,v).score(*args)
            err=float(np.nanmax(np.abs(fixed-current)))
            require(np.allclose(fixed,current,atol=1e-7,rtol=1e-7,equal_nan=True),'16a 对照不一致')
            checks.append(dict(cohort=tag,variant=v,old_projection_max_abs_diff=err,c3_loading_error=referr))
    save(pd.DataFrame(checks),base/'audit/projection_check.csv')

def run_branch(a,out):
    with tempfile.TemporaryDirectory(dir=out) as td:
        try:
            data,base,state=load_state(a,out,Path(td))
        except Exception:
            expanded=Path(td)/'expanded_c3'
            if getattr(a,'run_dir',None) and expanded.is_dir():
                failed=out/f"failed_input_audit_{datetime.now():%Y%m%d_%H%M%S_%f}"
                shutil.copytree(expanded,failed,ignore=shutil.ignore_patterns('*fold_assignments.csv'))
                print('扩展 C3 已完成的输入审计',failed,flush=True)
            raise
    if getattr(a,'run_dir',None):
        from s17_7582_sensitivity import validate_sensitivity
        legacy_check=base/'audit/legacy_validation'
        (legacy_check/'audit').mkdir(parents=True,exist_ok=True)
        validate_implementation(data.pop('_legacy'),legacy_check)
        validate_sensitivity(data,base/'audit')
    else:
        validate_implementation(data,base)
    dest=base/a.stage
    dest.mkdir(exist_ok=True)
    statuses=[];effects=[];comps=[];gains=[];nulls=[];weights=[];relations=[]
    for method in METHODS:
        print('\n分析',method,flush=True)
        branch=base/method
        branch.mkdir(exist_ok=True)
        z=features(data,method,branch)
        c=data['C3']
        selected,tests=select(c['d'],z['C3'],c['cov'],a.entry)
        if tests is not None:save(tests,branch/'full_c3_screening.csv')
        label=dict(variant=method,n_selected=len(selected),selected=','.join(selected),
                   n_c3=len(z['C3']),n_gb2=len(z['GB2']))
        print('全 C3 入选',len(selected),selected,flush=True)
        if a.stage in ('pilot','run','cv'):
            # No fitted full-cohort formula, feature set or orientation enters C3 CV.
            cvdir=branch/'C3'
            cvdir.mkdir(exist_ok=True)
            gains.append(cv(a,'C3',c,z['C3'],data['pet'],method,cvdir))
        if len(selected)<2:
            statuses.append(dict(**label,status='no_freeze_lt2'))
            print('全 C3 并集不足两张，不构造公式、图谱或空间 P。保留该方法的筛选及折外记录。')
            continue
        require(np.isfinite(z['GB2'][selected].values).all(),
                f'{method} 金桥选中列缺失，详见 {branch}/feature_quality.csv')
        formula=fit_pca(z['C3'],selected)
        formula.insert(0,'variant',method)
        formula.insert(0,'entry',a.entry)
        Y=build_basis(data['pet'],data['features'],formula)
        save(formula,branch/'frozen_formula.csv')
        locked=pd.read_csv(branch/'frozen_formula.csv',float_precision='round_trip')
        require(np.array_equal(formula.oriented_pc1_weight.values,locked.oriented_pc1_weight.values),
                '无法完整读回冻结参数')
        formula=locked
        weights.append(formula)
        risk=pd.DataFrame({'ROI':np.arange(1,157),'label':ATLAS.label,'risk_map_z':Y[:,-1],
                           'reference_voxels':ATLAS.voxels,'common_valid':np.isfinite(Y[:,-1])})
        save(risk,branch/'frozen_risk_map_4S156.csv')
        save(pd.DataFrame(Y[:,:-1],columns=selected,index=range(1,157)).rename_axis('ROI').reset_index(),
             branch/'frozen_C3_templates.csv')
        statuses.append(dict(**label,status='frozen',map_n=int(risk.common_valid.sum()),
                             explained_ratio=float(formula.pc1_explained_variance.iloc[0])))
        print('冻结载荷，PC1 解释比例 %.3f，构图 %d 区'%(formula.pc1_explained_variance.iloc[0],risk.common_valid.sum()))
        for cohort in ('C3','GB2'):
            if cohort not in a.cohorts:continue
            c=data[cohort]
            bdir=branch/cohort
            bdir.mkdir(exist_ok=True)
            d=c['d']
            coef=formula.unit_pc1_fisher_z_weight.to_numpy()
            intercept=float(formula.unit_pc1_intercept.iloc[0])
            proj=projection(c['x'],Y,method)
            raw=proj.score(Y,coef,intercept)
            sc=projected(z[cohort],formula,raw[:,1])
            require(np.allclose(raw[:,:2],sc.to_numpy(),atol=1e-8,rtol=1e-8),'选中列与单图回算不符')
            if cohort=='C3':
                require(abs(sc.pc1.mean())<1e-7 and abs(sc.pc1.std(ddof=1)-1)<1e-7,'C3 冻结 SD 错误')
            save(sc.join(z[cohort]).rename_axis('id').reset_index(),bdir/'patient_scores.csv')
            full_label='pooled_roster' if cohort=='C3' else 'analysis_union'
            for tag in (full_label,*TAGS):
                sub=sc if tag==full_label else sc.loc[d[[tag+'_mrs',*c['cov']]].notna().all(axis=1)]
                relations.append(dict(**s.m.relations(sub,tag),variant=method,cohort=cohort))
            fx,cm,_=evaluate(s,d,sc,c['cov'])
            fx=fx.assign(cohort=cohort,variant=method)
            fx['direction']=np.select([fx.beta.gt(0),fx.beta.lt(0)],['higher_mRS','lower_mRS'],default='null_or_unavailable')
            cm=cm.assign(cohort=cohort,variant=method)
            effects.append(fx); comps.append(cm)
            save(fx,bdir/'effects.csv');save(cm,bdir/'comparisons.csv')
            if (fx.status!='ok').any():print('警告：部分模型不可估，请查看',bdir/'effects.csv')
            if cohort=='GB2' and a.stage in ('pilot','run','cv'):
                gains.append(cv(a,cohort,c,z[cohort][selected],Y[:,:-1],method,bdir,fixed=sc))
            if a.stage in ('pilot','run','spatial'):
                digest=state['digest']+'_'+cohort+'_'+method+'_'+s.sha(branch/'frozen_formula.csv')
                nulls.append(spatial(a,c,cohort,method,formula,Y,cm,sc,bdir,digest))
    save(pd.DataFrame(statuses),dest/'methods.csv')
    for name,group in [('effects',effects),('comparisons',comps),('oof_gain',gains),('frozen_formulas',weights)]:
        if not group:continue
        table=pd.concat(group,ignore_index=True)
        save(table,dest/(name+'.csv'))
        if name=='effects':
            print(table[table.model.isin(['M1','M2'])][['variant','cohort','timepoint','term','n','or_higher_mrs','p_wald']].round(6).to_string(index=False))
    if relations:save(pd.DataFrame(relations),dest/'score_correlations.csv')
    if nulls:
        comb=combine_spatial(nulls,a.stage)
        save(comb,dest/('pilot_diagnostics.csv' if a.stage=='pilot' else 'spatial_results.csv'))
        cols=['cohort','variant','timepoint','score','n','lrt','null_p95']
        if a.stage!='pilot':cols+=['p_spatial','p_holm18']
        print(comb[cols].round(6).to_string(index=False))
    meta=dict(status='complete' if len(weights)==3 else 'partial_no_freeze',entry=a.entry,stage=a.stage,
              cohorts=a.cohorts,path=str(dest),digest=state['digest'],n_frozen=len(weights))
    s.dumpj(dest/'completed.json',meta)
    s.dumpj(out/('latest_'+a.stage+'.json'),meta)
    print('\n结果',dest,meta['status'],flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('entry',choices=['cv12','fixed9','union13'])
    p.add_argument('--stage',choices=['audit','pilot','cv','spatial','run'],default='audit',
                   help='audit 预检；pilot 1轮五折和99次空间试跑；run 完整；cv 或 spatial 只跑所选模块')
    p.add_argument('--jobs',type=int,default=30)
    p.add_argument('--seed',type=int,default=20261212)
    p.add_argument('--run15',type=Path)
    p.add_argument('--atlas',type=Path)
    p.add_argument('--confirm-4s156',action='store_true')
    p.add_argument('--source-run', dest='run_dir',type=Path, help='成功完成的 7,582 人分析目录')
    p.add_argument('--pipeline-status',dest='status_path',type=Path,help='源运行的正式 pipeline_status.json')
    p.add_argument('--c3-fdc-roi',type=Path,help='扩展 C3 的 4S156 signed ROI mean 文件')
    p.add_argument('--expected-count',type=int,default=7582)
    p.add_argument('--output-root',type=Path,help='三入口结果的父目录')
    a=p.parse_args()
    if a.jobs<1 or a.seed<0 or a.expected_count<1:p.error('jobs 和 expected-count 必须为正数，seed 不能为负')
    if a.entry=='cv12' and a.stage in ('cv','spatial'):p.error('cv12 请选择 audit / pilot / run')
    if a.run_dir:a.run_dir=a.run_dir.expanduser().resolve(strict=True)
    a.cohorts=['C3','GB2']
    out=(a.output_root or (a.run_dir/'analysis17_4S156' if a.run_dir else ROOT/'results_17_4S156')).expanduser().resolve()/a.entry
    out.mkdir(parents=True,exist_ok=True)
    with s.lockfile(out):
        try:
            if a.entry=='cv12':
                from s17_cv12 import run
                run(a,out)
            else:
                run_branch(a,out)
        except Exception as e:
            (out/'last_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            print('本次未完成：',type(e).__name__,str(e),'\n日志',out/'last_error.txt',flush=True)
            return 1
    return 0

if __name__=='__main__':sys.exit(main())
