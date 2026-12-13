"""Patient-level 20 x 5 CV for fixed-nine and C3 training-only union selection."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys, os
from s17_common import (s, TAGS, np, pd, fit_pca, projection, build_basis, projected, save, require,
                        pca_stability, audit9)
from s17_models import evaluate, screen

PAIRS = [('M1','M0'),('M2','M0'),('M3','M0'),('M3','M1'),('M3','M2'),('M2','M1')]

def select(d,z,cov,mode):
    if mode=='fixed9':
        require(z.shape[1]==9,'固定九图必须只有九个特征')
        return list(z),None
    q=screen(s,d,z,cov)
    require(len(q)==39 and q.groupby('timepoint').size().eq(13).all() and q.p.notna().all(),
            '每个训练集均应有 3×13 项有效检验')
    chosen=set(q.loc[q.selected,'feature'])
    q['in_union']=q.feature.isin(chosen)
    return [f for f in z if f in chosen],q

def predict_scores(c,variant,z,formula,Y):
    # Map depends on train-only loadings. The feature matrix z depends on each patient's
    # own FDC and fixed normative maps only, not on other patients or labels.
    maps=projection(c['x'],Y[:,[-1]],variant).transform(Y[:,[-1]])[:,0]
    return projected(z,formula,maps)

def paired_boot(g,seed,B=2000):
    # Rows are patients, averaged over repeats, never independent patient-repeats.
    rng=np.random.default_rng(seed)
    vals=g.to_numpy()
    sims=[]
    for j in range(0,B,32):
        ix=rng.integers(0,len(g),size=(min(B-j,32),len(g)))
        sims.append(vals[ix].mean(axis=1))
    return pd.DataFrame(np.concatenate(sims),columns=g.columns)

def gain_stats(oof,cohort,variant,repeats,seed):
    require(not oof.duplicated(['id','timepoint','repeat']).any(),'重复折外记录')
    agg=[]; summary=[]
    for j,t in enumerate(TAGS):
        f=oof[oof.timepoint==t].sort_values(['id','repeat'])
        require(len(f)>0 and f.groupby('id').size().eq(repeats).all() and
                set(f['repeat'])==set(range(1,repeats+1)),f'{t} 重复次数或名单不全')
        x=f[['loss_M0','loss_M1','loss_M2','loss_M3']].copy()
        x.columns=['M0','M1','M2','M3']
        require(np.isfinite(x.iloc[:,:3].to_numpy()).all(),f'{t} 基础或单项预测缺失')
        by=x.groupby(f['repeat']).mean()
        ind=x.groupby(f['id']).mean()
        missing=x.isna().any()
        by.loc[:,missing]=np.nan
        ind.loc[:,missing]=np.nan
        dist=paired_boot(ind,seed+1000+j)
        for new,base in PAIRS:
            comp=new+'_vs_'+base
            by[comp]=by[base]-by[new]
            ok=not(missing[new] or missing[base])
            lo,hi=np.quantile(dist[base]-dist[new],[.025,.975]) if ok else (np.nan,np.nan)
            summary.append(dict(cohort=cohort,variant=variant,timepoint=t,comparison=comp,
              status='ok' if ok else 'incomplete',n=len(ind),repeats=repeats,
              n_positive=int((by[comp]>0).sum()) if ok else np.nan,
              n_fallback=int(f.loc[f.status_M1=='fallback',['repeat','fold']].drop_duplicates().shape[0]),
              mean_ref_loss=ind[base].mean(),mean_new_loss=ind[new].mean(),gain=by[comp].mean(),
              ci_low=lo,ci_high=hi,n_unseen=int(f.unseen_outcome.sum())))
        agg.append(by.reset_index().assign(timepoint=t,variant=variant,cohort=cohort))
    return pd.DataFrame(summary),pd.concat(agg,ignore_index=True)

def init_cv(c,z,pet,mode,cohort,variant,fixed):
    global STATE
    split=c['folds'].pivot(index='id',columns='repeat',values='fold').loc[c['d'].index]
    STATE=(c,z,pet,mode,cohort,variant,fixed,split)

def one_fold(key):
    r,k=key
    c,z,pet,mode,cohort,variant,fixed,split=STATE
    held=split[r].eq(k)
    d=c['d']
    train,test=d.loc[~held],d.loc[held]
    require(len(test)>0 and len(train)>0 and not len(train.index.intersection(test.index)),'患者折号冲突')
    ft,screening,sc=None,None,None
    if cohort=='C3':
        train_z=z.loc[train.index]
        chosen,screening=select(train,train_z,c['cov'],mode)
        if len(chosen)>=2:
            ft=fit_pca(train_z,chosen)
            Y=build_basis(pet,list(z),ft)
            sc=predict_scores(c,variant,z,ft,Y)
            ft['map_valid_roi']=np.isfinite(Y[:,-1]).sum()
        nselected=len(chosen)
    else:
        sc=fixed
        nselected=z.shape[1]
    eff,comp,oof=evaluate(s,train,None if sc is None else sc.loc[train.index],c['cov'],
                          test=test,test_scores=None if sc is None else sc.loc[test.index])
    if sc is not None:
        oof[['pc1','mapscore']]=sc.loc[oof.id,['pc1','mapscore']].to_numpy()
    info=dict(status='fallback' if sc is None else 'ok',n_training_ids=len(train),n_held_ids=len(test),
              n_selected=nselected,n_predictions=len(oof),n_unseen=int(oof.unseen_outcome.sum()),
              n_joint_unavailable=int(oof.status_M3.eq('unavailable').sum()),
              n_adjust=len(c['cov']),mean_sdc=True,repeat=r,fold=k)
    out=dict(diagnostics=[info])
    for name,frame in [('oof',oof),('screening',screening),('pca',ft),('effects',eff),('comparisons',comp)]:
        if frame is not None:out[name]=frame.assign(repeat=r,fold=k).to_dict('records')
    return key,out

def cv(a,cohort,c,z,pet,variant,base,fixed=None):
    repeats=1 if a.stage=='pilot' else 20
    output=base/('pilot_cv' if repeats==1 else 'cv20')
    output.mkdir(exist_ok=True)
    cache=base/'cv_checkpoints'
    cache.mkdir(exist_ok=True)
    keys=[(r,k) for r in range(1,repeats+1) for k in range(1,6)]
    def dest(key):return cache/('r%02d_f%d.json'%key)
    def usable(key):
        if not dest(key).is_file(): return False
        try:
            row=s.readj(dest(key))
            diag=row['diagnostics'][0]
            require((diag['repeat'],diag['fold'])==key and len(row['oof'])==diag['n_predictions']
                    and diag['mean_sdc'] and diag['n_adjust']==len(c['cov']), '错误训练折')
            if cohort=='C3':
                require(len(row.get('pca',[]))==(diag['n_selected'] if diag['n_selected']>=2 else 0),
                        '检查点缺少 PCA')
                if a.entry=='union13':require(len(row['screening'])==39,'缺少训练折筛选')
            return True
        except (ValueError,KeyError,TypeError,IndexError,OSError):
            print('重算无效检查点',key,flush=True)
            return False
    todo=[key for key in keys if not usable(key)]
    print(cohort,variant,'CV 待算折数',len(todo),'/',len(keys),flush=True)
    if todo:
        args=(c,z,pet,a.entry,cohort,variant,fixed)
        with ProcessPoolExecutor(max_workers=min(a.jobs,len(todo)),initializer=init_cv,initargs=args) as ex:
            for j,(key,result) in enumerate(ex.map(one_fold,todo),1):
                audit9.write_json(dest(key),result)
                if j==len(todo) or j%10==0:print(cohort,variant,'CV',j+len(keys)-len(todo),'/',len(keys),flush=True)
    tables={}
    for key in keys:
        part=s.readj(dest(key))
        for kind,rows in part.items():
            frame=pd.DataFrame.from_records(rows)
            require(frame['repeat'].eq(key[0]).all() and frame.fold.eq(key[1]).all(),'断点折号不一致')
            tables.setdefault(kind,[]).append(frame)
    T={k:pd.concat(v,ignore_index=True).assign(variant=variant,cohort=cohort) for k,v in tables.items()}
    for kind,df in T.items():
        save(df,output/(kind+'.csv'))
    cvdata=T['oof']
    ref=c['folds'].set_index(['repeat','id']).fold
    lookup=pd.MultiIndex.from_frame(cvdata[['repeat','id']])
    require(np.array_equal(ref.reindex(lookup).to_numpy(),cvdata.fold.to_numpy()),'预测与原患者折号不符')
    require(not cvdata.unseen_outcome.any(),'有结局等级未在训练折出现，查看 oof.csv，停止报告正式增益')
    d=c['d']
    for t in TAGS:
        expected=d.dropna(subset=[t+'_mrs',*c['cov']]).index
        part=cvdata[cvdata.timepoint==t]
        require(len(part)==len(expected)*repeats and set(part.id)==set(expected),f'{cohort} {t} OOF样本丢失')
    if 'pca' in T:
        st=pca_stability(T['pca'],list(z))
        st['scheduled']=len(keys)
        save(st,output/'stability.csv')
    if 'screening' in T:
        sc=T['screening']
        sel=sc.pivot_table(index='feature',columns='timepoint',values='selected',aggfunc='mean')
        sel['union']=sc.drop_duplicates(['feature','repeat','fold']).groupby('feature').in_union.mean()
        sel=sel[[*TAGS,'union']].reset_index()
        sel['n_train_folds']=len(keys)
        save(sel,output/'selection_rates.csv')
    gain,by=gain_stats(cvdata,cohort,variant,repeats,a.seed)
    save(gain,output/'oof_gain.csv')
    save(by,output/'gain_by_repeat.csv')
    for table,col in [('effects','or_higher_mrs'),('comparisons','delta_aic')]:
        key=['timepoint','model','term'] if table=='effects' else ['timepoint','comparison']
        stat=T[table].groupby(key)[col].agg(n='count',p025=lambda a:a.quantile(.025),
                                            median='median',p975=lambda a:a.quantile(.975)).reset_index()
        stat['planned_folds']=len(keys)
        save(stat,output/(col+'_fold_distribution.csv'))
    degraded=gain.status.ne('ok').any() or cvdata.unseen_outcome.any()
    if degraded:
        print('注意：联合模型未完整估计或出现未见结局，详见 diagnostics.csv，未对缺失的联合增益作推断。')
    return gain
