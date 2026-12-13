"""Conditional spatial inference. Preserve the C3-trained formula for every surrogate."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from s17_common import s, TAGS, ATLAS, np, pd, projection, save, require
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

def spatial(a,c,cohort,variant,formula,Y,expected,scores,folder,digest):
    """One synchronous map set for both scores and all visits; 16a mixed spatial engine."""
    n=99 if a.stage=='pilot' else 9999
    cache=folder/'spatial_checkpoints'
    res=folder/('pilot_99' if n==99 else 'formal_9999')
    cache.mkdir(exist_ok=True);res.mkdir(exist_ok=True)
    names=formula.feature.tolist()
    w=formula.oriented_pc1_weight.to_numpy()
    null=s.JointNull(ATLAS,np.asarray(s.ASSETS['nonctx'],float),Y[:,:-1],w,'mixed')
    save(pd.DataFrame(null.scopes),res/'randomization_blocks.csv')
    proj=projection(c['x'],Y,variant)
    coef=formula.unit_pc1_fisher_z_weight.to_numpy()
    b=float(formula.unit_pc1_intercept.iloc[0])
    raw=proj.score(Y,coef,b)
    require(np.allclose(raw[:,:2],scores[['pc1','mapscore']],rtol=1e-8,atol=1e-8),
            '空间检验的两评分未能复现拟合值')
    contexts=[]
    d=c['d']
    mod=s.m._c3_regression()[0]
    for tag in TAGS:
        ix=np.flatnonzero(d[[tag+'_mrs',*c['cov']]].notna().all(axis=1))
        m=d.iloc[ix]
        y,X,dropped=mod.build_design(m,tag+'_mrs',c['cov'])
        require(not dropped and 'mean_sdc' in X and y.index.equals(m.index),'空间检验基础模型删项或丢失样本')
        contexts.append((tag,ix,s.prepare_ordinal(y.to_numpy(),X.to_numpy(float))))
    obs=s.tests_for(raw,contexts,2)
    ref=expected.set_index(['timepoint','comparison'])
    for i,(tag,ix,ctx) in enumerate(contexts):
        for j,comparison in enumerate(['M1_vs_M0','M2_vs_M0']):
            row=ref.loc[(tag,comparison),:]
            require(len(ix)==int(row.n) and np.isclose(obs[i,j,0],row.lrt_chi2,atol=1.e-5,rtol=1.e-5),
                    f'{tag} {comparison} 与完整模型的 LRT 不符')
    done=s.collect(cache,digest,n)
    todo=[k for k in range(1,n+1) if k not in done]
    print(cohort,variant,'条件空间检验，图谱数',len(names),'完成',len(done),'待算',len(todo),flush=True)
    if todo:
        args=(null,proj,coef,b,contexts,2,a.seed)
        with ProcessPoolExecutor(max_workers=min(a.jobs,len(todo)),initializer=s.init_worker,initargs=args) as pool:
            for pos in range(0,len(todo),100):
                batch=list(pool.map(s.trial,todo[pos:pos+100],chunksize=1))
                bad=[(i,e) for i,*_,e in batch if e is not None]
                if bad:
                    s.dumpj(res/'failure.json',dict(failures=bad))
                    raise ValueError(f'{cohort} {variant} 空间拟合失败，未删除失败轮次：{bad[0]}')
                s.write_checkpoint(cache/('block_%06d_%06d.npz'%(batch[0][0],batch[-1][0])),batch,digest)
                if pos%500==0 or pos+100>=len(todo):
                    print('空间进度',cohort,variant,len(done)+pos+len(batch),'/',n,flush=True)
        done=s.collect(cache,digest,n)
    require(set(done)==set(range(1,n+1)),'空间检查点不完整')
    rows=[done[i] for i in range(1,n+1)]
    stats=np.stack([v[0] for v in rows])[:,:,:,0]
    angles=np.array([v[2] for v in rows])
    fixed=np.array([v[3] for v in rows])
    unique=len(set(str(v[4]) for v in rows))
    require(unique>1 and np.isfinite(stats).all(),'空间随机化无有效变化')
    s.qcs(null,np.stack([v[1] for v in rows]),angles,fixed,res,names+['risk_map'])
    detail=pd.DataFrame(stats.reshape(n,-1),columns=[t+'_'+z for t in TAGS for z in s.FIT_KEYS])
    detail.insert(0,'rep',range(1,n+1))
    detail['cortex_mean_assignment_degrees']=angles
    detail['cortex_fixed_roi']=fixed
    save(detail,res/'null_lrt.csv')
    obs=obs[:,:,0]
    indices=(stats>=obs[None,:,:]-1e-9).sum(axis=0)
    ps=(indices+1)/(n+1)
    maximum=stats.max(axis=(1,2))
    results=[]
    for i,(t,ix,_) in enumerate(contexts):
        for j,score in enumerate(s.FIT_KEYS):
            v=stats[:,i,j]
            row=dict(cohort=cohort,variant=variant,timepoint=t,score=score,n=len(ix),
                     n_features=len(names),lrt=obs[i,j],p_ordinary_lrt=chi2.sf(obs[i,j],1),
                     n_null=n,null_p50=np.median(v),null_p95=np.quantile(v,.95))
            if a.stage!='pilot':
                row.update(exceed=int(indices[i,j]),p_spatial=ps[i,j],
                           p_maxT6=(1+(maximum>=obs[i,j]-1.e-9).sum())/(n+1),
                           mcse=np.sqrt(ps[i,j]*(1-ps[i,j])/(n+1)))
            results.append(row)
    tab=pd.DataFrame(results)
    if a.stage!='pilot':
        tab['p_holm6']=multipletests(tab.p_spatial,method='holm')[1]
    save(tab,res/('pilot_diagnostics.csv' if n==99 else 'spatial_results.csv'))
    s.dumpj(res/'completed.json',dict(n_null=n,unique_map_sets=unique,seed=a.seed,digest=digest,
        fixed_formula=True,conditional_on_selected_features=True,variant=variant,cohort=cohort))
    return tab

def combine_spatial(tables,stage):
    r=pd.concat(tables,ignore_index=True)
    if stage!='pilot':
        # Three methods x two scores x three visits in each cohort, never choose a winning subset.
        r['p_holm18']=np.nan
        for _,idx in r.groupby('cohort').groups.items():
            p=r.loc[idx,'p_spatial'].to_numpy()
            require(0<len(p)<=18,'空间检验数量异常')
            r.loc[idx,'p_holm18']=multipletests(np.r_[p,np.ones(18-len(p))],method='holm')[1][:len(p)]
    return r
