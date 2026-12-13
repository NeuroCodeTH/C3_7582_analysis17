"""4S156 shared primitives. Only load the existing local 15e and 16a pipeline."""
from __future__ import annotations
import os, sys, importlib, json, hashlib
from importlib import util
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("MPLBACKEND", "Agg")
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
configured_root = os.environ.get('ANALYSIS17_LEGACY_ROOT')
root_candidates = (Path(configured_root).expanduser().resolve(),) if configured_root else (
    HERE, *list(HERE.parents)[:3], Path.cwd())
ROOT = next((p for p in root_candidates
             if (p/"15e_gb2_14cov.py").is_file() and (p/"fdc_nt_cv_sas").is_dir()), None)
if ROOT is None:
    raise FileNotFoundError("请从原 C3_CV 目录运行，缺少 15e_gb2_14cov.py 或 fdc_nt_cv_sas")
V16 = "16a_fdc_spatial_null_4S156"
configured_v16 = os.environ.get('ANALYSIS17_16A')
v16_candidates = (Path(configured_v16).expanduser().resolve(),) if configured_v16 else (
    ROOT/(V16+".py"), HERE.parent/(V16+".py"), ROOT/'tran_17'/(V16+".py"))
v16 = next((path for path in v16_candidates if path.is_file()), None)
if v16 is None:
    raise FileNotFoundError("缺少原版 16a 脚本，请检查 C3_CV 或 tran 仓库根目录")
if hashlib.sha256(v16.read_bytes().replace(b"\r\n",b"\n")).hexdigest() != "ebf619e247e432cce982696e4a1e9645bead46ea6b2d840e9d81bc0a5170a115":
    raise ValueError("16a 版本与已验证版本不一致，请核对文件")
configured_engine = os.environ.get('ANALYSIS17_CV_CODE')
engine = Path(configured_engine).expanduser().resolve(strict=True) if configured_engine else ROOT/'fdc_nt_cv_sas'
if not (engine/'09_cv_mean_sdc.py').is_file() or not (engine/'upstream').is_dir():
    raise FileNotFoundError(f'CV 代码目录缺少 09_cv_mean_sdc.py 或 upstream/：{engine}')
sys.path[:0] = [str(HERE),str(engine),str(ROOT),str(ROOT/"fdc_nt_cv_sas"),str(v16.parent)]
spec = util.spec_from_file_location(V16, v16)
s = util.module_from_spec(spec)
sys.modules[V16] = s
spec.loader.exec_module(s)
s.ROOT, s.PROJECT, s.SAS = ROOT, ROOT.parent, ROOT/"fdc_nt_cv_sas"
configured_ref = os.environ.get('ANALYSIS17_LEGACY_REF')
s.REF = (Path(configured_ref).expanduser().resolve() if configured_ref else
         s.SAS/"results_full_cohort_fixed9/recomputed_cst_both_means")
sys.path[:0] = [str(HERE),str(engine),str(ROOT),str(s.SAS)]
s.m = importlib.import_module("15e_gb2_14cov")
s.ASSETS = s.unpack_assets()
import numpy as np
import pandas as pd
from functools import lru_cache
from scipy import __version__ as scipy_version
import statsmodels, sklearn
audit9 = importlib.import_module("09_cv_mean_sdc")
old11 = importlib.import_module("11_fold_effects_freeze9")
require, save = s.require, s.save
ATLAS = s.read_geometry()
METHODS = ("within","volume","within_volume")
TAGS = ("m3","m6","m12")

@lru_cache(maxsize=1)
def upstream():
    return audit9.get_upstream()

def fingerprint(config, data):
    modules = ('cv_models', 'cv_inputs', '08_run_repeated_cv', '09_cv_mean_sdc',
               '11_fold_effects_freeze9', '16_cv_fdc_sdc_incremental')
    engines = [Path(item.origin) for name in modules if (item := util.find_spec(name)) and item.origin]
    files=[*HERE.glob("s17_*.py"), *HERE.glob("17*.py"),v16,Path(s.m.__file__),*engines]
    state=dict(config=config, code={p.name:s.sha(p) for p in files},
               versions=[np.__version__,pd.__version__,scipy_version,sklearn.__version__,statsmodels.__version__],
               inputs={k:(audit9.fingerprint(v) if isinstance(v,pd.DataFrame) else s.arrsha(v))
                       for k,v in data.items()})
    state['digest']=hashlib.sha256(json.dumps(state,sort_keys=True,default=str).encode()).hexdigest()
    return state

def projection(x, Y, variant):
    return SpatialProjection(x, Y, variant)

class SpatialProjection:
    """Vectorized correlation for arbitrary numbers of maps with different supports.

    At each valid support the columns of Q are orthonormal sqrt(volume)-
    weighted anatomical indicators. Projecting sqrt(volume)*X off Q centers
    X with the correct weighted mean. The same operation applies to every null.
    """
    def __init__(self, x, Y, variant):
        require(variant in ('all',*METHODS), '未知空间方法 '+variant)
        require(x.ndim==2 and x.shape[1]==Y.shape[0]==156 and Y.shape[1]>=1, '分区维度异常')
        within = variant in ('within','within_volume')
        volume = variant in ('volume','within_volume')
        area = ATLAS.voxels.to_numpy(float) if volume else np.ones(156)
        anatomy = (ATLAS.block+'_'+ATLAS.hemi).to_numpy()
        self.N,self.M = len(x),Y.shape[1]
        self.masks = np.isfinite(Y)
        self.count = np.zeros((len(x),Y.shape[1]),int)
        self.parts = []
        px = np.isfinite(x)
        patients = s.grouped([m.tobytes() for m in px])
        for cols in s.grouped([m.tobytes() for m in self.masks.T]):
            for pts in patients:
                ii=np.flatnonzero(px[pts[0]] & self.masks[:,cols[0]])
                self.count[np.ix_(pts,cols)] = ii.size
                if ii.size < 3: continue
                sw=np.sqrt(area[ii]/area[ii].sum())
                if within:
                    Q=np.column_stack([np.where(anatomy[ii]==g,sw,0.) for g in np.unique(anatomy[ii])])
                    Q/=np.linalg.norm(Q,axis=0)
                else:
                    Q=sw[:,None]
                if len(ii)-Q.shape[1]<2: continue
                raw=x[np.ix_(pts,ii)]
                Z=raw*sw
                Z-=(Z@Q)@Q.T
                norm=np.linalg.norm(Z,axis=1)
                valid=norm>np.finfo(float).eps*30*np.max(np.abs(raw),axis=1)
                if valid.any():
                    self.parts.append((pts[valid],ii,cols,sw,Q,np.ascontiguousarray(Z[valid]/norm[valid,None])))

    def transform(self, Y):
        require(np.array_equal(self.masks,np.isfinite(Y)),"替代图改变了分区覆盖")
        z=np.full((self.N,self.M),np.nan)
        for pts,ii,cols,sw,Q,X in self.parts:
            raw=Y[np.ix_(ii,cols)]
            A=raw*sw[:,None]
            A-=Q@(Q.T@A)
            norm=np.linalg.norm(A,axis=0)
            good=norm>30*np.finfo(float).eps*np.max(np.abs(raw),axis=0)
            if good.any():
                R=X@(A[:,good]/norm[good])
                z[np.ix_(pts,cols[good])]=np.arctanh(np.clip(R,-.999999,.999999))
        return z

    def score(self,Y,coef,intercept):
        require(self.M==len(coef)+1,"递质列与评分系数数量不一致")
        z=self.transform(Y)
        return np.column_stack([z[:,:-1]@coef+intercept,z[:,-1],z[:,:-1]])

def fit_pca(z, selected):
    """Fit once per training roster. Signs are determined without the validation outcomes."""
    mat=z.loc[:,selected]
    require(mat.index.is_unique and mat.shape[1]>=2 and np.isfinite(mat.values).all() and
            (mat.nunique()>1).all(),"PCA 输入不完整、常量或重复 ID")
    pc=upstream()['05'].run_pca(mat)
    w=pd.Series(pc['components'][0],index=selected)
    sign,cos=old11.pc_anchor_direction(w,selected)
    anchor='equal_positive'
    if not sign:
        # For two negatively correlated inputs the equal-positive reference is orthogonal.
        anchor='first_nonzero_positive'
        sign=int(np.sign(w.iloc[np.flatnonzero(np.abs(w.to_numpy())>1e-8)[0]]))
    w=sign*w.to_numpy()
    center=np.mean(pc['x_scaled'],axis=0)
    mu,sd=pc['scaler_mean'],pc['scaler_scale']
    raw=pc['scores'][:,0]*sign
    post_mu, post_sd=raw.mean(),raw.std(ddof=1)
    require(np.isfinite(post_sd) and post_sd>0,'PC1 无变异')
    coef=w/sd/post_sd
    intercept=float((-(mu/sd+center)@w-post_mu)/post_sd)
    require(np.allclose(mat.values@coef+intercept,(raw-post_mu)/post_sd,atol=1e-8,rtol=1e-8),'PC1 冻结公式回算失败')
    return pd.DataFrame(dict(feature=selected, feature_order=np.arange(1,len(w)+1),n_pca=len(mat),
        fisher_z_mean=mu,fisher_z_scale_ddof0=sd,pca_center_z=center,oriented_pc1_weight=w,
        orientation_multiplier=sign,anchor_method=anchor,anchor_cosine=sign*cos,pc1_explained_variance=float(pc['explained_ratio'][0]),
        raw_pc1_mean=post_mu,raw_pc1_sd_ddof1=post_sd,unit_pc1_fisher_z_weight=coef,
        unit_pc1_intercept=intercept,map_orientation=-1))

def build_basis(pet,names,formula):
    sel=formula.feature.tolist()
    ix=[names.index(k) for k in sel]
    basis=pet[:,ix]
    w=formula.oriented_pc1_weight.to_numpy(float)
    # Preserve 15e spatial construction: common-support z, oriented loadings, sign -1.
    # The three sensitivity definitions apply to the patient-to-template correlations.
    risk=s.build_map(basis,w)
    return np.column_stack([basis,risk])

def projected(z,formula,map_z):
    sel=formula.feature.tolist()
    v=z[sel].to_numpy()@formula.unit_pc1_fisher_z_weight.to_numpy()+formula.unit_pc1_intercept.iloc[0]
    result=pd.DataFrame({'pc1':v,'mapscore':map_z},index=z.index)
    require(np.isfinite(result.values).all(),'PC1 或图谱评分存在无效值，未静默改变分析名单')
    return result

def pca_stability(formula,features):
    rows=[]
    for mode,g in formula.groupby('variant',sort=False):
        W=g.pivot(index=['repeat','fold'],columns='feature',values='oriented_pc1_weight')
        W=W.reindex(columns=features).fillna(0.).to_numpy()
        C=np.abs(W@W.T)[np.triu_indices(len(W),1)]
        ev=g.groupby(['repeat','fold']).pc1_explained_variance.first()
        rows.append(dict(variant=mode,n_folds=len(W),median_variance=ev.median(),
             cosine_median=np.median(C) if len(C) else np.nan,
             cosine_p10=np.quantile(C,.1) if len(C) else np.nan))
    return pd.DataFrame(rows)
