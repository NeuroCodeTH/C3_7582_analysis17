"""Original equal-ROI feature selection CV with all 12 C3 adjustment terms.

Each visit has its own 13-map screen and PCA. The same patient is held out
across visits. The original 09 names m3 / m4 denote base / base plus PC1.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from s17_common import s, audit9, fingerprint, save, require, TAGS, pca_stability
from s17_inputs import load_c3_cv
import numpy as np
import pandas as pd


def _eligible(f, t, cov):
    return f[t+"_mrs"].isin(range(7)) & f[cov].notna().all(axis=1)


def _check_inputs(data):
    cov, features = data["cov"], data["features"]
    require(len(cov) == len(set(cov)) == 12 and cov == list(s.m.C3_COV)
            and {"mean_fdc", "mean_sdc", "cst_load(%)"} <= set(cov),
            "C3 必须含更新 CST、mean_fdc、mean_sdc 等 12 项基础变量")
    up = audit9.get_upstream()
    require(all("mean_sdc" in up[k].known_continuous_covariates for k in ("04", "06")),
            "原筛选或模型设计未将 mean_sdc 作为连续变量")
    require(len(features) == len(set(features)) == 13 and
            features == [k.lower() for k in up["04"].feature_cols], "须从原 13 张图谱开始")
    folds = data["folds"]
    for t in TAGS:
        frame = data["frames"][t]
        ok = _eligible(frame, t, cov)
        require(frame.index.is_unique and frame.index.isin(folds.id).all(), f"{t} ID 或折号异常")
        require(ok.any() and np.isfinite(frame.loc[ok, features].to_numpy(float)).all(),
                f"{t} 合格患者有候选特征缺失，不能静默改变各模型分母")
        require((frame.loc[ok, cov+features].nunique() > 1).all(), f"{t} 存在常量协变量或递质特征")
    require(not folds.duplicated(["repeat", "id"]).any()
            and set(folds["repeat"]) == set(range(1, 21))
            and folds.groupby("id").size().eq(20).all()
            and set(folds.fold) == {1, 2, 3, 4, 5}, "原 20 轮患者折号不完整")


def _fit(key):
    t, rep, fold = key
    data = audit9.JOB_STATE
    cov, frame = data["covariates"], data["frames"][t]
    held = data["split"][rep].loc[frame.index].eq(fold)
    common = _eligible(frame, t, cov)
    tr = frame.loc[common & ~held]
    require((common & held).any(), f"{key} 留出折无合格患者")
    require((tr[cov].nunique() > 1).all(), f"{key} 训练折有常量协变量")
    mod = data["upstream"]["06"]
    y, x, drop = mod.build_design(tr, t+"_mrs", cov)
    cont, cat = mod.split_terms(tr, cov)
    k = len(cont) + sum(tr[col].nunique()-1 for col in cat)
    require(not drop and len(y) == len(tr) and "mean_sdc" in x and x.shape[1] == k
            and np.linalg.matrix_rank(np.column_stack((np.ones(len(x)), x.values))) == k+1,
            f"{key} 训练折未包含全部 12 项调整变量或矩阵秩不足")
    _, result = audit9.fit_job(key)
    result["diagnostics"].update(n_covariates=12, mean_sdc_included=True, n_design_base=k)
    return result


def _valid(key, result, features):
    diag = result["diagnostics"]
    require(diag["status"] in ("ok", "fallback"), f"{key} 模型失败：{diag['reason']}")
    require(diag["n_covariates"] == 12 and diag["mean_sdc_included"]
            and not diag["m3_dropped"] and not diag["m4_dropped"],
            f"{key} 存在协变量被丢弃")
    rows = result["screening"]
    require(len(rows) == diag["n_valid_tests"] == 13 and {r["feature"] for r in rows} == set(features),
            f"{key} 有效筛选不足 13 项：{[(r['feature'],r['error']) for r in rows if r['error']]}")
    for r in rows:
        p = r["p"]
        require(r["n"] == diag["n_train_model"] and p is not None and 0 <= p <= 1
                and np.isclose(r["p_bonferroni"], min(1., p*13), atol=1e-12)
                and r["selected"] == (min(1., p*13) <= .05),
                f"{key} {r['feature']} 训练样本或 Bonferroni 核对失败")
    selected = {r["feature"] for r in rows if r["selected"]}
    pca = result["pca"]
    require((len(selected) < 2 and diag["status"] == "fallback" and not pca)
            or (len(selected) >= 2 and diag["status"] == "ok"
                and len(pca) == len(selected) and {v["feature"] for v in pca} == selected
                and np.isclose(sum(v["weight"]**2 for v in pca), 1.)),
            f"{key} PCA 或回退状态与筛选不符")
    pred = result["predictions"]
    require(len(pred) == diag["n_test"] and len({r["id"] for r in pred}) == len(pred)
            and sum(r["eligible"] for r in pred) == diag["n_predicted"]
            and all(r["eligible"] == (r["status"] == "ok") for r in pred),
            f"{key} 不是全部合格患者都获得折外预测，未见结局等级数 {diag['n_unseen_outcome_level']}")


def _resume(base, key, digest, features):
    cp = audit9.checkpoint_path(base, key)
    if not cp.is_file():
        return False
    try:
        data = s.readj(cp)
        require(data["digest"] == digest and tuple(data["key"]) == key, "检查点来源不符")
        _valid(key, data, features)
    except (KeyError, TypeError, ValueError, ArithmeticError) as e:
        print(f"重新计算 {key}，检查点无效：{e}", flush=True)
        return False
    return True


def _fit_pending(base, state, data, keys, jobs):
    (base/"checkpoints").mkdir(exist_ok=True)
    pending = [k for k in keys if not _resume(base, k, state["digest"], data["features"])]
    done = len(keys)-len(pending)
    print(f"原分折共 {len(keys)} 项，复用 {done} 项，待拟合 {len(pending)} 项", flush=True)
    if not pending:
        return
    init = data["frames"], data["folds"], data["features"], data["cov"]
    pool = None
    key = None
    try:
        if jobs == 1:
            audit9.initialize_jobs(*init)
        else:
            pool = ProcessPoolExecutor(max_workers=min(jobs, len(pending)),
                                       initializer=audit9.initialize_jobs, initargs=init)
        width = max(1, 2*jobs)
        for offset in range(0, len(pending), width):
            group = pending[offset:offset+width]
            if pool:
                tasks = {pool.submit(_fit, k): k for k in group}
                entries = ((tasks[f], f) for f in as_completed(tasks))
            else:
                entries = ((k, None) for k in group)
            for key, future in entries:
                res = future.result() if future is not None else _fit(key)
                _valid(key, res, data["features"])
                audit9.write_json(audit9.checkpoint_path(base, key),
                                  dict(digest=state["digest"], key=key, **res))
                done += 1
                if done % 10 == 0 or done == len(keys) or res["diagnostics"]["status"] == "fallback":
                    print(f"{done}/{len(keys)} {key} {res['diagnostics']['status']}", flush=True)
    except Exception as exc:
        s.dumpj(base/"last_failure.json", dict(key=key, error=str(exc), digest=state["digest"]))
        raise
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)


def _summarize(base, dest, keys, data, assignments):
    tables = audit9.collect_results(base, keys)
    pred = audit9.add_losses(tables["predictions"])
    diag = tables["diagnostics"]
    require(not pred.duplicated(["timepoint", "repeat", "id"]).any(), "患者折外预测重复")
    ref = assignments.set_index(["repeat", "id"]).fold
    ix = pd.MultiIndex.from_frame(pred[["repeat", "id"]])
    require(np.array_equal(ref.reindex(ix).to_numpy(), pred.fold.to_numpy()), "折外预测和原折号不符")
    by_rep, by_tag = audit9.summarize(pred, diag)
    require(by_tag.complete_coverage.all() and by_tag.n_failed_folds.eq(0).all(), "存在无效折或预测覆盖不足")
    scr, pc = tables["screening"], tables["pca"]
    sel = scr.groupby(["timepoint", "feature"], sort=False).selected.agg(
        n_folds="size", n_selected="sum").reset_index()
    sel["selection_rate"] = sel.n_selected/sel.n_folds
    sel["selection_pct"] = 100*sel.selection_rate
    stability = []
    for t in TAGS:
        trained = pc.loc[pc.timepoint == t].rename(columns={"weight":"oriented_pc1_weight"}).copy()
        info = dict(timepoint=t, n_planned=int((diag.timepoint == t).sum()),
                    n_fallback=int(((diag.timepoint == t) & (diag.status == "fallback")).sum()),
                    n_folds=0, median_variance=np.nan, cosine_median=np.nan, cosine_p10=np.nan)
        if len(trained):
            trained["variant"] = t
            summary = pca_stability(trained, data["features"]).iloc[0].to_dict()
            info.update({k:v for k,v in summary.items() if k != "variant"})
        require(info["n_folds"]+info["n_fallback"] == info["n_planned"], f"{t} PCA 折数不符")
        stability.append(info)
    stability = pd.DataFrame(stability)
    for name, table in (("oof_predictions", pred), ("fold_screening", scr), ("fold_pca", pc),
                        ("fold_diagnostics", diag), ("gain_by_repeat", by_rep), ("gain_by_timepoint", by_tag),
                        ("nt_selection_by_timepoint", sel), ("pca_stability", stability)):
        save(table, dest/(name+".csv"))
    positive = by_rep.assign(positive=by_rep.delta_logloss.gt(0)).groupby("timepoint").positive.sum()
    view = by_tag[["timepoint", "delta_logloss", "n_fallback_folds"]].merge(stability, on="timepoint")
    view["n_positive"] = view.timepoint.map(positive)
    print(view[["timepoint", "delta_logloss", "n_positive", "n_folds", "n_fallback_folds",
                "median_variance", "cosine_median", "cosine_p10"]].round(6).to_string(index=False))


def run(a, out):
    """Validate, pilot or run C3's 12-covariate equal-ROI analysis with resumable folds."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    require(a.stage in ("audit", "pilot", "run") and a.jobs >= 1, "stage 或并行数错误")
    nr = {"audit":0, "pilot":1, "run":20}[a.stage]
    with TemporaryDirectory(dir=out) as tmp:
        source_run = getattr(a, 'run_dir', None)
        if source_run:
            from s17_7582_c3 import load_c3_cv as load_expanded
            data = load_expanded(s, Path(tmp), a)
        else:
            data = load_c3_cv(s, Path(tmp))
        _check_inputs(data)
        state = fingerprint(dict(analysis="C3_equal_ROI_12", folds=5, repeats=20,
                                features=data["features"], covariates=data["cov"], alpha=.05,
                                upstream=audit9.UPSTREAM_REV,
                                source_run=str(source_run) if source_run else None),
                            dict(**data["frames"], assignments=data["folds"]))
        base = out/state["digest"][:16]
        dest = base/a.stage
        dest.mkdir(parents=True,exist_ok=True)
        for f in Path(tmp).iterdir():
            if f.is_file():
                (dest/f.name).write_bytes(f.read_bytes())
    archive = base/"model_manifest.json"
    if archive.exists():
        require(s.readj(archive)["digest"] == state["digest"], "同名输入指纹出现冲突")
    s.dumpj(archive, state)
    print("C3 等权逐月 CV，训练内 13 项筛选和两个有序模型均含 12 项调整变量", data["cov"])
    print("本次输出", dest, flush=True)
    assignments = data["folds"].loc[data["folds"]["repeat"] <= (nr or 20)].reset_index(drop=True)
    save(assignments, dest/"fold_assignments.csv")
    manifest = dict(digest=state["digest"], stage=a.stage, status="checking",
                    settings=dict(covariates=data["cov"], features=data["features"],
                                  repeats=nr, folds=5, outcomes=list(TAGS), alpha=.05,
                                  assignment_fingerprint=audit9.fingerprint(assignments)),
                    inputs={r["month"]:r for r in pd.read_csv(dest/"c3_cv_input_counts.csv").to_dict("records")})
    audit9.write_json(dest/"run_manifest.json", manifest)
    if nr:
        keys = [(t,r,f) for r in range(1,nr+1) for f in range(1,6) for t in TAGS]
        _fit_pending(base, state, data, keys, a.jobs)
        _summarize(base, dest, keys, data, assignments)
    manifest["status"] = "complete" if nr else "checked"
    audit9.write_json(dest/"run_manifest.json", manifest)
    report = dict(path=str(dest), stage=a.stage, digest=state["digest"], repeats=nr,
                  status=manifest["status"])
    s.dumpj(dest/"completed.json",report)
    s.dumpj(out/f"latest_{a.stage}.json",report)
    print("C3 等权 12 项结果目录",dest,flush=True)
    return dest
