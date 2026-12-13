"""Paired ordinal models using 15e covariate encoding and 16a likelihood.

All scaling, categorical levels and model fits come from the training split.
The validation split is used only for prediction and scoring.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2, norm
from statsmodels.stats.multitest import multipletests

_TERMS = {"M0": (), "M1": ("pc1",), "M2": ("mapscore",), "M3": ("pc1", "mapscore")}
_PAIRS = (("M3", "M1"), ("M1", "M0"), ("M2", "M0"), ("M3", "M2"), ("M2", "M1"), ("M3", "M0"))
_TIMES = ("m3", "m6", "m12")
_Z95 = norm.ppf(0.975)


def _check_inputs(s, frame, scores, cov):
    if (len(cov) not in (12, 14) or len(set(cov)) != len(cov)
            or set(cov) not in (set(s.m.C3_COV), set(s.m.COV))
            or not {"mean_fdc", "mean_sdc", "cst_load(%)"}.issubset(cov)):
        raise ValueError("Require 12 C3 or 14 GB2 covariates including mean_sdc, mean_fdc and CST")
    if not frame.index.is_unique or frame.index.hasnans or not frame.columns.is_unique:
        raise ValueError("Missing/duplicate clinical IDs or duplicate variables")
    if scores is not None:
        if (not scores.columns.is_unique or not frame.index.equals(scores.index)
                or not set(_TERMS["M3"]).issubset(scores)):
            raise ValueError("Scores must have aligned IDs and both pc1 and mapscore columns")


def _eligible(frame, cov, outcome, mod):
    f = frame.loc[:, cov+[outcome]].copy()
    f[outcome] = mod.valid_mrs(f[outcome])
    f = f.dropna()
    # Remove unused categorical levels inherited from the unsplit roster.
    for name in mod.split_terms(f, cov)[1]:
        f[name] = f[name].astype(object)
    return f


def _design(mod, encode, train, test, cov, outcome):
    empty = [k for k in cov if train[k].nunique() < 2]
    if empty:
        raise ValueError(f"{outcome}: constant covariates in training data {empty}")
    y, x, dropped = mod.build_design(train, outcome, cov)
    cont, cat = mod.split_terms(train, cov)
    expected = len(cont) + sum(train[k].nunique()-1 for k in cat)
    if (dropped or not y.index.equals(train.index) or x.shape[1] != expected
            or not set(cont).issubset(x) or not x.columns.is_unique
            or "mean_sdc" not in x or not np.isfinite(x.to_numpy()).all()):
        raise ValueError(f"{outcome}: incomplete base design or omitted covariate {dropped}")
    if len(y) < max(20, x.shape[1]+5):
        raise ValueError(f"{outcome}: insufficient training N={len(y)}")
    xt = None
    if test is not None:
        xt, bad = encode(train, test, cov, x.columns, mod)
        if bad.ne("").any() or not np.isfinite(xt.to_numpy()).all() or not xt.index.equals(test.index):
            raise ValueError(f"{outcome}: invalid test encoding {bad[bad.ne('')].value_counts().to_dict()}")
        xt = xt.to_numpy(float)
    return y.to_numpy(int), x.to_numpy(float), xt


def _ordinal(s, y, x):
    fit = s.prepare_ordinal(y, x)
    # 16a fits on the orthonormal Q of centered X = QR. Recover coefficients,
    # covariance and cutpoints in the training coordinates for out-of-fold use.
    mu = x.mean(0)
    r = fit["x"].T @ (x - mu)
    p = x.shape[1]
    inv_r = np.linalg.solve(r, np.eye(p))
    b = inv_r @ fit["v"][:p]
    vcov = inv_r @ np.linalg.inv(fit["h"])[:p, :p] @ inv_r.T
    diag = np.diag(vcov)
    if not np.isfinite(np.r_[b, diag, fit["llf"]]).all() or (diag <= 0).any():
        raise ValueError("Invalid ordinal information matrix")
    cuts = np.cumsum(np.r_[fit["v"][p], np.exp(fit["v"][p+1:])])
    if not np.allclose((x-mu) @ b, fit["x"] @ fit["v"][:p], atol=1e-7, rtol=1e-7):
        raise ValueError("Unstable ordinal projection, inspect score collinearity")
    k = len(fit["v"])
    return dict(beta=b, se=np.sqrt(diag), mu=mu, cuts=cuts, levels=fit["labels"].astype(int),
                llf=fit["llf"], k=k, aic=2*(k-fit["llf"]), n_iter=fit["n_iter"])


def _loss(fit, xt, yt):
    eta = (xt-fit["mu"]) @ fit["beta"]
    cdf = expit(fit["cuts"][None, :] - eta[:, None])
    p = np.diff(np.column_stack((np.zeros(len(yt)), cdf, np.ones(len(yt)))), axis=1)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1.0):
        raise ValueError("Invalid ordinal probabilities")
    p7 = np.zeros((len(yt), 7))
    p7[:, fit["levels"]] = p
    # Same floor as 15e. A held-out outcome absent in training is explicitly flagged.
    return -np.log(np.maximum(p7[np.arange(len(yt)), yt], np.finfo(float).eps))


def _effect(term, fit, j, sd):
    # PC1 already measured in frozen development SDs. MapScore uses this training SD.
    unit = "1 C3 training SD" if term == "pc1" else "1 analysis sample SD"
    row = dict(term=term, unit=unit, score_sd_train=sd, beta=np.nan, se=np.nan,
               or_higher_mrs=np.nan, ci_low=np.nan, ci_high=np.nan, p_wald=np.nan)
    if fit is not None:
        div = sd if term == "pc1" else 1.
        beta, se = fit["beta"][j]/div, fit["se"][j]/div
        with np.errstate(over="ignore", under="ignore"):
            odds, lo, hi = np.exp(beta + np.array([0., -_Z95, _Z95])*se)
        if not np.isfinite([beta, se, odds, lo, hi]).all() or lo <= 0:
            raise ValueError("Non-finite CI, inspect separation or collinearity")
        row.update(beta=beta, se=se, or_higher_mrs=odds, ci_low=lo, ci_high=hi,
                   p_wald=2*norm.sf(abs(beta/se)))
    return row


def screen(s, d, z, cov):
    """Screen 13 maps per visit on training patients, using 04/06 treatment coding.

    Feature effects are per training SD, using valid-outcome rows before
    complete-case restriction as in 04. No failed test can reduce multiplicity.
    """
    cov = list(cov)
    _check_inputs(s, d, None, cov)
    if len(cov) != 12 or set(cov) != set(s.m.C3_COV):
        raise ValueError("Screening requires all 12 C3 covariates")
    if (not d.index.equals(z.index) or len(z.columns) != 13 or not z.columns.is_unique
            or set(z.columns).intersection(cov) or not np.isfinite(z.to_numpy(float)).all()):
        raise ValueError("Screening requires an aligned complete 13-feature Fisher Z matrix")
    mod, _, encode = s.m._c3_regression()
    rows = []
    for time in _TIMES:
        outcome = time+"_mrs"
        tr = _eligible(d, cov, outcome, mod)
        y, x, _ = _design(mod, encode, tr, None, cov, outcome)
        valid = z.loc[mod.valid_mrs(d[outcome]).notna()]
        mean = valid.mean(axis=0)
        sd = valid.std(axis=0, ddof=1)
        for feature in z.columns:
            try:
                if not np.isfinite(sd[feature]) or sd[feature] <= 0:
                    raise ValueError("zero or invalid Fisher Z SD")
                score = (z.loc[tr.index, feature].to_numpy(float)-mean[feature])/sd[feature]
                fit = _ordinal(s, y, np.column_stack((x, score)))
                beta, se = fit["beta"][-1], fit["se"][-1]
                p = 2*norm.sf(abs(beta/se))
                p_bon = min(1., 13*p)
                odds, lo, hi = np.exp(beta+np.array([0., -_Z95, _Z95])*se)
                if not np.isfinite([p, odds, lo, hi]).all() or lo <= 0:
                    raise ValueError("invalid Wald estimates")
                rows.append(dict(timepoint=time, feature=feature, n=len(tr), n_covariates=12,
                                 n_valid_tests=13, beta=beta, se=se, p=p, p_bonferroni=p_bon,
                                 selected=p_bon <= 0.05, status="ok", reason="",
                                 or_higher_mrs=odds, ci_low=lo, ci_high=hi,
                                 feature_sd=sd[feature], unit="1 training SD"))
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                raise ValueError(f"{time}/{feature}: failed 13-map screening: {exc}") from exc
    return pd.DataFrame(rows)


def evaluate(s, d, scores, cov, test=None, test_scores=None):
    """Return effects, pairwise comparisons, and patient-level out-of-fold losses.

    A missing scoring formula (scores=None) uses M0 predictions for all methods
    with explicit fallback labels. Non-estimable joint fits have missing M3
    effects, contrasts and losses, with a reason. Never omit a base covariate.
    """
    cov = list(cov)
    _check_inputs(s, d, scores, cov)
    if test is not None:
        if len(test.index.intersection(d.index)) or ((test_scores is None) != (scores is None)):
            raise ValueError("Training/holdout overlap or inconsistent score inputs")
        _check_inputs(s, test, test_scores, cov)
    elif test_scores is not None:
        raise ValueError("Test scores without a held-out roster")
    mod, _, encode = s.m._c3_regression()
    effects, contrasts, oof = [], [], []
    for time in _TIMES:
        outcome = time+"_mrs"
        tr = _eligible(d, cov, outcome, mod)
        va = None if test is None else _eligible(test, cov, outcome, mod)
        y, x, xt = _design(mod, encode, tr, va, cov, outcome)
        common = dict(timepoint=time, n=len(tr), n_covariates=len(cov), n_design_base=x.shape[1])
        if va is not None:
            yt = va[outcome].to_numpy(int)
            held = pd.DataFrame(dict(id=va.index.to_numpy(), timepoint=time, mrs=yt,
                                     unseen_outcome=~np.isin(yt, np.unique(y))))
        std, z, zt = {}, {}, {}
        if scores is not None:
            for term in _TERMS["M3"]:
                v = scores.loc[tr.index, term].to_numpy(float)
                mean, std[term] = np.mean(v), np.std(v, ddof=1)
                if not np.isfinite(std[term]) or std[term] <= 0:
                    raise ValueError(f"{time}: {term} missing or constant on training sample")
                z[term] = (v-mean)/std[term]
                if va is not None:
                    zt[term] = (test_scores.loc[va.index, term].to_numpy(float)-mean)/std[term]
                    if not np.isfinite(zt[term]).all():
                        raise ValueError(f"{time}: missing {term} on holdout sample")
        fitted, reasons = {}, {}
        for model, terms in _TERMS.items():
            fallback = bool(terms and scores is None)
            fit, reason = None, ""
            status = "fallback" if fallback else "ok"
            if fallback:
                reason = "Insufficient selected features; predictions use M0"
            else:
                try:
                    xx = np.column_stack([x]+[z[k] for k in terms])
                    fit = _ordinal(s, y, xx)
                    vals = [_effect(k, fit, x.shape[1]+j, std[k]) for j, k in enumerate(terms)]
                    if va is not None:
                        loss = _loss(fit, np.column_stack([xt]+[zt[k] for k in terms]), yt)
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    if model != "M3":
                        raise ValueError(f"{time} {model}: {exc}") from exc
                    fit, status, reason = None, "unavailable", str(exc)
            fitted[model] = fit
            reasons[model] = reason
            if fit is None:
                vals = [_effect(k, None, None, std.get(k, np.nan)) for k in terms]
            for v in vals:
                effects.append(dict(**common, model=model, status=status, reason=reason, **v))
            if va is not None:
                held["loss_"+model] = held["loss_M0"] if fallback else (loss if fit is not None else np.nan)
                held["status_"+model] = status
        if va is not None:
            oof.append(held)
        for new, old in _PAIRS:
            m, b = fitted[new], fitted[old]
            nested = set(_TERMS[old]) < set(_TERMS[new])
            lrt = p = delta = df = np.nan
            status = "ok"
            if m is None or b is None:
                status = "fallback" if scores is None else "unavailable"
            else:
                delta = m["aic"]-b["aic"]
                if nested:
                    df = m["k"]-b["k"]
                    stat = 2*(m["llf"]-b["llf"])
                    if df != len(_TERMS[new])-len(_TERMS[old]) or stat < -1e-5:
                        raise ValueError(f"{time} {new} vs {old}: invalid nested models")
                    lrt = max(0., stat)
                    p = chi2.sf(lrt, df)
            contrasts.append(dict(**common, comparison=new+"_vs_"+old, nested=nested, delta_aic=delta,
                                  lrt_df=df, lrt_chi2=lrt, p_lrt=p, status=status,
                                  reason=reasons[new] or reasons[old]))
    comparisons = pd.DataFrame(contrasts)
    comparisons["p_lrt_holm3"] = np.nan
    for _, idx in comparisons[comparisons.nested].groupby("comparison").groups.items():
        ps = comparisons.loc[idx, "p_lrt"]
        if ps.notna().all():
            comparisons.loc[idx, "p_lrt_holm3"] = multipletests(ps, method="holm")[1]
    return pd.DataFrame(effects), comparisons, (pd.concat(oof, ignore_index=True) if oof else pd.DataFrame())
