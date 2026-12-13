"""Rebind Analysis 17 sensitivity models to expanded C3 inputs and fixed GB2 inputs."""
from __future__ import annotations

from pathlib import Path

from s17_7582_c3 import load_shared_c3
from s17_common import ATLAS, METHODS, TAGS, fit_pca, np, pd, projection, require, s, save
from s17_inputs import _c3_table, load as load_historical


def _archive_c3_check(current, previous, out):
    current_ids = current['d'].index
    previous_ids = previous['d'].index
    shared = current_ids.intersection(previous_ids)
    require(len(shared) > 0, '新旧 C3 的原始 4S156 FDC 无共同患者，请核查 ID 与文件。')
    old = previous['x'][previous_ids.get_indexer(shared)]
    new = current['x'][current_ids.get_indexer(shared)]
    equal = np.isclose(old, new, atol=1e-8, rtol=1e-7, equal_nan=True)
    common_finite = np.isfinite(old) & np.isfinite(new)
    detail = dict(n_shared=len(shared), n_same=int(equal.all(axis=1).sum()),
                  n_different_values=int((~equal).sum()), n_finite_comparisons=int(common_finite.sum()),
                  max_abs_difference=float(np.max(np.abs(old[common_finite] - new[common_finite])))
                  if common_finite.any() else None)
    s.dumpj(out/'c3_signed_roi_archive_agreement.json', detail)
    require(equal.all(), '重叠患者的 4S156 ABS(有符号分区均值) 与原 15e/16a 来源不一致，'
                         '详见 c3_signed_roi_archive_agreement.json。')


def _staged_fisherz_audit(current, features, equal_roi_z, visits, new_ids, out):
    """Report agreement with staged visit tables, which can use another ABS estimator."""
    rows = []
    for tag, frame in visits.items():
        for label, ids in (('all', current['d'].index),
                           ('new', current['d'].index[current['d'].index.isin(new_ids)])):
            shared = frame.index.intersection(ids)
            original = frame.loc[shared, features].to_numpy(float)
            projected = equal_roi_z.loc[shared].to_numpy(float)
            for j, feature in enumerate(features):
                old_finite = np.isfinite(original[:, j])
                new_finite = np.isfinite(projected[:, j])
                common = old_finite & new_finite
                delta = np.abs(original[common, j] - projected[common, j])
                rows.append(dict(timepoint=tag, population=label, feature=feature, n_overlap=len(shared),
                                 n_staged_finite=int(old_finite.sum()), n_joint_finite=int(common.sum()),
                                 n_staged_valid_projection_missing=int((old_finite & ~new_finite).sum()),
                                 n_with_abs_z_difference_gt_1e_5=int((delta > 1e-5).sum()),
                                 max_abs_z_diff=float(delta.max()) if len(delta) else None))
    if rows:
        save(pd.DataFrame(rows), out/'c3_expanded_staged_fisherz_agreement.csv')


def _retain_complete_projections(current, pet, features, visits, new_ids, out):
    d, x, folds = (current[key] for key in ('d', 'x', 'folds'))
    require(d.index.is_unique and not d.index.hasnans and x.shape == (len(d), 156),
            '新 C3 临床、患者 ID 与 4S156 分区矩阵未对齐。')
    equal_roi_z = pd.DataFrame(projection(x, pet, 'all').transform(pet), index=d.index, columns=features)
    _staged_fisherz_audit(current, features, equal_roi_z, visits, new_ids, out)
    usable = {method: np.isfinite(projection(x, pet, method).transform(pet)).all(axis=1) for method in METHODS}
    keep = np.logical_and.reduce(list(usable.values()))
    is_new = d.index.isin(new_ids)
    rows = []
    for method, valid in [*usable.items(), ('all_three', keep)]:
        rows.append(dict(method=method, n_raw_roi=len(d), n_new_raw_roi=int(is_new.sum()),
                         n_projection_complete=int(valid.sum()),
                         n_new_projection_complete=int((valid & is_new).sum())))
    save(pd.DataFrame(rows), out/'c3_sensitivity_projection_coverage.csv')
    require(int(keep.sum()) >= 2, '新 C3 三种方法共同有效的患者不足两名，请检查投影覆盖报告。')
    d, x = d.loc[keep].copy(), x[keep]
    folds = folds.loc[folds.id.isin(d.index)].copy()
    require(not folds.duplicated(['repeat', 'id']).any() and len(folds) == len(d)*20
            and set(folds['repeat']) == set(range(1, 21))
            and folds.groupby('repeat').fold.nunique().eq(5).all(),
            '扩展 C3 的投影样本缺少完整 20 轮五折分配。')
    d.attrs = {}
    current = dict(current, d=d, x=x, folds=folds)
    counts = []
    is_new = d.index.isin(new_ids)
    for tag in TAGS:
        valid = d[f'{tag}_mrs'].notna()
        complete = d[[f'{tag}_mrs', *current['cov']]].notna().all(axis=1)
        counts.append(dict(timepoint=tag, n_pooled_projection=len(d), n_new_pooled_projection=int(is_new.sum()),
                           n_valid_mrs=int(valid.sum()), n_new_valid_mrs=int((valid & is_new).sum()),
                           n_model_ready=int(complete.sum()), n_new_model_ready=int((complete & is_new).sum())))
    save(pd.DataFrame(counts), out/'c3_sensitivity_model_counts.csv')
    outcomes = [f'{tag}_mrs' for tag in TAGS]
    ready_any = d[current['cov']].notna().all(axis=1) & d[outcomes].notna().any(axis=1)
    n_new_ready = int((ready_any & is_new).sum())
    return current, dict(n_c3_projection_ready=len(d), n_new_c3_projection_ready=int(is_new.sum()),
                         n_new_model_ready_any_visit=n_new_ready, model_counts=counts)


def _attach_signed_roi(a, run, expanded, legacy, new_ids, out):
    qc = s.readj(run/'spatial_qc.json')
    path = Path(a.c3_fdc_roi or (Path(qc['c3'])/'FDC_SIGNED_ROI_mean_4S156.csv')).expanduser().resolve(strict=True)
    digest = s.sha(path)
    raw_ids = _c3_table(s, path).index
    cohort = expanded['d'].index
    matched = cohort.intersection(raw_ids, sort=False)
    required = cohort.intersection(legacy['d'].index)
    counts = []
    for timepoint, ids in [('pooled', cohort), *((tag, expanded['frames'][tag].index) for tag in TAGS)]:
        available = ids.isin(raw_ids)
        novel = ids.isin(new_ids)
        counts.append(dict(timepoint=timepoint, n_roster=len(ids), n_new_roster=int(novel.sum()),
                           n_signed_roi=int(available.sum()), n_new_signed_roi=int((available & novel).sum())))
    save(pd.DataFrame(counts), out/'c3_sensitivity_raw_roi_coverage.csv')
    require(required.isin(raw_ids).all(), '4S156 signed ROI 矩阵缺少一部分原 15e C3 患者，请提供完整扩展矩阵。')
    require(len(matched) > 1, '4S156 signed ROI 与新 C3 随访并集匹配不足两人。')
    x = s.fdc_table(path, matched)
    require(s.sha(path) == digest, '4S156 signed ROI 文件在读取期间已改变。')
    d = expanded['d'].loc[matched].copy()
    current = dict(d=d, x=x, folds=expanded['folds'], cov=expanded['cov'])
    metadata = dict(signed_roi=str(path), signed_roi_sha256=digest, raw_roi_counts=counts)
    return current, metadata


def load_sensitivity(a, run, out):
    """Use old 15e for immutable validation inputs and rebind only the C3 branch."""
    run, out = Path(run), Path(out)
    expanded_out = out/'expanded_c3'
    legacy = load_historical(s, run, out/'historical_15e', all13=a.entry == 'union13')
    expanded = load_shared_c3(s, expanded_out, a)
    new_ids = expanded['new_ids']
    current, metadata = _attach_signed_roi(a, run, expanded, legacy['C3'], new_ids, expanded_out)
    _archive_c3_check(current, legacy['C3'], expanded_out)
    require(legacy['features'] == expanded['features'] if a.entry == 'union13'
            else set(legacy['features']).issubset(expanded['features']),
            '历史锁定图谱与扩展 C3 的候选图谱列不匹配。')
    current, coverage = _retain_complete_projections(
        current, legacy['pet'], legacy['features'], expanded['frames'], new_ids, expanded_out)
    historical_ids = legacy['C3']['d'].index
    metadata.update(coverage, n_new_clinical=len(new_ids), n_gb2_locked=len(legacy['GB2']['d']),
                    n_historical_c3_pca=len(historical_ids),
                    n_historical_c3_in_expanded_visit_union=int(historical_ids.isin(expanded['d'].index).sum()),
                    n_historical_c3_in_sensitivity=int(historical_ids.isin(current['d'].index).sum()),
                    run15=str(run.resolve()), run15_manifest_sha256=s.sha(run/'run_manifest.json'),
                    expanded_binding_sha256=s.sha(expanded_out/'c3_7582_input_binding.json'))
    s.dumpj(expanded_out/'c3_7582_sensitivity_binding.json', metadata)
    require(coverage['n_new_c3_projection_ready'] > 0,
            '新增 C3 被试中无人通过三种 4S156 投影。请检查扩展 signed ROI 来源与投影覆盖表。')
    require(coverage['n_new_model_ready_any_visit'] > 0,
            '通过三种投影的新增 C3 被试中，无人在任一随访时点同时具备有效 mRS 和 12 项协变量。'
            '请检查 c3_sensitivity_model_counts.csv。')
    save(current['folds'], expanded_out/'sensitivity_fold_assignments.csv')
    print(f"扩展 C3 三种方法共同符合投影条件 {coverage['n_c3_projection_ready']} 人，"
          f"其中临床新纳入 {coverage['n_new_c3_projection_ready']} 人，至少一个随访时点可建模的新增被试 "
          f"{coverage['n_new_model_ready_any_visit']} 人。", flush=True)
    return dict(legacy, C3=current, _legacy=legacy, sensitivity_meta=metadata)


def validate_sensitivity(data, out):
    """Check old/new implementation equivalence on the expanded ROI matrix."""
    out = Path(out)
    ix = [data['features'].index(key) for key in data['nine']]
    pet = data['pet'][:, ix]
    current = data['C3']
    original = pd.read_csv(s.REF/'frozen9_formula.csv').set_index('feature').loc[data['nine']]
    Y = np.column_stack((pet, s.build_map(pet, original.oriented_pc1_weight.to_numpy())))
    check = []
    args = (Y, original.unit_pc1_fisher_z_weight.to_numpy(), float(original.unit_pc1_intercept.iloc[0]))
    for method in ('all', 'volume', 'within'):
        old_score = s.Projection(current['x'], Y, ATLAS, method).score(*args)
        new_score = projection(current['x'], Y, method).score(*args)
        require(np.allclose(old_score, new_score, atol=1e-7, rtol=1e-7, equal_nan=True),
                '新 C3 数据的 16a 投影实现对照不一致。')
        jointly_finite = np.isfinite(old_score) & np.isfinite(new_score)
        diff = np.abs(old_score[jointly_finite] - new_score[jointly_finite])
        check.append(dict(variant=method, n_patients=len(current['d']), n_finite=int(jointly_finite.sum()),
                          old_projection_max_abs_diff=float(diff.max()) if len(diff) else None))
    save(pd.DataFrame(check), out/'c3_expanded_projection_16a_check.csv')

    z = pd.DataFrame(projection(current['x'], pet, 'all').transform(pet),
                     columns=data['nine'], index=current['d'].index).dropna()
    recalibrated = fit_pca(z, data['nine']).set_index('feature')
    weights = recalibrated['oriented_pc1_weight'].rename('expanded_equal_roi_weight').to_frame()
    weights['historical_equal_roi_weight'] = original['oriented_pc1_weight']
    weights['n_pca_expanded'] = len(z)
    save(weights.rename_axis('feature').reset_index(), out/'c3_expanded_equal_roi_loadings.csv')
