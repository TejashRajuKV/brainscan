"""Check portable research tables without requiring the private datasets."""
import numpy as np
import pandas as pd
import torch

from experiments.mri_study import METHODS, MODELS, ROOT, STRESS, preprocess
from src.models.checkpoints import CHECKSUMS

STUDY = ROOT / 'docs/study'


def test_preprocessing_views():
    x = torch.linspace(0, 1, 224 * 224).reshape(1, 224, 224)
    original = x.clone()
    for method in METHODS:
        y = preprocess(x, method, np.linspace(0, 1, 256))
        assert torch.equal(x, original)
        assert torch.isfinite(y).all() and 0 <= y.min() <= y.max() <= 1
        if method == 'tta':
            assert torch.equal(y.flip(-1), x)
        if method == 'zscore':
            assert abs(float(y[(x * 255).round() > 10].mean()) * 255 - 71.694) < .01


def test_seed_tables():
    ck = pd.read_csv(STUDY / 'checkpoints.csv')
    assert len(ck) == ck.sha256.nunique() == 21
    assert set(ck[ck.seed == 42].sha256) == set(CHECKSUMS.values())
    assert (ck.replay_matches_out_of_4 == 4).all()
    scores = ck.pivot(index='model', columns='seed', values='accuracy')
    summary = pd.read_csv(STUDY / 'three_seed_summary.csv').set_index('model').loc[scores.index]
    for seed in [42, 123, 2026]:
        np.testing.assert_allclose(scores[seed], summary[str(seed)])
    np.testing.assert_allclose(scores.mean(axis=1), summary.mean_accuracy)
    np.testing.assert_allclose(scores.std(axis=1), summary.sd_accuracy)
    external = pd.read_csv(STUDY / 'external_b/metrics.csv')
    assert len(external) == 42 and (external.correct == external.accuracy * 2).all()
    avg = pd.read_csv(STUDY / 'external_b/average.csv').set_index('model')
    for method in ('baseline', 'zscore'):
        group = external[external.method == method].groupby('model').accuracy
        np.testing.assert_allclose(group.mean().loc[avg.index], avg[method], atol=1e-5)
        np.testing.assert_allclose(group.std().loc[avg.index], avg[method + '_SD'], atol=1e-5)


def test_study_consistency():
    cross = pd.read_csv(STUDY / 'accuracy_by_dataset.csv').set_index('model')
    assert set(cross.index) == set(MODELS) | {'ensemble'}
    robustness = pd.read_csv(STUDY / 'robustness.csv')
    assert set(robustness.condition) == {'clean_0'} | {f'{k}_{v}' for k, vs in STRESS.items() for v in vs}
    assert len(robustness) == 22 * 8
    np.testing.assert_allclose(robustness.drop_pp,
                               100 * (cross.internal.loc[robustness.model].values - robustness.accuracy), atol=1e-8)
    app = pd.read_csv(STUDY / 'app_calibration.csv')
    assert len(app) == 32 and (app.shown + app.withheld == app.passed).all()
    assert (app.right + app.wrong == app.shown).all()
    assert (app.passed == app.split.map({'test': 403, 'external': 192})).all()
    counts = pd.read_csv(STUDY / 'preprocessing/confusion.csv')
    comp = pd.read_csv(STUDY / 'preprocessing/comparison.csv')
    assert len(comp) == 96 and set(comp.method) == set(METHODS)
    for r in comp.itertuples():
        rows = counts[(counts.cohort == r.cohort) & (counts.model == r.model) & (counts.method == r.method)]
        matrix = rows.set_index('truth')[['glioma', 'meningioma', 'notumor', 'pituitary']]
        assert matrix.values.sum() == r.n
        assert sum(matrix.loc[k, k] for k in matrix.columns) == r.correct
        if r.method == 'baseline':
            assert np.isclose(cross.loc[r.model, 'internal' if r.cohort == 'internal' else 'external_b'], r.accuracy)
