"""The committed model bundles must reproduce the committed projections (needs the real cached panel)."""
from __future__ import annotations
import joblib
import numpy as np
import pandas as pd
import pytest

from conftest import requires_real_data, REPO
from test_real_data_frozen import OUT, V85_FEATS, _load
import v11_spotcheck

pytestmark = pytest.mark.slow


@pytest.fixture(scope='module')
def saved():
    """The committed bundles, projections and the inputs they were made from (legacy loo ip_resid)."""
    d = _load('loo')
    fg = pd.concat([pd.read_csv(OUT / f'fangraphs_pitchers_{y}.csv').rename(columns={'mlb_id': 'pitcher'})
                    .assign(year=y)[['pitcher', 'year', 'pitching_plus']] for y in range(2020, 2027)])
    d = d.merge(fg, on=['pitcher', 'year'], how='left')
    return {'bundles': {k: joblib.load(REPO / f'data/models/xfp_{k}_pipeline.pkl') for k in ('v8', 'v8_5', 'v11')},
            'v85_csv': pd.read_csv(OUT / 'xfp_v8_5_projections.csv'), 'v11_csv': pd.read_csv(OUT / 'xfp_v11_projections.csv'),
            'season_2025': d[d['year'] == 2025],
            'blended': v11_spotcheck.build_blended_inputs(d, V85_FEATS + ['pitching_plus'])}


@requires_real_data
@pytest.mark.parametrize('bundle, inputs, column, n', [
    ('v8', 'season_2025', 'xfp_v8', 168),
    ('v8', 'blended', 'xfp_v8_1', 182),
    ('v8_5', 'blended', 'xfp_v8_5', 182),
])
def test_saved_bundle_reproduces_its_committed_projections(saved, bundle, inputs, column, n):
    b = saved['bundles'][bundle]
    x = saved[inputs].dropna(subset=b['features'])
    x = x[['pitcher']].assign(pred=b['pipeline'].predict(x[b['features']]))
    m = x.merge(saved['v85_csv'][['pitcher', column]].dropna(), on='pitcher')
    assert len(m) == saved['v85_csv'][column].notna().sum() == n
    np.testing.assert_allclose(m['pred'], m[column], rtol=0, atol=1e-9)


@requires_real_data
def test_saved_v11_bundle_matches_projections_up_to_the_missing_feature(saved):
    """fp_strike_pct is not in the repo, so V11 cannot be reproduced exactly. The model is linear, so
    the other 13 features fix the first-pitch strike rate each committed projection implies. A wrong
    bundle, input or join would imply rates no starter has."""
    b, csv = saved['bundles']['v11'], saved['v11_csv']
    assert b['features'][-1] == 'fp_strike_pct'
    known, sc, ridge = b['features'][:-1], b['pipeline'].named_steps['sc'], b['pipeline'].named_steps['r']
    x = saved['blended'].dropna(subset=known).merge(
        csv.loc[csv['v11_has_pitching_plus'], ['pitcher', 'xfp_v11']], on='pitcher')
    assert len(x) == csv['v11_has_pitching_plus'].sum() == 177
    partial = ridge.intercept_ + ((x[known].to_numpy() - sc.mean_[:-1]) / sc.scale_[:-1]) @ ridge.coef_[:-1]
    fp_strike = (x['xfp_v11'] - partial) / ridge.coef_[-1] * sc.scale_[-1] + sc.mean_[-1]
    assert (x['xfp_v11'] - partial).abs().max() < 0.4
    assert fp_strike.between(0.45, 0.80).all()
    assert abs(fp_strike.mean() - sc.mean_[-1]) < 0.02
