from pathlib import Path
import json
import numpy as np
import pytest
from utils.time_series_generators import gen_series_anomaly, gen_ts_dataframe
ROOT = Path(__file__).resolve().parents[1]

def test_anomaly_shape():
    np.random.seed(42)
    x=gen_series_anomaly(size=100, anomaly_frac=0.2, anomaly_scale=0.3, loc=4,scale=2)
    assert len(x)==100
    assert np.isfinite(x).all()

def test_dataframe():
    d=gen_ts_dataframe(20,prob_anomolous=0.5,size=10)
    assert len(d)==20
    assert all(len(x)==10 for x in d['ts'])
    assert set(d['anomolous']).issubset({0,1})

def test_gmm():
    n={}
    nb=json.loads((ROOT/'Notebooks/GMM_generator.ipynb').read_text())
    for i in [2,4]:
        exec(''.join(nb['cells'][i]['source']), n)
    y=n['gen_GMM'](1000)
    assert len(y)==1000 and np.isfinite(y).all()
    with pytest.raises(AssertionError):
        n['gen_GMM'](10,n_comp=5)

def test_inventory():
    assert len(list((ROOT/'Notebooks').glob('*.ipynb'))) >= 8
