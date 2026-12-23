"""Read frozen FD-THERMAL artifacts and write all new data within A6."""
from pathlib import Path
import hashlib
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent
V42, V47, V48, V49, V410, V411, V412 = [next(ROOT.glob(f"V{v}_*")) for v in (42,47,48,49,410,411,412)]
A2 = next(ROOT.glob("A2_PRE*"))
A3 = next(ROOT.glob("A3_MIN3*"))
A5 = next(ROOT.glob("A5_THREE*"))
SUPP = ROOT / "JAG_SUPPLEMENTARY_FINAL/tables"
ENDPOINTS = ("E1", "E2", "E3")
MODELS = {"A":"A_P1_LGB", "B":"B_P1_LGB"}
SCOPES = ("spatial", "temporal_reused")
BLOCK = "block_200km"
EPS = 1e-10
INPUTS = {}
QC = []


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def register(p):
    if p not in INPUTS:
        INPUTS[p] = dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha(p))
    return p


def read(p, **kw):
    register(p)
    if p.suffix == ".parquet":
        return pd.read_parquet(p, **kw)
    return pd.read_csv(p, low_memory=False, **kw)


def js(p):
    return json.loads(register(p).read_text(encoding="utf-8-sig"))


def csv(name, table):
    pd.DataFrame(table).to_csv(OUT/f"A6_{name}.csv", index=False, encoding="utf-8-sig")


def parquet(name, data):
    data.to_parquet(OUT/f"A6_{name}.parquet", index=False, compression="zstd")


def check(name, ok, actual="", expected=""):
    QC.append(dict(check=name, status="PASS" if ok else "FAIL", actual=actual, expected=expected))
    if not ok:
        csv("ACCEPTANCE_QC", QC)
        raise AssertionError(f"{name}: {actual}, expected {expected}")


def compare(name, a, b, tol=EPS):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    finite = np.isfinite(a)
    same = a.shape == b.shape and np.array_equal(finite, np.isfinite(b))
    error = float(np.max(np.abs(a[finite]-b[finite]), initial=0)) if same else np.inf
    check(name, same and error <= tol, error, f"<= {tol:g}")


def metrics(y, p):
    y, p = np.asarray(y,dtype=float), np.asarray(p,dtype=float)
    assert len(y) == len(p) and np.isfinite(y).all() and np.isfinite(p).all()
    r = y - p
    if len(y)==0:
        return {}
    y_constant, p_constant = np.ptp(y)==0, np.ptp(p)==0
    vy = 0. if y_constant else y.var()
    vp = 0. if p_constant else p.var()
    vr = r.var()
    sd_y, sd_p = np.sqrt(vy), np.sqrt(vp)
    bias = (p-y).mean()
    cov = 0. if y_constant or p_constant else np.mean((y-y.mean())*(p-p.mean()))
    mse = np.mean(r**2)
    assert abs(mse - vr - bias**2) <= EPS
    assert abs(mse - (vy + vp - 2*cov + bias**2)) <= EPS
    rho = cov/(sd_y*sd_p) if vy>0 and vp>0 else np.nan
    slope = cov/vp if vp>0 else np.nan
    return dict(n_events=len(y), R2=1-mse/vy if vy>0 else np.nan, RMSE=np.sqrt(mse), MAE=np.abs(r).mean(),
                prediction_bias=bias, mean_residual=-bias, bias_squared=bias**2, MSE=mse,
                target_mean=y.mean(), predicted_mean=p.mean(), target_variance=vy, predicted_variance=vp,
                residual_variance=vr, target_sd=sd_y, predicted_sd=sd_p, Pearson_r=rho,
                variance_ratio=vp/vy if vy>0 else np.nan,
                sd_ratio=sd_p/sd_y if vy>0 else np.nan, calibration_intercept=y.mean()-slope*p.mean(),
                calibration_slope=slope, scale_error_squared=(sd_p-sd_y)**2,
                correlation_error=2*(sd_p*sd_y-cov), covariance=cov)


def gather_sets():
    p = js(V411/"V411_FEATURE_SETS.json")
    g = js(V412/"V412_GROUP_COLUMNS.json")
    p1 = p["P1"]
    groups = {"P1":p1, "T":g["A1_TEMPERATURE"], "R":g["A2_RADIATION"], "Q":g["A3_OTHER"]}
    flat = [f for cols in groups.values() for f in cols]
    sizes = [len(c) for c in groups.values()]
    check("P1/T/R/Q frozen sizes and union", p1 == g["A0"] and sizes == [141,3,4,9] and len(set(flat))==157,
          f"{sizes}; union={len(set(flat))}", "[141,3,4,9]; union=157")
    return p, groups
