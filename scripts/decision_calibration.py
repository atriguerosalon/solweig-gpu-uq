"""Calibrate the inputs or the decision? Hourly air temperature at held-out stations, summer 2022, Los Angeles.

A model gives hourly air temperature where there is no sensor; people act on numbers derived from a whole day of it
(the day's maximum, hours above 32 C, an event of 4 or more consecutive hours above 32 C). Three ways to get
calibrated uncertainty for those numbers are compared on stations held out by 5 km blocks:

    A  input level, hours independent: each hour's error drawn from that hour's calibration errors
    B  input level, joint: whole-day error trajectories (24 hours together) drawn from calibration station-days
    C  decision level: split conformal on each decision quantity directly (per network too: C_net), and isotonic
       regression of the event on the predicted daily maximum

Design, hypotheses and limits, written before running: docs/internal/decision_calibration_design_2026-11-12.md.
Same stations, quality control and predictor as street_ta_structure.py (HRRR 1 h forecast + mean bias + each
station's offset predicted from its surroundings, per local hour, no live reports).

Protocols: P1 space only (June-September everywhere); P2 space and time (fit and calibrate on June-August, test on
September, which holds the 31 Aug-9 Sep 2022 heatwave).

Across years (--years 2021 2022 2023; needs street_ta_structure.py madis/hrrr --hours all for those years): P1_Y and
P2_Y within each summer Y; P4_Y leave one year out (fit and calibrate on the other summers, test on summer Y); P5_Y
operational (fit and calibrate on the summers before Y, test on Y); P4_pooled = the three P4 test sets together.
The hottest tenth is then taken per summer, quality control runs per summer, and each protocol also gets 95%
intervals from a two-way bootstrap (5 km station blocks x 7-day blocks; "ci" in the JSON), since days within a
summer are not independent. --protocols P4 P5 runs a subset (prefix match).

Outputs: figures/street_ta/decision_calibration.json and decision_calibration.png.

Usage (env with scikit-learn, pyproj, matplotlib; needs street_ta_structure.py's hourly 2022 download):
    python scripts/decision_calibration.py [--draws 400] [--boot 500]
    python scripts/decision_calibration.py --years 2021 2022 2023 --online --aci --aci-widen --tag _3y
"""

from __future__ import annotations

import sys as _sys

if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys_path = Path(__file__).resolve().parent
_sys.path.insert(0, str(sys_path))
import street_ta_structure as sta  # noqa: E402

THRESH = (32.0, 35.0)
RUN_H = 4
METHODS = ("A", "B", "C", "C_net")
ACI_GAMMA = 0.05  # --aci: step of the daily level update
ACI_SOURCE = "cal"  # --aci-source: stations whose misses update the level: calibration stations, or all training ones
ACI_MAX = 0.5  # largest miss level allowed; --aci-widen sets 0.1 (never narrower than the nominal 90% interval)
COND_K, COND_BIN = 400, 0.5  # --cond: nearest 400 calibration station-days by forecast daily max, 0.5 K bins
ONLINE_DAYS, ONLINE_MIN = 14, 50  # --online: rolling pool of the last 14 test-period days, at least 50 trajectories


def event(T, thr):
    """True where a day (last axis = 24 hours) has RUN_H or more consecutive hours above thr."""
    above = T > thr
    run = np.zeros(above.shape[:-1], int)
    best = np.zeros(above.shape[:-1], int)
    for h in range(above.shape[-1]):
        run = np.where(above[..., h], run + 1, 0)
        best = np.maximum(best, run)
    return best >= RUN_H


def conf_q(scores, alpha=0.1):
    s = np.sort(np.asarray(scores))
    n = len(s)
    if n == 0:
        return np.nan
    return float(s[min(n - 1, int(np.ceil((1 - alpha) * (n + 1))) - 1)])


LEAD = 1  # --lead: HRRR forecast lead (h); 1 = the 1 h forecasts of street_ta_structure.py
YEARS = (2022,)  # --years: summers in build()
FOLD_SEED = None  # --fold-seed: shuffle the 5 km blocks into folds and the fit/calibration split (None = original)
SEED = 0  # --seed: base seed of every random stream (Monte Carlo draws and bootstraps)
METHOD_ID = {"A": 1, "B": 2, "B_online": 3, "B_cond": 4, "B_aci": 5}


def mrng(meth, fold, test_days):
    """Own random stream per method, fold and test period: adding a method or changing the method set no longer
    changes another method's draws (until 7 Dec one stream was shared, which moved results by ~0.01 between runs)."""
    t = np.flatnonzero(test_days)
    return np.random.default_rng([SEED, METHOD_ID[meth], fold, int(t[0]) if len(t) else 0, len(t)])


def swap_lead(D, lead):
    """Replace HRRR's 1 h forecast by its lead-h forecast (la_met_obs.py --fxx, folder hrrr_met_fNN, field t2m), same
    bilinear interpolation and height correction; observations unchanged. Hours without the file become missing."""
    from scipy.interpolate import RegularGridInterpolator

    _, (gy, gx), pts, z_h = sta.hrrr_at(D["st"])
    OBS = D["R"] + D["TH"]
    for k, t in enumerate(D["times"]):
        f = sta.RAW / f"hrrr_met_f{lead:02d}" / f"{t.replace('-', '').replace('T', '')}.npz"
        if not f.exists():
            D["TH"][k] = np.nan
            continue
        fld = np.load(f)["t2m"] - 273.15
        D["TH"][k] = RegularGridInterpolator((gy, gx), fld)(pts) + sta.LAPSE[int(t[-2:])] * (D["z_s"] - z_h)
    D["R"] = OBS - D["TH"]
    print(f"[dc] HRRR lead {lead} h swapped in", flush=True)


def build():
    """Station-day cubes of observed and HRRR temperature, summers YEARS (default 2022), local (PDT) days."""
    D = sta.load()
    if LEAD != 1:
        swap_lead(D, LEAD)
    names, st = D["names"], D["st"]
    sel = np.array([int(t[:4]) in YEARS for t in D["times"]])
    times = [t for t, s in zip(D["times"], sel) if s]
    R, TH = D["R"][sel], D["TH"][sel]
    utc_h = np.array([int(t[-2:]) for t in times])
    yr = np.array([int(t[:4]) for t in times])
    Rc = np.full_like(R, np.nan)
    qc = {}
    for y in YEARS:  # quality control per summer and UTC hour (offsets differ by hour)
        for h in range(24):
            m = (utc_h == h) & (yr == y)
            if m.sum() == 0:
                continue
            Rc[m], q = sta.clean(R[m], D["keep"])
            qc[(y, h)] = q
    OBS = TH + Rc
    loc = [datetime.strptime(t, "%Y-%m-%dT%H") - timedelta(hours=7) for t in times]
    days = sorted({x.date() for x in loc})
    di = {d: k for k, d in enumerate(days)}
    S, ND = len(names), len(days)
    obs = np.full((S, ND, 24), np.nan, np.float32)
    hr = np.full((S, ND, 24), np.nan, np.float32)
    for k, x in enumerate(loc):
        obs[:, di[x.date()], x.hour] = OBS[k]
        hr[:, di[x.date()], x.hour] = TH[k]
    keep_day = np.array([any(datetime(y, 6, 1).date() <= d <= datetime(y, 9, 30).date() for y in YEARS) for d in days])
    obs, hr, days = obs[:, keep_day], hr[:, keep_day], [d for d, k in zip(days, keep_day) if k]
    return {"names": names, "st": st, "obs": obs, "hr": hr, "days": days, "z_s": D["z_s"], "z_h": D["z_h"],
            "qc_reports_used": int(np.isfinite(Rc).sum()), "hours_with_data": int(len(set(times)))}


def add_2020(C):
    """Append August-September 2020 (the record 6 Sep 2020 heatwave) as extra days, from la_met_obs.py's download
    (station air temperature, HRRR 1 h forecast t2m), with the same height correction and quality control."""
    import csv
    from scipy.interpolate import RegularGridInterpolator

    names, st = C["names"], C["st"]
    idx = {s: k for k, s in enumerate(names)}
    _, (gy, gx), pts, z_h = sta.hrrr_at(st)
    z_s = C["z_s"]
    obs_t = {}
    with open(sta.RAW / "met_obs.csv") as f:
        for r in csv.DictReader(f):
            if r["valid"].startswith("2020-") and r["valid"][5:7] in ("08", "09") and r["station"] in idx and r["t_c"]:
                if r["t_dd"] in ("X", "B", "Q"):
                    continue
                obs_t.setdefault(r["valid"], []).append((idx[r["station"]], float(r["t_c"])))
    times = sorted(t for t in obs_t if (sta.RAW / "hrrr_met" / f"{t.replace('-', '').replace('T', '')}.npz").exists())
    R = np.full((len(times), len(names)), np.nan)
    TH = np.full_like(R, np.nan)
    for k, t in enumerate(times):
        fld = np.load(sta.RAW / "hrrr_met" / f"{t.replace('-', '').replace('T', '')}.npz")["t2m"] - 273.15
        TH[k] = RegularGridInterpolator((gy, gx), fld)(pts) + sta.LAPSE[int(t[-2:])] * (z_s - z_h)
        for i, tc in obs_t[t]:
            R[k, i] = tc - TH[k, i]
    keep = (np.abs(z_s - z_h) < 400) & np.array([st[s]["moved_m"] < 200 for s in names])
    utc_h = np.array([int(t[-2:]) for t in times])
    Rc = np.full_like(R, np.nan)
    for h in range(24):
        m = utc_h == h
        if m.sum():
            Rc[m], _ = sta.clean(R[m], keep)
    OBS = TH + Rc
    loc = [datetime.strptime(t, "%Y-%m-%dT%H") - timedelta(hours=7) for t in times]
    days = sorted({x.date() for x in loc if x.month in (8, 9)})
    di = {d: k for k, d in enumerate(days)}
    obs = np.full((len(names), len(days), 24), np.nan, np.float32)
    hr = np.full_like(obs, np.nan)
    for k, x in enumerate(loc):
        if x.date() in di:
            obs[:, di[x.date()], x.hour] = OBS[k]
            hr[:, di[x.date()], x.hour] = TH[k]
    C["obs"] = np.concatenate([C["obs"], obs], axis=1)
    C["hr"] = np.concatenate([C["hr"], hr], axis=1)
    C["days"] = list(C["days"]) + days
    print(f"[dc] added {len(days)} days of 2020 ({len(times)} hours, {int(np.isfinite(Rc).sum())} reports after QC)", flush=True)


def offsets_model(F_fit, M_fit):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ok = np.isfinite(M_fit)
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))).fit(F_fit[ok], M_fit[ok])


def predict(C, fit, others, fit_days):
    """Predicted hourly temperature for stations `others`: HRRR + mean bias + offset model, per local hour,
    fitted on stations `fit` and days `fit_days` only."""
    obs, hr, F = C["obs"], C["hr"], C["F"]
    out = np.full((len(others),) + obs.shape[1:], np.nan, np.float32)
    for h in range(24):
        r = (obs[fit][:, fit_days, h] - hr[fit][:, fit_days, h]).T  # days x stations
        c, m, _ = sta.decompose(r)
        mdl = offsets_model(F[fit], m)
        out[:, :, h] = hr[others][:, :, h] + float(np.nanmean(c)) + mdl.predict(F[others])[:, None]
    return out


def decisions(T):
    return {"D1": np.max(T, axis=-1), "D2": np.sum(T > THRESH[0], axis=-1).astype(float),
            "D2_35": np.sum(T > THRESH[1], axis=-1).astype(float), "E32": event(T, THRESH[0]), "E35": event(T, THRESH[1])}


def run_protocol(C, fit_days, test_days, args, rng):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit

    obs, prov, blocks = C["obs"], C["prov"], C["blocks"]
    usable = C["usable"]
    rows = []  # one dict of arrays per fold, concatenated after
    hourly = {"covered": 0, "n": 0, "covered_hot": 0, "n_hot": 0}
    gkf = (GroupKFold(n_splits=5) if FOLD_SEED is None else
           GroupKFold(n_splits=5, shuffle=True, random_state=FOLD_SEED))  # shuffle needs scikit-learn >= 1.6
    for fold, (tr_i, te_i) in enumerate(gkf.split(usable, groups=blocks[usable])):
        tr, te = usable[tr_i], usable[te_i]
        fi, ci = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0 if FOLD_SEED is None else FOLD_SEED)
                      .split(tr, groups=blocks[tr]))
        fit, cal = tr[fi], tr[ci]
        P_cal = predict(C, fit, cal, fit_days)
        P_te = predict(C, fit, te, fit_days)
        # calibration material, from calibration stations on the fit days
        E_cal = obs[cal][:, fit_days] - P_cal[:, fit_days]                     # stations x days x 24
        pools = [E_cal[:, :, h][np.isfinite(E_cal[:, :, h])] for h in range(24)]
        q_hour = np.array([conf_q(np.abs(p)) for p in pools])
        full_cal = np.all(np.isfinite(E_cal), axis=-1)
        traj = E_cal[full_cal]                                                  # n_traj x 24
        O_cal, Ph_cal = obs[cal][:, fit_days][full_cal], P_cal[:, fit_days][full_cal]
        d_obs_cal, d_hat_cal = decisions(O_cal), decisions(Ph_cal)
        prov_cal = np.broadcast_to(prov[cal][:, None], full_cal.shape)[full_cal]
        qC = {k: conf_q(np.abs(d_obs_cal[k] - d_hat_cal[k])) for k in ("D1", "D2", "D2_35")}
        qN = {p: {k: conf_q(np.abs(d_obs_cal[k] - d_hat_cal[k])[prov_cal == p]) for k in ("D1", "D2", "D2_35")}
              for p in set(prov_cal)}
        iso = {e: IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(d_hat_cal["D1"], d_obs_cal[e].astype(float))
               for e in ("E32", "E35")}
        # test station-days
        O_te, P_te_d = obs[te][:, test_days], P_te[:, test_days]
        full_te = np.all(np.isfinite(O_te), axis=-1)
        # hourly coverage (H1) on all valid test hours
        Eh = O_te - P_te_d
        fin = np.isfinite(Eh)
        cov_h = np.abs(Eh) <= q_hour[None, None, :]
        hourly["covered"] += int(cov_h[fin].sum())
        hourly["n"] += int(fin.sum())
        hot_te = C["hot"][test_days]
        hourly["covered_hot"] += int(cov_h[:, hot_te][fin[:, hot_te]].sum())
        hourly["n_hot"] += int(fin[:, hot_te].sum())
        O, Ph = O_te[full_te], P_te_d[full_te]
        if len(O) == 0 or len(traj) == 0:
            print("[dc] fold skipped: no complete test or calibration station-days", flush=True)
            continue
        st_idx = np.broadcast_to(te[:, None], full_te.shape)[full_te]
        day_idx = np.broadcast_to(np.where(test_days)[0][None, :], full_te.shape)[full_te]
        d_obs, d_hat = decisions(O), decisions(Ph)
        res = {"station": st_idx, "day": day_idx, "obs": d_obs, "hat": d_hat}
        # A and B by Monte Carlo, in chunks
        K = args.draws
        for meth in ("A", "B"):
            r_ = mrng(meth, fold, test_days)
            lo = {k: np.empty(len(O)) for k in ("D1", "D2", "D2_35")}
            hi = {k: np.empty(len(O)) for k in ("D1", "D2", "D2_35")}
            pr = {e: np.empty(len(O)) for e in ("E32", "E35")}
            for a in range(0, len(O), 1000):
                b = min(len(O), a + 1000)
                if meth == "A":
                    err = np.stack([r_.choice(pools[h], size=(b - a, K)) for h in range(24)], axis=-1)
                else:
                    err = traj[r_.integers(0, len(traj), size=(b - a, K))]
                dd = decisions(Ph[a:b, None, :] + err.astype(np.float32))
                for k in lo:
                    lo[k][a:b], hi[k][a:b] = np.percentile(dd[k], 5, axis=1), np.percentile(dd[k], 95, axis=1)
                for e in pr:
                    pr[e][a:b] = dd[e].mean(axis=1)
            res[meth] = {"lo": lo, "hi": hi, "p": pr}
        res["C"] = {"lo": {k: d_hat[k] - qC[k] for k in qC}, "hi": {k: d_hat[k] + qC[k] for k in qC},
                    "p": {e: iso[e].predict(d_hat["D1"]) for e in iso}}
        pn = prov[st_idx]
        qn = {k: np.array([qN.get(p, qC)[k] if np.isfinite(qN.get(p, qC)[k]) else qC[k] for p in pn]) for k in qC}
        res["C_net"] = {"lo": {k: d_hat[k] - qn[k] for k in qC}, "hi": {k: d_hat[k] + qn[k] for k in qC},
                        "p": res["C"]["p"]}
        if "B_online" in METHODS:
            r_ = mrng("B_online", fold, test_days)
            # B with a rolling pool: whole-day error trajectories of the calibration stations on the previous
            # ONLINE_DAYS days of the TEST period (live stations, available in operation); the fit-period pool if
            # fewer than ONLINE_MIN trajectories
            E_on = obs[cal][:, test_days] - P_cal[:, test_days]
            full_on = np.all(np.isfinite(E_on), axis=-1)
            lo = {k: np.empty(len(O)) for k in ("D1", "D2", "D2_35")}
            hi = {k: np.empty(len(O)) for k in ("D1", "D2", "D2_35")}
            pr = {e: np.empty(len(O)) for e in ("E32", "E35")}
            tpos = {d: j for j, d in enumerate(np.where(test_days)[0])}
            n_fallback = 0
            for d in np.unique(day_idx):
                j = tpos[d]
                win = slice(max(0, j - ONLINE_DAYS), j)
                pool = E_on[:, win][full_on[:, win]]
                if len(pool) < ONLINE_MIN:
                    pool = traj
                    n_fallback += 1
                rows_d = np.where(day_idx == d)[0]
                err = pool[r_.integers(0, len(pool), size=(len(rows_d), args.draws))]
                dd = decisions(Ph[rows_d][:, None, :] + err.astype(np.float32))
                for k in lo:
                    lo[k][rows_d], hi[k][rows_d] = np.percentile(dd[k], 5, axis=1), np.percentile(dd[k], 95, axis=1)
                for e in pr:
                    pr[e][rows_d] = dd[e].mean(axis=1)
            res["B_online"] = {"lo": lo, "hi": hi, "p": pr}
            print(f"[dc] online: {n_fallback} of {len(np.unique(day_idx))} test days used the fit-period pool", flush=True)
        if "B_cond" in METHODS:
            r_ = mrng("B_cond", fold, test_days)
            # B conditioned on the forecast: each test station-day draws whole-day error trajectories only from the
            # COND_K calibration station-days whose FORECAST daily maximum is closest to its own (Mondrian-like
            # conditioning on the forecast regime; no future information is used)
            fmax_cal = np.max(Ph_cal, axis=-1)
            order = np.argsort(fmax_cal)
            fs, ts = fmax_cal[order], traj[order]
            fmax_te = np.max(Ph, axis=-1)
            lo = {k: np.empty(len(O)) for k in ("D1", "D2", "D2_35")}
            hi = {k: np.empty(len(O)) for k in ("D1", "D2", "D2_35")}
            pr = {e: np.empty(len(O)) for e in ("E32", "E35")}
            kk = min(COND_K, len(ts))
            bins = np.round(fmax_te / COND_BIN) * COND_BIN
            for bval in np.unique(bins):
                rows_b = np.where(bins == bval)[0]
                c = int(np.clip(np.searchsorted(fs, bval) - kk // 2, 0, len(fs) - kk))
                pool = ts[c:c + kk]
                err = pool[r_.integers(0, len(pool), size=(len(rows_b), args.draws))]
                dd = decisions(Ph[rows_b][:, None, :] + err.astype(np.float32))
                for k in lo:
                    lo[k][rows_b], hi[k][rows_b] = np.percentile(dd[k], 5, axis=1), np.percentile(dd[k], 95, axis=1)
                for e in pr:
                    pr[e][rows_b] = dd[e].mean(axis=1)
            res["B_cond"] = {"lo": lo, "hi": hi, "p": pr}
        if "B_aci" in METHODS:
            r_ = mrng("B_aci", fold, test_days)
            # B with adaptive conformal inference (Gibbs & Candes 2021): the interval level of each decision quantity
            # is updated once per day from the previous day's misses at the CALIBRATION stations (live in operation,
            # disjoint from the test stations): alpha <- alpha + ACI_GAMMA * (0.1 - miss rate). Trajectory pool = B's.
            levels = np.linspace(0, 100, 101)

            def qgrid(P_rows):
                out = {k: np.empty((len(P_rows), 101), np.float32) for k in ("D1", "D2", "D2_35")}
                for a in range(0, len(P_rows), 1000):
                    b = min(len(P_rows), a + 1000)
                    err = traj[r_.integers(0, len(traj), size=(b - a, args.draws))]
                    dd = decisions(P_rows[a:b, None, :] + err.astype(np.float32))
                    for k in out:
                        out[k][a:b] = np.percentile(dd[k], levels, axis=1).T
                return out

            def at(G, q):  # value of each row's quantile grid at level q (0-1)
                x = q * 100
                f = int(np.clip(np.floor(x), 0, 99))
                w = x - f
                return G[:, f] * (1 - w) + G[:, f + 1] * w

            G_te = qgrid(Ph)
            # --aci-source all: every live training station (fit + calibration), as in operation; the fit stations'
            # predictions are then in-sample for their offsets
            src = cal if ACI_SOURCE == "cal" else tr
            P_src = P_cal if ACI_SOURCE == "cal" else predict(C, fit, tr, fit_days)
            O_on = obs[src][:, test_days]
            P_on = P_src[:, test_days]
            full_c = np.all(np.isfinite(O_on), axis=-1)
            G_cal = qgrid(P_on[full_c])
            d_cal = decisions(O_on[full_c])
            cal_day = np.broadcast_to(np.where(test_days)[0][None, :], full_c.shape)[full_c]
            alpha = {k: 0.1 for k in ("D1", "D2", "D2_35")}
            lo = {k: np.empty(len(O)) for k in alpha}
            hi = {k: np.empty(len(O)) for k in alpha}
            trace = []
            for d in np.where(test_days)[0]:
                rows_d = np.where(day_idx == d)[0]
                rc = np.where(cal_day == d)[0]
                for k in alpha:
                    if len(rows_d):
                        lo[k][rows_d], hi[k][rows_d] = at(G_te[k][rows_d], alpha[k] / 2), at(G_te[k][rows_d], 1 - alpha[k] / 2)
                    if len(rc):  # after the day: observed decisions at calibration stations update the level
                        l_c, h_c = at(G_cal[k][rc], alpha[k] / 2), at(G_cal[k][rc], 1 - alpha[k] / 2)
                        miss = float(np.mean((d_cal[k][rc] < l_c - 1e-9) | (d_cal[k][rc] > h_c + 1e-9)))
                        alpha[k] = float(np.clip(alpha[k] + ACI_GAMMA * (0.1 - miss), 0.005, ACI_MAX))
                trace.append([round(alpha[k], 4) for k in ("D1", "D2", "D2_35")])
            res["B_aci"] = {"lo": lo, "hi": hi, "p": res["B"]["p"]}
            print(f"[dc] aci alpha (D1, D2, D2_35) start {trace[0]} min {np.min(trace, axis=0).round(3).tolist()} "
                  f"max {np.max(trace, axis=0).round(3).tolist()} end {trace[-1]}", flush=True)
        for meth in ("C", "C_net"):
            for k in ("D2", "D2_35"):
                res[meth]["lo"][k] = np.clip(res[meth]["lo"][k], 0, 24)
                res[meth]["hi"][k] = np.clip(res[meth]["hi"][k], 0, 24)
        rows.append(res)
        print(f"[dc] fold done: {len(te)} test stations, {len(O)} test station-days, {len(traj)} calibration days", flush=True)
    if not rows:
        return None
    # concatenate folds
    cat = lambda f: np.concatenate([f(r) for r in rows])
    out = {"station": cat(lambda r: r["station"]), "day": cat(lambda r: r["day"]),
           "obs": {k: cat(lambda r, k=k: r["obs"][k]) for k in rows[0]["obs"]},
           "hat": {k: cat(lambda r, k=k: r["hat"][k]) for k in rows[0]["hat"]}}
    for m in METHODS:
        out[m] = {"lo": {k: cat(lambda r, m=m, k=k: r[m]["lo"][k]) for k in rows[0][m]["lo"]},
                  "hi": {k: cat(lambda r, m=m, k=k: r[m]["hi"][k]) for k in rows[0][m]["hi"]},
                  "p": {e: cat(lambda r, m=m, e=e: r[m]["p"][e]) for e in rows[0][m]["p"]}}
    out["hourly"] = hourly
    return out


def score(C, out, args, rng):
    """Coverage, width, Brier and its reliability part, overall / hottest tenth / per network, with a station-block
    bootstrap (95% intervals) on the differences that the hypotheses are about."""
    blocks = C["blocks"][out["station"]]
    prov = C["prov"][out["station"]]
    hot = C["hot"][out["day"]]
    groups = {"all": np.ones(len(blocks), bool), "hottest_tenth": hot,
              "MesoWest": prov == "MesoWest", "CWOP": prov == "APRSWXNET"}
    rep = {"station_days": int(len(blocks)), "test_stations": int(len(set(out["station"]))),
           "hourly_coverage_90": round(out["hourly"]["covered"] / max(1, out["hourly"]["n"]), 3),
           "hourly_coverage_90_hottest_tenth": round(out["hourly"]["covered_hot"] / max(1, out["hourly"]["n_hot"]), 3),
           "base_rate": {e: round(float(out["obs"][e].mean()), 3) for e in ("E32", "E35")}, "methods": {}}
    ind = {}  # per-station-day indicators for the bootstrap
    for m in METHODS:
        r = {}
        for k in ("D1", "D2", "D2_35"):
            cov = (out["obs"][k] >= out[m]["lo"][k] - 1e-9) & (out["obs"][k] <= out[m]["hi"][k] + 1e-9)
            wid = out[m]["hi"][k] - out[m]["lo"][k]
            ind[(m, k)] = cov.astype(float)
            r[k] = {g: {"coverage_90": round(float(cov[s].mean()), 3), "width": round(float(wid[s].mean()), 2)}
                    for g, s in groups.items() if s.sum()}
        for e in ("E32", "E35"):
            p, y = out[m]["p"][e], out["obs"][e].astype(float)
            bs = (p - y) ** 2
            ind[(m, e)] = bs
            rr = {}
            for g, s in groups.items():
                if not s.sum():
                    continue
                bins = np.clip((p[s] * 10).astype(int), 0, 9)
                rel = sum((np.sum(bins == b) / s.sum()) * (p[s][bins == b].mean() - y[s][bins == b].mean()) ** 2
                          for b in range(10) if np.sum(bins == b))
                rr[g] = {"brier": round(float(bs[s].mean()), 4), "reliability": round(float(rel), 4),
                         "mean_p": round(float(p[s].mean()), 3), "rate": round(float(y[s].mean()), 3)}
            r[e] = rr
        rep["methods"][m] = r
    # bootstrap over 5 km blocks of test stations
    ub = np.unique(blocks)
    bidx = {b: np.where(blocks == b)[0] for b in ub}
    comps = [("B", "A", "D2"), ("B", "A", "E32"), ("C", "B", "D2"), ("C", "B", "D1"), ("C", "B", "E32"),
             ("B", "A", "D1"), ("C_net", "C", "D1")]
    if "B_aci" in METHODS:
        comps += [("B_aci", "B", "D1"), ("B_aci", "B", "D2"), ("B_aci", "B", "D2_35")]
    if "B_cond" in METHODS:
        comps += [("B_cond", "B", "D1"), ("B_cond", "B", "D2"), ("B_cond", "B", "D2_35"), ("B_cond", "B", "E32")]
    if "B_online" in METHODS:
        comps += [("B_online", "B", "D1"), ("B_online", "B", "D2"), ("B_online", "B", "D2_35"), ("B_online", "B", "E32")]
    boots = {c: [] for c in comps}
    brng = np.random.default_rng([SEED, 99])  # fixed: same resamples whatever the method set
    for _ in range(args.boot):
        take = np.concatenate([bidx[b] for b in brng.choice(ub, size=len(ub), replace=True)])
        for c in comps:
            boots[c].append(ind[(c[0], c[2])][take].mean() - ind[(c[1], c[2])][take].mean())
    rep["differences"] = {f"{a}-{b} {k} ({'Brier' if k.startswith('E') else 'coverage'})":
                          {"diff": round(float(ind[(a, k)].mean() - ind[(b, k)].mean()), 4),
                           "ci95": [round(float(np.percentile(boots[(a, b, k)], q)), 4) for q in (2.5, 97.5)]}
                          for (a, b, k) in comps}
    return rep


def cat_outs(outs):
    """The test station-days of several protocols together (e.g. the three leave-one-year-out rotations)."""
    c = lambda f: np.concatenate([f(o) for o in outs])
    res = {"station": c(lambda o: o["station"]), "day": c(lambda o: o["day"]),
           "obs": {k: c(lambda o, k=k: o["obs"][k]) for k in outs[0]["obs"]},
           "hat": {k: c(lambda o, k=k: o["hat"][k]) for k in outs[0]["hat"]},
           "hourly": {k: sum(o["hourly"][k] for o in outs) for k in outs[0]["hourly"]}}
    for m in METHODS:
        res[m] = {part: {k: c(lambda o, m=m, part=part, k=k: o[m][part][k]) for k in outs[0][m][part]}
                  for part in ("lo", "hi", "p")}
    return res


def ci_two_way(C, out, rng, n_boot):
    """Coverage levels and method differences (all days / hottest tenth) with 95% intervals from two bootstraps:
    5 km station blocks only (as score()), and two-way (station blocks x 7-day blocks, weights = product of the two
    resampling counts), which also allows for heatwaves spanning many days."""
    from datetime import date

    blocks = C["blocks"][out["station"]]
    hot = C["hot"][out["day"]]
    days = C["days"]
    wk = np.array([d.year * 100 + (d - date(d.year, 6, 1)).days // 7 for d in days])[out["day"]]
    ub, bi = np.unique(blocks, return_inverse=True)
    uw, wi = np.unique(wk, return_inverse=True)
    ind = {}
    for m in METHODS:
        for k in ("D1", "D2", "D2_35"):
            ind[(m, k)] = ((out["obs"][k] >= out[m]["lo"][k] - 1e-9) & (out["obs"][k] <= out[m]["hi"][k] + 1e-9)).astype(float)
        for e in ("E32", "E35"):
            ind[(m, e)] = (out[m]["p"][e] - out["obs"][e].astype(float)) ** 2
    items = [(a, None, k) for a, k in (("A", "D1"), ("B", "D1"), ("B_aci", "D1"), ("B_online", "D1"), ("C", "D1"),
                                       ("B", "D2"), ("C", "D2"), ("B_aci", "D2"),
                                       ("B", "D2_35"), ("C", "D2_35"), ("B_aci", "D2_35"))]
    items += [("B", "A", "D1"), ("B", "A", "D2"), ("B", "A", "D2_35"), ("C", "B", "D1"), ("C", "B", "D2"),
              ("C", "B", "D2_35"), ("C", "B", "E32"), ("C", "B", "E35"), ("B", "A", "E32"),
              ("B_aci", "B", "D1"), ("B_aci", "B", "D2"), ("B_aci", "B", "D2_35"),
              ("B_online", "B", "D1"), ("B_online", "B", "D2_35")]
    items = [it for it in items if it[0] in METHODS and (it[1] is None or it[1] in METHODS)]
    groups = {"all": np.ones(len(blocks)), "hottest_tenth": hot.astype(float)}

    def val(w, a, b, k, g):
        ww = w * groups[g]
        v = np.sum(ww * ind[(a, k)]) / np.sum(ww)
        return v if b is None else v - np.sum(ww * ind[(b, k)]) / np.sum(ww)

    reps = {"station": [], "two_way": []}
    brng = np.random.default_rng([SEED, 98])
    for _ in range(n_boot):
        cs = np.bincount(brng.integers(0, len(ub), len(ub)), minlength=len(ub)).astype(float)
        cw = np.bincount(brng.integers(0, len(uw), len(uw)), minlength=len(uw)).astype(float)
        reps["station"].append([[val(cs[bi], *it, g) for it in items] for g in groups])
        reps["two_way"].append([[val(cs[bi] * cw[wi], *it, g) for it in items] for g in groups])
    R = {s: np.array(v) for s, v in reps.items()}  # n_boot x groups x items
    one = np.ones(len(blocks))
    res = {}
    for gi, g in enumerate(groups):
        for ii, (a, b, k) in enumerate(items):
            lab = f"{a} {k}" if b is None else f"{a}-{b} {k}"
            lab += f" ({'Brier' if k.startswith('E') else 'coverage'})"
            res.setdefault(g, {})[lab] = {
                "est": round(float(val(one, a, b, k, g)), 4),
                "ci95_station": [round(float(np.percentile(R["station"][:, gi, ii], q)), 4) for q in (2.5, 97.5)],
                "ci95_two_way": [round(float(np.nanpercentile(R["two_way"][:, gi, ii], q)), 4) for q in (2.5, 97.5)]}
    res["n_station_blocks"], res["n_week_blocks"] = int(len(ub)), int(len(uw))
    return res


def figure(rep_all, path, cases=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 4, figsize=(13.5, 3.2), constrained_layout=True)
    col = {"A": "#b3b3b3", "B": "#2f5d8a", "C": "#c8553d", "C_net": "#e3a08f", "B_online": "#5fa36a", "B_cond": "#7b5ea7", "B_aci": "#d4a017"}
    lab = {"A": "A hours independent", "B": "B whole-day trajectories", "C": "C decision level", "C_net": "C per network",
           "B_online": "B online (last 14 days)", "B_cond": "B conditional (similar forecast)", "B_aci": "B adaptive (ACI)"}
    if cases is None:
        cases = [c for c in [("P1", "all", "all days"), ("P1", "hottest_tenth", "hottest tenth"),
                             ("P2", "all", "September (P2)"), ("P2", "hottest_tenth", "Sept. hottest (P2)"),
                             ("P3", "all", "Aug-Sep 2020 (P3)"), ("P3", "hottest_tenth", "2020 hottest (P3)")]
                 if c[0] in rep_all]
    else:
        fig.set_size_inches(max(13.5, 1.1 * len(cases) * 4 / 2.2), 3.6)
    x = np.arange(len(cases))
    for j, (k, title) in enumerate((("D1", "daily maximum"), ("D2", "hours above 32 °C"), ("D2_35", "hours above 35 °C"))):
        low = 1.0
        for i, m in enumerate([m for m in col if m in rep_all[cases[0][0]]["methods"]]):  # as in the JSON (--replot)
            ys = [rep_all[p]["methods"][m][k].get(g, {}).get("coverage_90", np.nan) for p, g, _ in cases]
            low = min(low, np.nanmin(ys))
            ax[j].plot(x + (i - 1.5) * 0.12, ys, "o", color=col[m], ms=4, label=lab[m])
        ax[j].axhline(0.9, color="0.5", lw=0.7, ls="--")
        ax[j].set_ylim(min(0.55, low - 0.03), 1.005)  # every point visible
        ax[j].set_xticks(x, [c[2] for c in cases], rotation=20)
        ax[j].set_ylabel("coverage of 90% intervals")
        ax[j].set_title(title, fontsize=8)
        ax[j].text(-0.15, 1.02, "abc"[j], transform=ax[j].transAxes, fontweight="bold", fontsize=10)
    ax[0].legend(frameon=False, fontsize=7, loc="lower right")
    for i, m in enumerate(("A", "B", "C")):
        ys = [rep_all[p]["methods"][m]["E32"].get(g, {}).get("brier", np.nan) for p, g, _ in cases]
        ax[3].plot(x + (i - 1) * 0.12, ys, "o", color=col[m], ms=4)
    ax[3].set_xticks(x, [c[2] for c in cases], rotation=20)
    ax[3].set_ylabel("Brier score (lower is better)")
    ax[3].set_title("4 h or more above 32 °C", fontsize=8)
    ax[3].text(-0.15, 1.02, "d", transform=ax[3].transAxes, fontweight="bold", fontsize=10)
    fig.savefig(path, dpi=200)


def multi_cases(reps):
    """Figure cases for the cross-year protocols (None = the original P1/P2/P3 layout)."""
    names = [p for p in reps if p.startswith(("P4", "P5"))] or [p for p in reps if p not in ("P1", "P2", "P3")]
    if not names:
        return None
    return [(p, g, f"{p.replace('_', ' ')}{' hot' if g != 'all' else ''}") for p in names for g in ("all", "hottest_tenth")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--tag", default="")
    ap.add_argument("--replot", action="store_true", help="redraw the figure from the saved JSON only")
    ap.add_argument("--lead", type=int, default=1, help="HRRR lead in hours (1, 24 or 48; 24/48 need la_met_obs.py --fxx)")
    ap.add_argument("--aci-gamma", type=float, default=None, help="with --aci: step of the daily level update (default 0.05)")
    ap.add_argument("--aci-source", choices=("cal", "all"), default="cal", help="with --aci: stations whose misses "
                    "update the level (calibration stations, or all live training stations)")
    ap.add_argument("--aci-widen", action="store_true", help="with --aci: only widen (level never above 0.1)")
    ap.add_argument("--aci", action="store_true", help="add method B_aci (adaptive level from calibration-station misses)")
    ap.add_argument("--cond", action="store_true", help="add method B_cond (trajectories from days with a similar forecast)")
    ap.add_argument("--online", action="store_true", help="add method B_online (rolling 14-day pool from the test period)")
    ap.add_argument("--stress2020", action="store_true", help="protocol P3 only: fit and calibrate on summer 2022, "
                    "test on August-September 2020 (record heatwave); needs la_met_obs.py --years 2020 --months 8 9")
    ap.add_argument("--years", type=int, nargs="+", default=None, help="summers to use (e.g. 2021 2022 2023): "
                    "protocols P1_Y, P2_Y, P4_Y (leave one year out), P5_Y (fit on earlier summers), P4_pooled")
    ap.add_argument("--protocols", nargs="+", default=None, help="with --years: run only protocols starting with these")
    ap.add_argument("--seed", type=int, default=0, help="base seed of the Monte Carlo draws and bootstraps (each "
                    "method, fold and test period has its own stream)")
    ap.add_argument("--fold-seed", type=int, default=None, help="seed for a random assignment of 5 km blocks to the "
                    "5 test folds and of the fit/calibration split (default: the original deterministic partition)")
    args = ap.parse_args()
    if args.replot:
        rep = json.loads((sta.OUT / f"decision_calibration{args.tag}.json").read_text())
        figure(rep["protocols"], sta.OUT / f"decision_calibration{args.tag}.png", multi_cases(rep["protocols"]))
        return
    global METHODS, LEAD, ACI_MAX, ACI_GAMMA, ACI_SOURCE, YEARS, FOLD_SEED, SEED
    ACI_SOURCE = args.aci_source
    LEAD = args.lead
    FOLD_SEED = args.fold_seed
    SEED = args.seed
    if args.years:
        if args.stress2020:
            raise SystemExit("--years and --stress2020 are separate analyses")
        YEARS = tuple(sorted(args.years))
    if args.online:
        METHODS = METHODS + ("B_online",)
    if args.cond:
        METHODS = METHODS + ("B_cond",)
    if args.aci:
        METHODS = METHODS + ("B_aci",)
    if args.aci_widen:
        ACI_MAX = 0.1
    if args.aci_gamma is not None:
        ACI_GAMMA = args.aci_gamma
    rng = np.random.default_rng(0)
    C = build()
    if args.stress2020:
        add_2020(C)
    names, st = C["names"], C["st"]
    pred = {p["station"]: p for p in json.loads((sta.RAW / "predictors.json").read_text())}
    has = np.array([s in pred for s in names])
    F = np.array([[pred[s][f] for f in sta.FEATS] if s in pred else [np.nan] * len(sta.FEATS) for s in names])
    C["F"] = np.hstack([F, (C["z_s"] - C["z_h"])[:, None], C["z_s"][:, None]])
    lat = np.array([st[s]["lat"] for s in names])
    lon = np.array([st[s]["lon"] for s in names])
    C["blocks"] = (np.floor(lat / 0.045) * 1000 + np.floor(lon / 0.054)).astype(int)
    C["prov"] = np.array([st[s]["provider"] for s in names])
    full = np.all(np.isfinite(C["obs"]), axis=-1)
    C["usable"] = np.where(has & (full.sum(axis=1) >= 20))[0]
    daymax = np.where(full, np.nanmax(C["obs"], axis=-1), np.nan)
    basin = np.nanmean(daymax[C["usable"]], axis=0)
    C["hot"] = basin >= np.nanpercentile(basin, 90)
    if args.years:  # hottest tenth of each summer
        yrs = np.array([d.year for d in C["days"]])
        C["hot"] = np.zeros(len(basin), bool)
        for y in set(yrs):
            C["hot"][yrs == y] = basin[yrs == y] >= np.nanpercentile(basin[yrs == y], 90)
    months = np.array([d.month for d in C["days"]])
    print(f"[dc] {len(C['days'])} days, {len(C['usable'])} usable stations, {int(full[C['usable']].sum())} complete "
          f"station-days, hours with data {C['hours_with_data']}", flush=True)
    rep = {"days": len(C["days"]), "usable_stations": int(len(C["usable"])),
           "complete_station_days": int(full[C["usable"]].sum()), "hours_with_data": C["hours_with_data"],
           "hottest_tenth_days": [str(d) for d, h in zip(C["days"], C["hot"]) if h],
           "draws": args.draws, "boot": args.boot, "protocols": {}}
    years = np.array([d.year for d in C["days"]])
    protocols = ((("P3", years == 2022, years == 2020),) if args.stress2020 else
                 (("P1", np.ones(len(months), bool), np.ones(len(months), bool)), ("P2", months <= 8, months == 9)))
    if args.years:
        ys = sorted(set(years.tolist()))
        rep["years"] = ys
        rep["days_per_year"] = {str(y): int((years == y).sum()) for y in ys}
        rep["complete_station_days_per_year"] = {str(y): int(full[C["usable"]][:, years == y].sum()) for y in ys}
        protocols = [p for y in ys for p in ((f"P1_{y}", years == y, years == y),
                                             (f"P2_{y}", (years == y) & (months <= 8), (years == y) & (months == 9)))]
        protocols += [(f"P4_{y}", years != y, years == y) for y in ys if len(ys) > 1]
        protocols += [(f"P5_{y}", years < y, years == y) for y in ys[1:]]
        if args.protocols:
            protocols = [p for p in protocols if p[0].startswith(tuple(args.protocols))]
        print(f"[dc] years {ys}, days {rep['days_per_year']}, complete station-days "
              f"{rep['complete_station_days_per_year']}, protocols {[p[0] for p in protocols]}", flush=True)
    rep["hottest_tenth_days"] = [str(d) for d, h in zip(C["days"], C["hot"]) if h]
    outs = {}
    for name, fit_days, test_days in protocols:
        out = run_protocol(C, fit_days, test_days, args, rng)
        if out is None:
            print(f"[dc] {name}: no test data, skipped", flush=True)
            continue
        rep["protocols"][name] = score(C, out, args, rng)
        rep["protocols"][name]["ci"] = ci_two_way(C, out, rng, args.boot)  # all protocols (7 Dec): levels too
        if args.years:
            outs[name] = out
        print(f"[dc] {name} scored", flush=True)
    p4 = [n for n in outs if n.startswith("P4_")]
    if args.years and len(p4) > 1:
        out = cat_outs([outs[n] for n in p4])
        rep["protocols"]["P4_pooled"] = score(C, out, args, rng)
        rep["protocols"]["P4_pooled"]["ci"] = ci_two_way(C, out, rng, args.boot)
        print(f"[dc] P4_pooled scored ({', '.join(p4)})", flush=True)
    path = sta.OUT / f"decision_calibration{args.tag}.json"
    path.write_text(json.dumps(rep, indent=1))
    figure(rep["protocols"], sta.OUT / f"decision_calibration{args.tag}.png",
           multi_cases(rep["protocols"]) if args.years else None)
    print(json.dumps({p: {"hourly": rep["protocols"][p]["hourly_coverage_90"], "diffs": rep["protocols"][p]["differences"]}
                      for p in rep["protocols"]}, indent=1))


if __name__ == "__main__":
    main()
