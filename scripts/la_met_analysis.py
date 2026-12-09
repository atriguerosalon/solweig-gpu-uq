"""Radiation, humidity and wind at Los Angeles stations against HRRR (data from la_met_obs.py).

1. Radiation: HRRR 1 h forecast of surface downward shortwave (instantaneous) against station pyranometers,
   summer 2022 hourly (+ 09/12/15 PDT in 2021 and 2023): bias, MAE and RMSE in W/m2 and relative to the observed
   mean, by local hour, by distance to the coast, by network, and in clear vs cloudy hours. The Sobol analysis
   assumed radiation errors of +-10%.
   QC: daytime only (sun above 10 deg); reports above 1.1 x a clear-sky estimate dropped; stations whose
   clear-sky-normalised median at noon is under 0.6 or over 1.15 (shaded, tilted or dirty sensors) dropped.
2. Humidity and wind: spread across stations and below HRRR's grid, hottest days vs others, at 15:00 and 04:00 PDT
   (as heatwave_uniformity.py does for air temperature); humidity as dewpoint (absolute) and relative humidity.

Outputs: figures/street_ta/la_met_check.json and .png
Usage:  python scripts/la_met_analysis.py              (env with scipy, pyproj, pandas, matplotlib)
"""

from __future__ import annotations

import sys as _sys

if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)

import json
from pathlib import Path

import numpy as np
import pandas as pd

_sys.path.insert(0, str(Path(__file__).resolve().parent))
import street_ta_structure as S  # noqa: E402
from la_utci_climatology import sun_position  # noqa: E402

GOOD = {"V", "S", "C", "G", "Z", ""}


def load():
    d = pd.read_csv(S.RAW / "met_obs.csv", dtype={"t_dd": str, "td_dd": str, "rh_dd": str, "wind_dd": str,
                                                    "sw_dd": str}, keep_default_na=False, na_values=[""])
    d = d[d.station != "MISSING"].copy()
    for c in ("lat", "lon", "elev", "t_c", "td_c", "rh", "wind", "sw"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for v, dd in (("t_c", "t_dd"), ("td_c", "td_dd"), ("rh", "rh_dd"), ("wind", "wind_dd")):
        d.loc[~d[dd].fillna("").isin(GOOD), v] = np.nan
    d["time"] = pd.to_datetime(d.valid, format="%Y-%m-%dT%H", utc=True)
    st = d.groupby("station").agg(lat=("lat", "median"), lon=("lon", "median"), provider=("provider", "first"))
    return d, st


def hrrr_at_stations(d, st, folder="hrrr_met"):
    from scipy.interpolate import RegularGridInterpolator

    stations = {s: {"lat": r.lat, "lon": r.lon} for s, r in st.iterrows()}
    names, (gy, gx), pts, _ = S.hrrr_at(stations)
    idx = {s: k for k, s in enumerate(names)}
    out = {k: np.full(len(d), np.nan) for k in ("h_t", "h_td", "h_rh", "h_ws", "h_sw")}
    d = d.reset_index(drop=True)
    for t, g in d.groupby("valid"):
        p = S.RAW / folder / f"{t.replace('-', '').replace('T', '')}.npz"
        if not p.exists():
            continue
        f = np.load(p)
        if "sw" not in f.files:
            continue
        rows = g.index.values
        P = pts[[idx[s] for s in g.station]]
        I = lambda a: RegularGridInterpolator((gy, gx), a)(P)  # noqa: E731
        out["h_t"][rows] = I(f["t2m"]) - 273.15
        out["h_td"][rows] = I(f["d2m"]) - 273.15
        out["h_rh"][rows] = I(f["r2"])
        out["h_ws"][rows] = np.hypot(I(f["u10"]), I(f["v10"]))
        out["h_sw"][rows] = I(f["sw"])
    for k, v in out.items():
        d[k] = v
    return d


def radiation(d, coast):
    elev, cz, i0 = sun_position(pd.DatetimeIndex(d.time), d.lat.values, d.lon.values)
    clear = 0.75 * i0 * cz ** 1.15  # simple clear-sky GHI (sea-level, dry-ish atmosphere)
    r = d.assign(elev=elev, clear=clear, local=d.time.dt.tz_convert("America/Los_Angeles").dt.hour)
    r = r[(r.elev > 10) & r.sw.notna() & r.h_sw.notna() & (r.sw >= 0) & (r.sw < 1.1 * r.clear + 50)]
    noon = r[(r.local >= 11) & (r.local <= 13)]
    norm = (noon.sw / noon.clear).groupby(noon.station).quantile(0.9)  # clearest noons per station
    ok = norm[(norm > 0.6) & (norm < 1.15)].index
    rep = {"stations_with_pyranometer": int(r.station.nunique()), "stations_kept": int(len(ok)),
           "stations_dropped_by_noon_check": int(r.station.nunique() - len(ok))}
    r = r[r.station.isin(ok)].copy()
    r["err"] = r.h_sw - r.sw
    r["coast"] = r.station.map(coast)
    r["kt"] = r.sw / r.clear

    def stats(x):
        if len(x) < 50:
            return None
        return {"n": int(len(x)), "obs_mean": round(float(x.sw.mean()), 0), "bias": round(float(x.err.mean()), 0),
                "mae": round(float(x.err.abs().mean()), 0), "rmse": round(float(np.sqrt((x.err ** 2).mean())), 0),
                "bias_pct": round(100 * float(x.err.mean() / x.sw.mean()), 1),
                "mae_pct": round(100 * float(x.err.abs().mean() / x.sw.mean()), 1),
                "share_abs_err_gt_10pct": round(float((x.err.abs() > 0.1 * x.sw.clip(lower=100)).mean()), 2)}

    rep["all"] = stats(r)
    rep["by_local_hour"] = {int(h): stats(g) for h, g in r.groupby("local")}
    bins = [0, 5, 15, 30, 200]
    r["cbin"] = pd.cut(r.coast, bins, labels=["<5 km", "5-15 km", "15-30 km", ">30 km"])
    rep["by_coast"] = {str(k): stats(g) for k, g in r.groupby("cbin", observed=True)}
    rep["morning_07_11_by_coast"] = {str(k): stats(g) for k, g in r[(r.local >= 7) & (r.local <= 11)]
                                     .groupby("cbin", observed=True)}
    rep["by_network"] = {str(k): stats(g) for k, g in r.groupby("provider") if len(g) > 500}
    rep["clear_hours_kt_gt_0.8"] = stats(r[r.kt > 0.8])
    rep["cloudy_hours_kt_lt_0.6"] = stats(r[r.kt < 0.6])
    per_st = r.groupby("station").apply(lambda g: g.err.mean() / g.sw.mean() * 100)
    rep["per_station_bias_pct_p10_p50_p90"] = [round(float(x), 1) for x in np.percentile(per_st, [10, 50, 90])]
    return rep, r


def uniformity(d, hot_dates, coast, cit):
    out = {}
    d = d.assign(date=(d.time - pd.Timedelta(hours=7)).dt.strftime("%Y-%m-%d"), hr=d.time.dt.hour)
    d = d[~d.station.map(cit)]
    for hr, lab in ((22, "15:00 PDT"), (11, "04:00 PDT")):
        s = d[d.hr == hr]
        for v, h in (("td_c", "h_td"), ("rh", "h_rh"), ("wind", "h_ws")):
            res = {}
            for grp in ("hot", "other"):
                g = s[s.date.isin(hot_dates) == (grp == "hot")]
                sd_o, sd_h, sd_r = [], [], []
                for _, x in g.groupby("valid"):
                    x = x[[v, h]].dropna()
                    if len(x) < 30:
                        continue
                    sd_o.append(x[v].std()); sd_h.append(x[h].std())
                    r = x[v] - x[h]
                    sd_r.append((r - r.mean()).std())
                if not sd_o:
                    continue
                gg = g.assign(c=g.station.map(coast))
                res[grp] = {"n_times": len(sd_o), "obs_sd": round(float(np.median(sd_o)), 2),
                            "hrrr_sd": round(float(np.median(sd_h)), 2),
                            "below_grid_sd": round(float(np.median(sd_r)), 2),
                            "obs_mean": round(float(g[v].mean()), 2), "hrrr_mean": round(float(g[h].mean()), 2),
                            "coast_lt5km": round(float(gg[gg.c < 5][v].mean()), 2),
                            "inland_gt30km": round(float(gg[gg.c > 30][v].mean()), 2)}
            out[f"{lab} {v}"] = res
    return out


def main():
    d, st = load()
    d = d[d.valid.str[:4].isin(["2021", "2022", "2023"])]  # 2020 (stress-test download) is not part of this check
    pred = {p["station"]: p for p in json.loads((S.RAW / "predictors.json").read_text())}
    # coast distance: from predictors where known, else from the nearest known station (approximation)
    known = pd.DataFrame([{"s": k, "lat": v["lat"], "lon": v["lon"], "c": v["coast_km"]} for k, v in pred.items()])
    coast = {}
    for s, r in st.iterrows():
        if s in pred:
            coast[s] = pred[s]["coast_km"]
        else:
            k = int(np.argmin(S.km(r.lat, r.lon, known.lat.values, known.lon.values)))
            coast[s] = float(known.c.values[k])
    cit = {s: r.provider == "APRSWXNET" for s, r in st.iterrows()}
    d = hrrr_at_stations(d, st)
    rep = {}
    rep["radiation"], r = radiation(d, coast)
    hot = json.loads((S.OUT / "heatwave_uniformity.json").read_text())["hot_dates"]
    rep["uniformity_no_citizen"] = uniformity(d, set(hot), coast, cit)
    (S.OUT / "la_met_check.json").write_text(json.dumps(rep, indent=1))
    figure(rep)
    print(json.dumps(rep, indent=1)[:6000])


def figure(rep):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    h = rep["radiation"]["by_local_hour"]
    hrs = [k for k in sorted(h) if h[k]]
    ax[0].plot(hrs, [h[k]["bias"] for k in hrs], "o-", color="#c2410c", label="bias (HRRR - obs)")
    ax[0].plot(hrs, [h[k]["mae"] for k in hrs], "s--", color="#334155", label="mean abs. error")
    ax[0].axhline(0, color="k", lw=0.6)
    ax2 = ax[0].twinx()
    ax2.plot(hrs, [h[k]["obs_mean"] * 0.1 for k in hrs], ":", color="#64748b")
    ax2.set_ylabel("10% of observed mean (W/m2, dotted)")
    ax[0].set_xlabel("local hour (PDT)"); ax[0].set_ylabel("W/m2")
    ax[0].set_title("a  HRRR global radiation vs pyranometers", loc="left", fontsize=10)
    ax[0].legend(fontsize=7)
    c = rep["radiation"]["morning_07_11_by_coast"]
    ks = [k for k in c if c[k]]
    ax[1].bar(ks, [c[k]["bias_pct"] for k in ks], color="#c2410c", alpha=0.8, label="bias %")
    ax[1].bar(ks, [c[k]["mae_pct"] for k in ks], color="none", edgecolor="k", label="mean abs. error %")
    ax[1].axhline(10, color="#64748b", ls=":", lw=1)
    ax[1].set_ylabel("% of observed mean"); ax[1].legend(fontsize=7)
    ax[1].set_title("b  Mornings 07-11 PDT by distance to coast", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(S.OUT / "la_met_check.png", dpi=150)


if __name__ == "__main__":
    main()
