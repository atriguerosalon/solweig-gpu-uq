"""Is air temperature uniform across the Los Angeles basin on the hottest days?

A direct test of a hypothesis raised in discussion: a heatwave is set by an anticyclone, whose scale is far larger
than a city, so on the hottest days air temperature (and the daily maximum) should be nearly uniform across the
basin, and street-to-street differences should be small.

Uses the station data and HRRR fields of street_ta_structure.py (~/street_ta; same quality control). For every
report time at 15:00 and 04:00 PDT, summers (Jun-Sep) 2021-2023, and for daily maxima/minima of summer 2022 (hourly):
  - spatial spread of observed air temperature across stations (SD, 10-90% range), and of HRRR at the stations;
  - the same for station minus HRRR after removing the basin-wide error (the part below HRRR's 3 km grid);
  - mean absolute difference between station pairs, binned by distance;
  - observed temperature against distance to the coast.
Days are split by basin heat: the HRRR 15:00 PDT temperature averaged over the whole domain; "hottest" = top 10%.
Citizen stations (APRSWXNET) read warm by day; every number is also given for the other networks alone.

Limits: stations are not in streets (closest pairs a few hundred metres apart); this measures neighbourhood to
basin scale. Temperatures are not corrected for height. Hourly data only for 2022.

Outputs: figures/street_ta/heatwave_uniformity.json and .png.
Usage:  python scripts/heatwave_uniformity.py          (env with scipy, pyproj, matplotlib)
"""

from __future__ import annotations

import sys as _sys

if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

_sys.path.insert(0, str(Path(__file__).resolve().parent))
import street_ta_structure as S  # noqa: E402

BINS = [0, 1, 2, 3, 5, 10, 20, 40, 80]


def basin_heat(times):
    """HRRR 15:00 PDT (22 UTC) temperature averaged over the domain, per local date."""
    out = {}
    for t in times:
        if t.endswith("T22"):
            out[t[:10]] = float(np.mean(np.load(S.RAW / "hrrr" / f"{t.replace('-', '').replace('T', '')}.npy")))
    return out


def local_date(t):
    return (datetime.strptime(t, "%Y-%m-%dT%H") - timedelta(hours=7)).strftime("%Y-%m-%d")


def spread(x):
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return None
    return float(np.std(x)), float(np.percentile(x, 90) - np.percentile(x, 10))


def pair_profile(T, lat, lon, D, rows):
    """Mean |T_i - T_j| by distance bin, pooled over the given time rows."""
    iu = np.triu_indices(len(lat), 1)
    d = D[iu]
    b = np.digitize(d, BINS) - 1
    s = np.zeros(len(BINS) - 1)
    n = np.zeros(len(BINS) - 1)
    for k in rows:
        x = T[k]
        ok = np.isfinite(x)
        okp = ok[iu[0]] & ok[iu[1]]
        diff = np.abs(x[iu[0]] - x[iu[1]])
        for j in range(len(BINS) - 1):
            m = okp & (b == j)
            s[j] += diff[m].sum()
            n[j] += m.sum()
    return [round(float(a / c), 2) if c > 0 else None for a, c in zip(s, n)], [int(c) for c in n]


def main():
    L = S.load()
    names, st = L["names"], L["st"]
    R, TH, times = L["R"], L["TH"], L["times"]
    Rc, qc = S.clean(R, L["keep"])  # QC on the residuals; the same mask is applied to the observations
    T = np.where(np.isfinite(Rc), Rc + TH, np.nan)  # observed temperature (C), QC'd
    Hs = np.where(np.isfinite(Rc), TH, np.nan)  # HRRR at the same stations and times
    lat = np.array([st[s]["lat"] for s in names])
    lon = np.array([st[s]["lon"] for s in names])
    cit = np.array([st[s]["provider"] == "APRSWXNET" for s in names])
    pred = {p["station"]: p for p in json.loads((S.RAW / "predictors.json").read_text())}
    coast = np.array([pred.get(s, {}).get("coast_km", np.nan) for s in names])
    D = S.km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])

    heat = basin_heat(times)
    thr = np.percentile(list(heat.values()), 90)
    hot_dates = {d for d, v in heat.items() if v >= thr}
    rep = {"qc": qc, "n_days": len(heat), "n_hot_days": len(hot_dates), "hot_threshold_hrrr_15pdt_c": round(thr, 1),
           "hot_dates": sorted(hot_dates)}

    for hr in (22, 11):
        rows = [k for k, t in enumerate(times) if int(t[-2:]) == hr and t[:4] in ("2021", "2022", "2023")]
        rows = [k for k in rows if local_date(times[k]) in heat]
        for net, mask in (("all", np.ones(len(names), bool)), ("no_citizen", ~cit)):
            out = {}
            for grp in ("hot", "other"):
                g = [k for k in rows if (local_date(times[k]) in hot_dates) == (grp == "hot")]
                o, h, r = [], [], []
                for k in g:
                    x = np.where(mask, T[k], np.nan)
                    hh = np.where(mask, Hs[k], np.nan)
                    res = x - hh
                    res = res - np.nanmean(res)
                    a, b, c = spread(x), spread(hh), spread(res)
                    if a and b and c:
                        o.append(a), h.append(b), r.append(c)
                o, h, r = np.array(o), np.array(h), np.array(r)
                prof, npairs = pair_profile(np.where(mask[None, :], T, np.nan), lat, lon, D, g)
                Tm = np.nanmean(np.where(mask[None, :], T[g], np.nan), axis=0)
                near, far = np.nanmean(Tm[coast < 5]), np.nanmean(Tm[coast > 30])
                out[grp] = {"n_times": len(o),
                            "obs_sd": round(float(np.median(o[:, 0])), 2), "obs_p90_p10": round(float(np.median(o[:, 1])), 2),
                            "hrrr_sd": round(float(np.median(h[:, 0])), 2), "hrrr_p90_p10": round(float(np.median(h[:, 1])), 2),
                            "below_grid_sd": round(float(np.median(r[:, 0])), 2),
                            "pair_mean_abs_diff_by_km": dict(zip([f"{a}-{b}" for a, b in zip(BINS[:-1], BINS[1:])], prof)),
                            "pairs_per_bin": npairs,
                            "coast_lt5km_c": round(float(near), 1), "inland_gt30km_c": round(float(far), 1),
                            "mean_obs_c": round(float(np.nanmean(Tm)), 1)}
            rep[f"{S.NAMES[hr]}_{net}"] = out

    # close pairs: is the difference between stations < 1 km apart lasting (siting, surroundings: predictable from
    # land cover, the forecast layer's job) or different every day (the nowcast layer's job)?
    for hr in (22, 11):
        rows = [k for k, t in enumerate(times) if int(t[-2:]) == hr and local_date(t) in heat]
        c, m, e = S.decompose(np.where(~cit[None, :], Rc[rows], np.nan))
        iu = np.triu_indices(len(names), 1)
        close = (D[iu] < 1.0) & np.isfinite(m[iu[0]]) & np.isfinite(m[iu[1]])
        a, b = iu[0][close], iu[1][close]
        out = {"n_pairs": int(close.sum()), "lasting_mean_abs": round(float(np.mean(np.abs(m[a] - m[b]))), 2)}
        for grp in ("hot", "other"):
            g = np.array([(local_date(times[k]) in hot_dates) == (grp == "hot") for k in rows])
            de = np.abs(e[g][:, a] - e[g][:, b])
            dr = np.abs((Rc[rows][g][:, a]) - (Rc[rows][g][:, b]))
            out[grp] = {"total_mean_abs": round(float(np.nanmean(dr)), 2),
                        "daily_part_mean_abs": round(float(np.nanmean(de)), 2)}
        rep[f"close_pairs_{S.NAMES[hr]}_no_citizen"] = out

    # daily max / min, summer 2022, hourly
    dates = sorted({local_date(t) for t in times if t.startswith("2022")})
    tmax, tmin, dd = [], [], []
    for d in dates:
        rows = [k for k, t in enumerate(times) if local_date(t) == d]
        if len(rows) < 22:
            continue
        X = T[rows]
        ok = np.sum(np.isfinite(X), axis=0) >= 20
        tmax.append(np.where(ok, np.nanmax(X, axis=0), np.nan))
        tmin.append(np.where(ok, np.nanmin(X, axis=0), np.nan))
        dd.append(d)
    tmax, tmin = np.array(tmax), np.array(tmin)
    daily = {}
    for net, mask in (("all", np.ones(len(names), bool)), ("no_citizen", ~cit)):
        for grp in ("hot", "other"):
            sel = [i for i, d in enumerate(dd) if (d in hot_dates) == (grp == "hot") and d in heat]
            sx = [spread(np.where(mask, tmax[i], np.nan)) for i in sel]
            sn = [spread(np.where(mask, tmin[i], np.nan)) for i in sel]
            sx, sn = [s for s in sx if s], [s for s in sn if s]
            Mx = np.nanmean(np.where(mask[None, :], tmax[sel], np.nan), axis=0)
            daily[f"{net}_{grp}"] = {"n_days": len(sx),
                                     "tmax_sd": round(float(np.median([s[0] for s in sx])), 2),
                                     "tmax_p90_p10": round(float(np.median([s[1] for s in sx])), 2),
                                     "tmin_sd": round(float(np.median([s[0] for s in sn])), 2),
                                     "tmin_p90_p10": round(float(np.median([s[1] for s in sn])), 2),
                                     "tmax_coast_lt5km": round(float(np.nanmean(Mx[coast < 5])), 1),
                                     "tmax_inland_gt30km": round(float(np.nanmean(Mx[coast > 30])), 1)}
    rep["daily_2022"] = daily
    # hottest single day of 2022 by basin heat: the spread that day
    if dd:
        best = max((d for d in dd if d in heat), key=lambda d: heat[d])
        i = dd.index(best)
        x = tmax[i][~cit]
        x = x[np.isfinite(x)]
        rep["hottest_day_2022"] = {"date": best, "n_stations": int(len(x)), "tmax_min": round(float(x.min()), 1),
                                   "tmax_p10": round(float(np.percentile(x, 10)), 1),
                                   "tmax_median": round(float(np.median(x)), 1),
                                   "tmax_p90": round(float(np.percentile(x, 90)), 1),
                                   "tmax_max": round(float(x.max()), 1)}

    S.OUT.mkdir(parents=True, exist_ok=True)
    (S.OUT / "heatwave_uniformity.json").write_text(json.dumps(rep, indent=1))
    figure(rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "hot_dates"}, indent=1))


def figure(rep):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    xs = [(a + b) / 2 for a, b in zip(BINS[:-1], BINS[1:])]
    for key, ls in (("15:00 PDT_no_citizen", "-"), ("04:00 PDT_no_citizen", "--")):
        for grp, c in (("hot", "#c2410c"), ("other", "#64748b")):
            y = list(rep[key][grp]["pair_mean_abs_diff_by_km"].values())
            ax[0].plot(xs, y, ls, color=c, marker="o", ms=3, label=f"{key[:9]} {grp}")
    ax[0].set_xscale("log"); ax[0].set_xlabel("distance between stations (km)")
    ax[0].set_ylabel("mean |difference| (K)"); ax[0].set_title("a  Station pairs (no citizen stations)", loc="left")
    ax[0].legend(fontsize=7)
    for j, key in enumerate(("15:00 PDT_no_citizen", "04:00 PDT_no_citizen")):
        for k, grp in enumerate(("hot", "other")):
            r = rep[key][grp]
            ax[1].bar(j * 3 + k, r["obs_sd"], color=["#c2410c", "#64748b"][k], alpha=0.85)
            ax[1].plot([j * 3 + k - 0.35, j * 3 + k + 0.35], [r["hrrr_sd"]] * 2, "k-", lw=2)
            ax[1].plot([j * 3 + k - 0.35, j * 3 + k + 0.35], [r["below_grid_sd"]] * 2, "k:", lw=2)
    ax[1].set_xticks([0, 1, 3, 4], ["15h hot", "15h other", "04h hot", "04h other"])
    ax[1].set_ylabel("spatial SD across stations (K)")
    ax[1].set_title("b  Bars: observed; solid: HRRR; dotted: below grid", loc="left", fontsize=9)
    for j, key in enumerate(("15:00 PDT_no_citizen", "04:00 PDT_no_citizen")):
        for k, grp in enumerate(("hot", "other")):
            r = rep[key][grp]
            ax[2].plot([0, 1], [r["coast_lt5km_c"], r["inland_gt30km_c"]], ["-", "--"][j], marker="o",
                       color=["#c2410c", "#64748b"][k], label=f"{key[:5]} {grp}")
    ax[2].set_xticks([0, 1], ["< 5 km from coast", "> 30 km inland"]); ax[2].set_ylabel("mean observed (C)")
    ax[2].set_title("c  Coast vs inland", loc="left"); ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(S.OUT / "heatwave_uniformity.png", dpi=150)


if __name__ == "__main__":
    main()
