"""Measured HRRR 1 h forecast errors at LA stations, to set the ranges of a Sobol rerun.

Station minus HRRR at the station (bilinear), no citizen stations, daytime 10-17 PDT, summer 2022 hourly
(+2021/2023 at 09/12/15 PDT). Reports, for all days and for the hottest 10% (heatwave_uniformity.json):
air temperature error (K), dewpoint and RH error, wind ratio station/HRRR, global radiation ratio station/HRRR
(MesoWest + RAWS pyranometers that passed la_met_analysis.py's noon check), as mean, SD and 5-95% range.
Run: python scripts/measured_ranges.py [lead]   (env with pandas and scipy; lead 1 default, or 24 / 48)
"""
import json
import sys
from pathlib import Path

if __name__ == "__main__" and any(x in ("-h", "--help") for x in sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import la_met_analysis as A  # noqa: E402
import street_ta_structure as S  # noqa: E402
from la_utci_climatology import sun_position  # noqa: E402

LEAD = int(sys.argv[1]) if len(sys.argv) > 1 else 1  # HRRR lead: 1 (hrrr_met) or 24 / 48 (hrrr_met_fNN)
SUF = "" if LEAD == 1 else f"_f{LEAD:02d}"
d, st = A.load()
d = d[d.valid.str[:4].isin(["2021", "2022", "2023"])]  # leave out 2020 (stress-test year)
d = A.hrrr_at_stations(d, st, "hrrr_met" if LEAD == 1 else f"hrrr_met_f{LEAD:02d}")
d = d[d.provider != "APRSWXNET"].copy()
d["local"] = d.time.dt.tz_convert("America/Los_Angeles").dt.hour
d["date"] = (d.time - pd.Timedelta(hours=7)).dt.strftime("%Y-%m-%d")
hot = set(json.loads((S.OUT / "heatwave_uniformity.json").read_text())["hot_dates"])
d = d[(d.local >= 10) & (d.local <= 17)]
elev, cz, i0 = sun_position(pd.DatetimeIndex(d.time), d.lat.values, d.lon.values)
d["clear"] = 0.75 * i0 * cz ** 1.15
# pyranometer QC as in la_met_analysis: plausible values, stations with a sane noon ratio
ok_sw = d.sw.notna() & (d.sw >= 0) & (d.sw < 1.1 * d.clear + 50) & (d.h_sw > 50)
noon = d[ok_sw & (d.local >= 11) & (d.local <= 13)]
norm = (noon.sw / noon.clear).groupby(noon.station).quantile(0.9)
good = set(norm[(norm > 0.6) & (norm < 1.15)].index)
ok_sw &= d.station.isin(good)


def summ(x):
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), "mean": round(float(np.mean(x)), 3), "sd": round(float(np.std(x)), 3),
            "p5_p95": [round(float(v), 3) for v in np.percentile(x, [5, 95])]}


out = {}
for grp, sel in (("all_days", np.ones(len(d), bool)), ("hottest_10pct", d.date.isin(hot).values)):
    g = d[sel]
    gs = g[ok_sw[sel].values]
    out[grp] = {"ta_err_K": summ((g.t_c - g.h_t).values),
                "td_err_K": summ((g.td_c - g.h_td).values),
                "rh_err_pts": summ((g.rh - g.h_rh).values),
                "wind_ratio": summ((g.wind / g.h_ws.clip(lower=0.5)).values),
                "sw_ratio_obs_over_hrrr": summ((gs.sw / gs.h_sw).values)}
print(json.dumps(out, indent=1))
(S.OUT / f"measured_ranges{SUF}.json").write_text(json.dumps(out, indent=1))

# quantile tables (0..100%) on the hottest days, for the Sobol rerun with measured distributions
# (run_la_sobol.py --site pacoima_measured): truth = forecast + error, with error = station - HRRR, and
# radiation truth = forecast x (station / HRRR)
g = d[d.date.isin(hot).values]
gs = g[ok_sw[d.date.isin(hot).values].values]
lev = np.linspace(0, 100, 101)
qt = {"levels_pct": lev.tolist(),
      "ta_add": np.percentile((g.t_c - g.h_t).dropna(), lev).round(3).tolist(),
      "rh_add": np.percentile((g.rh - g.h_rh).dropna(), lev).round(3).tolist(),
      "kdown_scale": np.percentile((gs.sw / gs.h_sw).dropna(), lev).round(4).tolist(),
      "source": f"scripts/measured_ranges.py, HRRR lead {LEAD} h, hottest 10% of days 2021-2023 (lead > 1: 2022 "
                f"only), 10-17 PDT, no citizen stations"}
(S.OUT / f"measured_quantiles{SUF}.json").write_text(json.dumps(qt, indent=1))
print("quantiles written; 1/5/50/95/99%:", {k: [qt[k][i] for i in (1, 5, 50, 95, 99)] for k in ("ta_add", "rh_add", "kdown_scale")})
