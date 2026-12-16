"""Pick extra days of different weather type for the Sobol / probability-map comparison (paper gap 7).

The street-scale results rest on 30 Jul 2019 (ordinary warm day) and 6 Sep 2020 (record heat). This script scans
the summers (June-September) 2019-2022 at the two airport stations that force the two tiles, Van Nuys (VNY,
Pacoima tile) and Downtown USC (CQT, venue tile), from the IEM ASOS archive (routine METARs: air temperature, dew
point, relative humidity, wind, sky cover and cloud base), plus ERA5 global radiation and low cloud at the two tile
points from the Open-Meteo archive (the radiation make_la_met.py puts into the met files), and ranks days of three
types:

  marine   morning low cloud: ERA5 radiation 07-11 h below 70% of clear sky at both points, BKN/OVC below 3000 ft in
           at least half of the 05-10 h reports at CQT, afternoon (12-16 h) radiation above 85% of clear sky, and
           Van Nuys warm enough (Tmax >= 30 C) that the heat-stress thresholds are not trivially missed; ranked by the
           mean morning radiation fraction (lowest first)
  humid    14-20 Aug 2020 heatwave: the day with the highest mean 12-17 h dew point at the two stations (mean of the
           two), with its Tmax for reference
  hot2022  31 Aug-9 Sep 2022 heatwave (the September test period of the calibration): the day with the highest
           mean of the two stations' Tmax

Clear-day reference: the 95th percentile of ERA5 radiation at the same hour within +-10 days of the year over the
four summers (clear_reference; hourly ERA5 values are means over the preceding hour, so 07-11 h = values at 08-11).
Output: JSON with per-day metrics for every scanned day and the ranked candidates.

    python scripts/more_days_select.py --out figures/more_days/day_candidates.json
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_la_domain import fetch  # noqa: E402

IEM = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"
SITES = {"VNY": {"tile": "pacoima", "lat": 34.2735, "lon": -118.41},
         "CQT": {"tile": "venue", "lat": 34.0141, "lon": -118.2879}}
YEARS = (2019, 2020, 2021, 2022)
LOW_CLOUD_FT = 3000


def asos(stations: list[str], year: int) -> dict:
    """{station: {date: {hour: report}}}: last routine report in each clock hour (local time)."""
    params = {"station": stations, "data": ["tmpc", "dwpc", "relh", "sknt", "skyc1", "skyl1", "skyc2", "skyl2"],
              "tz": "America/Los_Angeles", "format": "onlycomma", "latlon": "no", "missing": "M", "trace": "T",
              "direct": "no", "report_type": "3", "year1": year, "month1": 6, "day1": 1, "year2": year,
              "month2": 10, "day2": 1}
    query = "&".join(f"{k}={v}" for k, vs in params.items() for v in (vs if isinstance(vs, list) else [vs]))
    out: dict = {}
    for r in csv.DictReader(io.StringIO(fetch(f"{IEM}?{query}").decode())):
        t = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M")
        out.setdefault(r["station"], {}).setdefault(t.date().isoformat(), {})[t.hour] = r
    return out


def era5(lat: float, lon: float, year: int) -> dict:
    d = json.loads(fetch(OPEN_METEO, {
        "latitude": lat, "longitude": lon, "start_date": f"{year}-06-01", "end_date": f"{year}-09-30",
        "hourly": "shortwave_radiation,cloud_cover_low,temperature_2m", "timezone": "America/Los_Angeles"}))
    h = d["hourly"]
    out: dict = {}
    for t, sw, cl in zip(h["time"], h["shortwave_radiation"], h["cloud_cover_low"]):
        out.setdefault(t[:10], {})[int(t[11:13])] = (sw, cl)
    return out


def clear_reference(era_all: dict) -> dict:
    """{date: {hour: W/m2}}: the 95th percentile of ERA5 radiation at that hour over the days within +-10 days of
    the year (all summers), a clear-day reference from the same data set (a simple clear-sky formula is too low
    at low sun)."""
    by = {}
    for d, hours in era_all.items():
        doy = date.fromisoformat(d).timetuple().tm_yday
        for h, (sw, _) in hours.items():
            if sw is not None:
                by.setdefault((doy, h), []).append(sw)
    out = {}
    for d in era_all:
        doy = date.fromisoformat(d).timetuple().tm_yday
        out[d] = {h: float(np.percentile(sum((by.get((k, h), []) for k in range(doy - 10, doy + 11)), []), 95))
                  for h in range(24)}
    return out


def fnum(x: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def day_metrics(stn: dict, era: dict, d: str, ref: dict) -> dict:
    rep = stn.get(d, {})
    ta = np.array([fnum(rep[h]["tmpc"]) if h in rep else np.nan for h in range(24)])
    td = np.array([fnum(rep[h]["dwpc"]) if h in rep else np.nan for h in range(24)])
    rh = np.array([fnum(rep[h]["relh"]) if h in rep else np.nan for h in range(24)])

    def low(h):
        r = rep.get(h)
        if r is None:
            return np.nan
        for c, l in (("skyc1", "skyl1"), ("skyc2", "skyl2")):
            if r[c] in ("BKN", "OVC", "VV") and fnum(r[l]) <= LOW_CLOUD_FT:
                return 1.0
        return 0.0

    e = era.get(d, {})

    def frac(hours):
        sw = [e[h][0] for h in hours if h in e and e[h][0] is not None]
        cs = [ref[h] for h in hours if h in e and e[h][0] is not None]
        return float(np.sum(sw) / np.sum(cs)) if cs and np.sum(cs) > 0 else float("nan")

    lowm = [low(h) for h in range(5, 11)]
    n_rep = int(np.sum(np.isfinite(ta)))
    return {"n_reports": n_rep,
            "tmax": float(np.nanmax(ta)) if n_rep else None, "tmin": float(np.nanmin(ta)) if n_rep else None,
            "td_12_17_mean": float(np.nanmean(td[12:18])) if np.isfinite(td[12:18]).any() else None,
            "rh_min": float(np.nanmin(rh)) if np.isfinite(rh).any() else None,
            "low_cloud_share_05_10": float(np.nanmean(lowm)) if np.isfinite(lowm).any() else None,
            "era5_rad_frac_07_11": frac(range(8, 12)), "era5_rad_frac_12_16": frac(range(13, 17)),
            "era5_low_cloud_07_10_mean": float(np.mean([e[h][1] for h in range(7, 11) if h in e])) if e else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("figures/more_days/day_candidates.json"))
    a = ap.parse_args()
    days: dict = {}
    asos_y, era_s = {}, {s: {} for s in SITES}
    for y in YEARS:
        asos_y[y] = asos(list(SITES), y)
        for s, info in SITES.items():
            era_s[s].update(era5(info["lat"], info["lon"], y))
        print(f"[select] {y} downloaded", flush=True)
    for s in SITES:
        ref = clear_reference(era_s[s])
        for d in sorted(era_s[s]):
            days.setdefault(d, {})[s] = day_metrics(asos_y[int(d[:4])].get(s, {}), era_s[s], d, ref[d])

    def ok(d, s, k):
        v = days[d].get(s, {}).get(k)
        return v is not None and np.isfinite(v)

    marine, marine_any = [], []  # marine_any: the same without the Van Nuys Tmax and 70% conditions (diagnostic)
    for d, m in days.items():
        if not all(ok(d, s, k) for s in SITES for k in ("era5_rad_frac_07_11", "era5_rad_frac_12_16", "tmax")):
            continue
        if not ok(d, "CQT", "low_cloud_share_05_10"):
            continue
        f = float(np.mean([m[s]["era5_rad_frac_07_11"] for s in SITES]))
        if min(m[s]["era5_rad_frac_12_16"] for s in SITES) > 0.85 and m["CQT"]["low_cloud_share_05_10"] >= 0.5:
            marine_any.append((f, d))
            if max(m[s]["era5_rad_frac_07_11"] for s in SITES) < 0.7 and m["VNY"]["tmax"] >= 30:
                marine.append((f, d))
    marine.sort()
    marine_any.sort()

    def window(a0, a1):
        return [d for d in days if a0 <= d <= a1 and all(ok(d, s, "tmax") and ok(d, s, "td_12_17_mean") for s in SITES)]

    humid = sorted(window("2020-08-14", "2020-08-20"),
                   key=lambda d: -np.mean([days[d][s]["td_12_17_mean"] for s in SITES]))
    hot = sorted(window("2022-08-31", "2022-09-09"), key=lambda d: -np.mean([days[d][s]["tmax"] for s in SITES]))
    res = {"source": "IEM ASOS routine METARs (VNY, CQT), ERA5 via Open-Meteo archive at the tile points; summers "
                     f"{YEARS[0]}-{YEARS[-1]} Jun-Sep; scripts/more_days_select.py",
           "sites": SITES, "criteria": __doc__.split("types:")[1].split("Clear-day reference")[0].strip(),
           "candidates": {"marine": [{"date": d, "mean_morning_rad_frac": f, **{s: days[d][s] for s in SITES}}
                                     for f, d in marine[:15]],
                          "marine_any": [{"date": d, "mean_morning_rad_frac": f, **{s: days[d][s] for s in SITES}}
                                         for f, d in marine_any[:15]],
                          "humid": [{"date": d, **{s: days[d][s] for s in SITES}} for d in humid],
                          "hot2022": [{"date": d, **{s: days[d][s] for s in SITES}} for d in hot]},
           "reference_days": {d: days.get(d) for d in ("2019-07-30", "2020-09-06", "2019-06-15")},
           "days": days}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    for k, v in res["candidates"].items():
        print(f"== {k}")
        for c in v[:8]:
            print(c["date"], " | ".join(f"{s} Tmax {c[s]['tmax']:.1f} Td {c[s]['td_12_17_mean'] or float('nan'):.1f} "
                                        f"low {c[s]['low_cloud_share_05_10'] if c[s]['low_cloud_share_05_10'] is not None else float('nan'):.2f} "
                                        f"rad am {c[s]['era5_rad_frac_07_11']:.2f} pm {c[s]['era5_rad_frac_12_16']:.2f}"
                                        for s in SITES))
    for d, v in res["reference_days"].items():
        if v:
            print("ref", d, {s: {k: (round(x, 2) if isinstance(x, float) else x) for k, x in v[s].items()} for s in v})
    print("written", a.out)


if __name__ == "__main__":
    main()
