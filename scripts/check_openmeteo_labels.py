"""What does an hourly shortwave_radiation value of the Open-Meteo ERA5 archive cover: [h-1, h] or [h, h+1]?

SOLWEIG reads radiation at met-file hour h as the mean over [h-1, h] (it puts the sun at h minus half a time step,
solweig_gpu sun_position.py). make_la_met.py takes radiation from the Open-Meteo archive. This script settles the
archive's labelling once, on clear days, without trusting the documentation: for each day it fetches the hourly
radiation at a tile point (several request variants: timezone America/Los_Angeles, GMT, auto; default model and
models=era5), and compares it with a clear-sky curve integrated minute by minute over the two candidate windows,
[h-1, h] and [h, h+1] (0.75 I0 cos(z)^1.15, NOAA sun position; only the shape matters, so the fit allows a scale).
It also lists the first and last labels with sun against the computed sunrise and sunset. Days: the clearest days of
figures/more_days/day_candidates.json (no low cloud in the morning reports at either station, ERA5 morning and
afternoon radiation >= 93% of the clear-day reference at both points), plus given dates.

    python scripts/check_openmeteo_labels.py --candidates figures/more_days/day_candidates.json \
        --out figures/more_days/openmeteo_labels.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_la_domain import fetch  # noqa: E402

OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"
POINTS = {"VNY": (34.2735, -118.41), "CQT": (34.0141, -118.2879)}
VARIANTS = {"la": {"timezone": "America/Los_Angeles"}, "gmt": {"timezone": "GMT"}, "auto": {"timezone": "auto"},
            "la_era5": {"timezone": "America/Los_Angeles", "models": "era5"}}


def cos_zenith(t_utc: np.ndarray, lat: float, lon: float) -> np.ndarray:
    """NOAA approximation; t_utc as numpy datetime64[m]."""
    t = t_utc.astype("datetime64[m]")
    doy = (t.astype("datetime64[D]") - t.astype("datetime64[Y]")).astype(int) + 1
    hour = (t - t.astype("datetime64[D]")).astype(int) / 60.0
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.radians((hour * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    return np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)


def clear_mean(start_utc: np.datetime64, lat: float, lon: float) -> float:
    t = start_utc + np.arange(60).astype("timedelta64[m]")  # minute starts (30 s offset is negligible)
    cz = np.clip(cos_zenith(t, lat, lon), 0, 1)
    return float(np.mean(0.75 * 1361 * cz ** 1.15))


def fit(obs: np.ndarray, model: np.ndarray) -> dict:
    """Least-squares scale a: obs ~ a model; RMSE and correlation over hours where either is > 0."""
    m = (obs > 0) | (model > 0)
    a = float(np.sum(obs[m] * model[m]) / np.sum(model[m] ** 2))
    return {"scale": a, "rmse_wm2": float(np.sqrt(np.mean((obs[m] - a * model[m]) ** 2))),
            "corr": float(np.corrcoef(obs[m], model[m])[0, 1])}


def check(day: str, point: str, variant: str) -> dict:
    lat, lon = POINTS[point]
    d = json.loads(fetch(OPEN_METEO, {"latitude": lat, "longitude": lon, "start_date": day, "end_date": day,
                                      "hourly": "shortwave_radiation", **VARIANTS[variant]}))
    off = int(d["utc_offset_seconds"])
    times = d["hourly"]["time"]
    sw = np.array([0.0 if v is None else v for v in d["hourly"]["shortwave_radiation"]])
    # label times in UTC (the API's local labels minus its stated offset)
    lab_utc = np.array([np.datetime64(t) - np.timedelta64(off, "s") for t in times]).astype("datetime64[m]")
    prev = np.array([clear_mean(t - np.timedelta64(60, "m"), lat, lon) for t in lab_utc])
    foll = np.array([clear_mean(t, lat, lon) for t in lab_utc])
    fp, ff = fit(sw, prev), fit(sw, foll)
    # sunrise / sunset in UTC (minute resolution) on this local day
    tm = lab_utc[0] + np.arange(24 * 60).astype("timedelta64[m]")
    up = cos_zenith(tm, lat, lon) > 0
    rise, sset = tm[np.argmax(up)], tm[len(up) - 1 - np.argmax(up[::-1])]
    sun_labels = [t for t, v in zip(times, sw) if v > 0]
    return {"utc_offset_seconds": off, "timezone": d.get("timezone"), "first_label_with_sun": sun_labels[0],
            "last_label_with_sun": sun_labels[-1],
            "sunrise_utc": str(rise), "sunset_utc": str(sset),
            "sunrise_in_api_labels": str(rise + np.timedelta64(off // 60, "m")),
            "sunset_in_api_labels": str(sset + np.timedelta64(off // 60, "m")),
            "fit_preceding_hour": fp, "fit_following_hour": ff,
            "better": "preceding [h-1, h]" if fp["rmse_wm2"] < ff["rmse_wm2"] else "following [h, h+1]",
            "values": sw.tolist(), "labels": times}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, default=Path("figures/more_days/day_candidates.json"))
    ap.add_argument("--dates", nargs="*", default=["2019-07-30", "2020-09-06"])
    ap.add_argument("--n-clear", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("figures/more_days/openmeteo_labels.json"))
    a = ap.parse_args()
    days = json.loads(a.candidates.read_text())["days"]
    clear = []
    for d, m in sorted(days.items()):
        try:
            if all(m[s]["low_cloud_share_05_10"] == 0 and m[s]["era5_rad_frac_07_11"] >= 0.93
                   and m[s]["era5_rad_frac_12_16"] >= 0.93 for s in POINTS):
                clear.append(d)
        except (KeyError, TypeError):
            continue
    # spread over the summers: every k-th clear day
    pick = [clear[i] for i in np.linspace(0, len(clear) - 1, min(a.n_clear, len(clear))).astype(int)] if clear else []
    out = {"source": "scripts/check_openmeteo_labels.py", "n_clear_days_found": len(clear), "days": {}}
    for d in sorted(set(pick) | set(a.dates)):
        out["days"][d] = {}
        for p in POINTS:
            for v in VARIANTS:
                r = check(d, p, v)
                out["days"][d][f"{p}|{v}"] = r
                print(f"{d} {p} {v:8s} off {r['utc_offset_seconds'] / 3600:+.0f} h  sun labels "
                      f"{r['first_label_with_sun'][11:16]}-{r['last_label_with_sun'][11:16]}  sunrise/set in labels "
                      f"{r['sunrise_in_api_labels'][11:16]}/{r['sunset_in_api_labels'][11:16]}  rmse prev "
                      f"{r['fit_preceding_hour']['rmse_wm2']:5.1f} foll {r['fit_following_hour']['rmse_wm2']:5.1f}"
                      f" -> {r['better']}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print("written", a.out)


if __name__ == "__main__":
    main()
