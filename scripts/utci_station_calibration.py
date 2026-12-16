"""Calibrate the inputs or the decision, on UTCI instead of air temperature (Los Angeles stations, summer 2022 by default).

decision_calibration.py tests methods A / B / C / B_aci on station air temperature. The street maps act on UTCI, which
also depends on humidity, wind and radiation. This script closes that loop at the stations: it builds, per station,
local day and hour,

    station UTCI proxy   UTCI(Ta_obs, RH_obs, wind, Tmrt(Ta_obs, RH_obs, radiation))
    forecast UTCI        UTCI(Ta_HRRR, RH_HRRR, wind_HRRR, Tmrt(Ta_HRRR, RH_HRRR, shortwave_HRRR)), at the chosen lead

and runs decision_calibration.py unchanged on these two cubes (same stations, quality control, 5 km block folds,
predictor = forecast + mean bias + offset model from the surroundings, methods, protocols P1/P2 and scores). The
decisions become: daily maximum UTCI, hours above 32 C (strong heat stress) and above 38 C (very strong), and 4 h or
more above 32 / 38 C. In the JSON the keys keep their air-temperature names: D2 = hours > 32, "D2_35" = hours > 38,
E32 = event at 32, "E35" = event at 38 (thresholds stored under "utci_thresholds").

Tmrt is the six-directional model of la_utci_climatology.py for a person in the open sun (or in shade, --exposure
shade) at the station: global radiation split into direct and diffuse (Erbs et al. 1982), sky longwave from humidity
and the clearness index. It is a point proxy, not SOLWEIG: no buildings or trees around the station.

Choices that decide which errors enter the calibration (both sides use the same source when "hrrr1"):
    --wind obs    station anemometer on the observed side (sites vary: CWOP often sheltered); hrrr = HRRR 1 h wind
    --index wbgt  outdoor WBGT instead of UTCI (Stull wet bulb, globe temperature from Tmrt; thresholds 28 / 32.2 C)
    --sw hrrr1    HRRR 1 h shortwave on the observed side (radiation error is then zero at lead 1, and the lead-24/48
                  minus 1 h difference otherwise); obs = station pyranometer (fewer stations, maintenance varies)

Outputs: figures/street_ta/decision_calibration_utci_<exposure>_w<wind>_sw<sw>[_lead<L>]<tag>.json and
utci_station_inputs_<same>.json (input diagnostics: stations kept, mean observed minus forecast per input).

Usage (cluster CPU job, env with torch, solweig_gpu, scikit-learn, pyproj, pandas):
    python scripts/utci_station_calibration.py --aci --aci-widen
    python scripts/utci_station_calibration.py --wind hrrr --lead 24 --aci --aci-widen --draws 400 --boot 500
    HOME=<copy with 2021-2023> python scripts/utci_station_calibration.py --years 2021 2022 2023 --protocols P4 --aci --aci-widen
      (needs la_met_obs.py madis and hrrr --years 2021 2023 --hours all, and --fxx 24 for --lead 24)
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
import pandas as pd

_sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_calibration as dc  # noqa: E402
import la_met_analysis as lma  # noqa: E402
import la_utci_climatology as clim  # noqa: E402
import street_ta_structure as sta  # noqa: E402

UTCI_THRESH = (32.0, 38.0)  # strong / very strong heat stress
OPT = {"exposure": "sun", "wind": "obs", "sw": "hrrr1", "index": "utci"}
WBGT_THRESH = (28.0, 32.2)  # high risk in common sports guidance / US military black flag (90 F)
DIAG: dict = {}


def es(x):
    return 6.112 * np.exp(17.62 * x / (243.12 + x))


def erbs(ghi, cz, i0):
    """Direct (on the horizontal) and diffuse from global radiation, Erbs et al. (1982) diffuse fraction."""
    kt = np.where(cz > 0.05, np.clip(ghi / np.maximum(i0 * cz, 1.0), 0, 1), 0.0)
    kd = np.where(kt <= 0.22, 1 - 0.09 * kt,
                  np.where(kt <= 0.80, 0.9511 - 0.1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3 + 12.336 * kt ** 4,
                           0.165))
    dif = kd * ghi
    return ghi - dif, dif


def utci_cube(ta, rh, ws, sw, lat, lon, times_utc, shade):
    """UTCI for cubes shaped stations x (days*24); times_utc: DatetimeIndex of the flattened time axis."""
    elev, cz, i0 = clim.sun_position(times_utc, lat[:, None], lon[:, None])
    i0 = np.broadcast_to(i0, cz.shape)
    sw = np.where(cz <= 0.0, 0.0, np.clip(sw, 0, None))  # night: zero even where a pyranometer did not report
    dirh, dif = erbs(sw, cz, i0)
    kt = np.where(cz > 0.1, np.clip(sw / np.maximum(i0 * cz, 1), 0, 1), np.nan)
    clf = pd.DataFrame(np.clip(1 - kt / 0.75, 0, 1)).ffill(axis=1).bfill(axis=1).fillna(0.2).values
    ea = es(ta) * rh / 100.0
    tm = clim.tmrt(ta, ea, dirh, dif, elev, cz, i0, shade, clf=clf)
    if OPT["index"] == "wbgt":  # outdoor WBGT as in la_utci_climatology.wbgt (Stull wet bulb, globe from Tmrt)
        return clim.wbgt(ta, rh, tm, np.clip(ws, 0.5, 17.0)), tm
    out = clim.utci(ta.ravel(), rh.ravel(), tm.ravel(), np.clip(ws, 0.5, 17.0).ravel()).reshape(ta.shape)
    return out, tm


def hrrr_cubes(C, folder):
    """HRRR dewpoint, 10 m wind speed and shortwave at the stations, cubes stations x days x 24 (local)."""
    from scipy.interpolate import RegularGridInterpolator

    names2, (gy, gx), pts, _ = sta.hrrr_at(C["st"])
    assert list(names2) == list(C["names"]), "station order differs from build()"
    S, ND = C["obs"].shape[:2]
    out = {k: np.full((S, ND, 24), np.nan, np.float32) for k in ("td", "ws", "sw")}
    miss = 0
    for j, d in enumerate(C["days"]):
        for h in range(24):
            t = datetime(d.year, d.month, d.day, h) + timedelta(hours=7)
            p = sta.RAW / folder / f"{t:%Y%m%d%H}.npz"
            if not p.exists():
                miss += 1
                continue
            f = np.load(p)
            I = lambda a: RegularGridInterpolator((gy, gx), a)(pts)  # noqa: E731
            out["td"][:, j, h] = I(f["d2m"]) - 273.15
            out["ws"][:, j, h] = np.hypot(I(f["u10"]), I(f["v10"]))
            out["sw"][:, j, h] = I(f["sw"])
    print(f"[utci] {folder}: {miss} of {ND * 24} local hours without a file", flush=True)
    return out


def obs_cubes(C):
    """Station dewpoint/RH, wind and pyranometer shortwave from la_met_obs.py's met_obs.csv (MADIS QC flags)."""
    d, _ = lma.load()
    si = {s: k for k, s in enumerate(C["names"])}
    di = {x: k for k, x in enumerate(C["days"])}
    d = d[d.station.isin(si)].copy()
    loc = (d.time - pd.Timedelta(hours=7)).dt.tz_localize(None)
    d["j"] = [di.get(x, -1) for x in loc.dt.date]
    d["h"] = loc.dt.hour.values
    d = d[d.j >= 0]
    d.loc[~d.sw_dd.fillna("").isin(lma.GOOD) | (d.sw < 0) | (d.sw > 1400), "sw"] = np.nan
    S, ND = C["obs"].shape[:2]
    out = {}
    s_idx = d.station.map(si).values
    for k, c in (("td", "td_c"), ("rh", "rh"), ("ws", "wind"), ("sw", "sw")):
        cube = np.full((S, ND, 24), np.nan, np.float32)
        cube[s_idx, d.j.values, d.h.values] = d[c].values
        out[k] = cube
    return out


def build_utci():
    C = _orig_build()
    S, ND = C["obs"].shape[:2]
    ta_o, ta_f = C["obs"].astype(np.float64), C["hr"].astype(np.float64)
    O = obs_cubes(C)
    H1 = hrrr_cubes(C, "hrrr_met")
    HL = H1 if dc.LEAD == 1 else hrrr_cubes(C, f"hrrr_met_f{dc.LEAD:02d}")
    rh_o = np.where(np.isfinite(O["td"]), 100 * es(np.minimum(O["td"], ta_o)) / es(ta_o), O["rh"])
    rh_o = np.clip(rh_o, 1, 100)
    rh_f = np.clip(100 * es(np.minimum(HL["td"], ta_f)) / es(ta_f), 1, 100)
    ws_o = O["ws"] if OPT["wind"] == "obs" else H1["ws"]
    sw_o = O["sw"] if OPT["sw"] == "obs" else H1["sw"]
    lat = np.array([C["st"][s]["lat"] for s in C["names"]])
    lon = np.array([C["st"][s]["lon"] for s in C["names"]])
    t_utc = pd.DatetimeIndex([datetime(d.year, d.month, d.day, h) + timedelta(hours=7) for d in C["days"]
                              for h in range(24)])
    shade = OPT["exposure"] == "shade"
    flat = lambda a: np.asarray(a, np.float64).reshape(S, ND * 24)  # noqa: E731
    u_o, tm_o = utci_cube(flat(ta_o), flat(rh_o), flat(ws_o), flat(sw_o), lat, lon, t_utc, shade)
    u_f, tm_f = utci_cube(flat(ta_f), flat(rh_f), flat(HL["ws"]), flat(HL["sw"]), lat, lon, t_utc, shade)
    u_o, u_f = u_o.reshape(S, ND, 24).astype(np.float32), u_f.reshape(S, ND, 24).astype(np.float32)
    tm_o, tm_f = tm_o.reshape(S, ND, 24), tm_f.reshape(S, ND, 24)

    def mean_by_hour(a):
        return [round(float(x), 2) if np.isfinite(x) else None for x in np.nanmean(a, axis=(0, 1))]

    full_ta = np.all(np.isfinite(ta_o), axis=-1)
    full_u = np.all(np.isfinite(u_o), axis=-1)
    DIAG.update({
        "options": dict(OPT, lead=dc.LEAD), "utci_thresholds": UTCI_THRESH,
        "complete_station_days_ta": int(full_ta.sum()), "complete_station_days_utci": int(full_u.sum()),
        "stations_with_20_complete_days_ta": int((full_ta.sum(1) >= 20).sum()),
        "stations_with_20_complete_days_utci": int((full_u.sum(1) >= 20).sum()),
        "obs_minus_forecast_by_local_hour": {
            "ta": mean_by_hour(ta_o - ta_f), "rh": mean_by_hour(rh_o - rh_f), "wind": mean_by_hour(ws_o - HL["ws"]),
            "sw": mean_by_hour(sw_o - HL["sw"]), "tmrt": mean_by_hour(tm_o - tm_f), "utci": mean_by_hour(u_o - u_f)},
        "mean_by_local_hour": {"utci_obs": mean_by_hour(u_o), "utci_forecast": mean_by_hour(u_f),
                               "tmrt_obs": mean_by_hour(tm_o), "wind_obs": mean_by_hour(ws_o),
                               "wind_forecast": mean_by_hour(HL["ws"])},
        "share_of_hours_above": {f"{t:g}": round(float(np.nanmean(u_o[np.isfinite(u_o)] > t)), 4) for t in UTCI_THRESH},
    })
    print("[utci] " + json.dumps({k: DIAG[k] for k in ("complete_station_days_ta", "complete_station_days_utci",
                                                        "stations_with_20_complete_days_utci", "share_of_hours_above")}),
          flush=True)
    C["obs"], C["hr"] = u_o, u_f
    return C


_orig_build = dc.build
_orig_offsets_model = dc.offsets_model
CLIP = {"predictions": 0, "clipped": 0}


class _ClippedOffsets:
    """Station offsets predicted from the surroundings, kept within the range of the fitted stations' offsets.
    Without it the ridge model extrapolated one coastal station to a -130 K UTCI
    offset at 07 h in one fold at lead 24 h, which only method A (hour pools) picked up. Air-temperature runs are
    not affected (decision_calibration.py unchanged)."""

    def __init__(self, mdl, lo, hi):
        self.mdl, self.lo, self.hi = mdl, lo, hi

    def predict(self, X):
        p = self.mdl.predict(X)
        CLIP["predictions"] += int(p.size)
        CLIP["clipped"] += int(((p < self.lo) | (p > self.hi)).sum())
        return np.clip(p, self.lo, self.hi)


def offsets_model_clipped(F_fit, M_fit):
    ok = np.isfinite(M_fit)
    return _ClippedOffsets(_orig_offsets_model(F_fit, M_fit), float(M_fit[ok].min()), float(M_fit[ok].max()))


def main() -> None:
    global UTCI_THRESH
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--exposure", choices=("sun", "shade"), default="sun")
    ap.add_argument("--wind", choices=("obs", "hrrr"), default="obs")
    ap.add_argument("--sw", choices=("hrrr1", "obs"), default="hrrr1")
    ap.add_argument("--tag", default="")
    ap.add_argument("--lead", type=int, default=1)
    ap.add_argument("--index", choices=("utci", "wbgt"), default="utci", help="heat-stress index (default UTCI)")
    ap.add_argument("--thresh", type=float, nargs=2, default=None,
                    help="the two thresholds (default UTCI 32 38, WBGT 28 32.2)")
    a, rest = ap.parse_known_args()
    if any(x in rest for x in ("--stress2020", "--replot")):
        raise SystemExit("--stress2020 and --replot are not available in UTCI mode")
    default = UTCI_THRESH if a.index == "utci" else WBGT_THRESH
    UTCI_THRESH = tuple(a.thresh) if a.thresh else default
    OPT.update(exposure=a.exposure, wind=a.wind, sw=a.sw, index=a.index)
    tag = f"_{a.index}_{a.exposure}_w{a.wind}_sw{a.sw}" + (f"_lead{a.lead}" if a.lead != 1 else "")
    tag += ("" if UTCI_THRESH == default else f"_t{UTCI_THRESH[0]:g}-{UTCI_THRESH[1]:g}") + a.tag
    dc.THRESH = UTCI_THRESH
    dc.build = build_utci
    dc.offsets_model = offsets_model_clipped
    dc.figure = lambda *x, **k: None  # its panel titles are for air temperature; UTCI figures come from the JSONs
    _sys.argv = [_sys.argv[0], *rest, "--lead", str(a.lead), "--tag", tag]
    dc.main()
    DIAG["offset_predictions_clipped"] = dict(CLIP)
    print(f"[utci] offset predictions clipped: {CLIP}", flush=True)
    (sta.OUT / f"utci_station_inputs{tag}.json").write_text(json.dumps(DIAG, indent=1))
    rep = sta.OUT / f"decision_calibration{tag}.json"
    r = json.loads(rep.read_text())
    r["utci_thresholds"] = UTCI_THRESH
    r["note"] = (f"{a.index.upper()} mode: D2 = hours > {UTCI_THRESH[0]:g} C, D2_35 = hours > {UTCI_THRESH[1]:g} C, E32/E35 = 4 h or more "
                 f"above {UTCI_THRESH[0]:g}/{UTCI_THRESH[1]:g} C")
    rep.write_text(json.dumps(r, indent=1))
    print(f"[utci] wrote {rep.name}", flush=True)


if __name__ == "__main__":
    main()
