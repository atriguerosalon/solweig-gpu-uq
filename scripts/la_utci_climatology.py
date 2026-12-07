"""Twenty summers of heat stress at Los Angeles stations, in sun and in shade, and what drives it over a summer.

"Dumb questions" first: how often is it strongly hot to be outside in LA in summer, where, at what time of day,
in sun and in shade? And: over a whole summer, which input (air temperature, humidity, wind, radiation) drives the
variation of UTCI? (The Sobol analysis asked a different question: which input's *forecast error* matters on one
day.)

Data, all public:
  - NOAA Integrated Surface Database (global-hourly, AWS mirror): hourly air temperature, dewpoint and 10 m wind at
    ten airport stations, coast to valley, Jun-Sep 2006-2025 (two from 2009). METAR reports; the one nearest each
    full hour (within 30 min) is kept; quality codes 1, 5, 9 accepted for values, flagged values dropped.
  - ERA5 hourly direct and diffuse shortwave at each station (via the Open-Meteo archive API; hour-mean values,
    averaged to the full hour). ERA5 is ~25 km, so cloud (marine layer) timing is smoothed.

Mean radiant temperature for a standing person, six-directional (Thorsson et al. 2007, as in SOLWEIG):
  Sstr = a_k (0.06 K_down + 0.06 K_up + 0.88 K_side + f_p I_beam) + a_l (0.06 L_down + 0.06 L_up + 0.88 L_side)
  a_k = 0.70, a_l = 0.97, f_p the projected-area factor of a standing person (Fanger), sides half sky half ground.
  Sun: open sunlit pavement (albedo 0.15, emissivity 0.95, surface temperature Ta + 0.025 K/(W/m2) x K_down).
  Shade: no beam on the person or the ground below, ground at Ta, half the sky blocked by a canopy/wall at Ta.
  Sky longwave: clear-sky emissivity (Prata 1996) raised by cloud via the clearness index (Crawford & Duchon 1999).
These are simplified brackets for "open sun" and "deep shade", not SOLWEIG; they are checked against SOLWEIG's
sunlit and shaded pixels at Exposition Park on 30 July 2019 (--check).
UTCI: SOLWEIG-GPU's own function, wind at 10 m floored at 0.5 m/s. WBGT (outdoor, ISO 7243) alongside: psychrometric wet
bulb (Stull 2011) for the natural wet bulb, globe temperature from Tmrt (ISO 7726); thresholds 28 C (high risk in common
sports guidance) and 32.2 C (90 F, the US military black flag).

Outputs: figures/street_ta/la_utci_climatology.json and .png
Usage:
    python scripts/la_utci_climatology.py --fetch        (download ISD + ERA5 into ~/street_ta/clim)
    python scripts/la_utci_climatology.py                (analyse; env with torch + solweig-gpu, pandas, matplotlib)
    python scripts/la_utci_climatology.py --check        (Tmrt model vs SOLWEIG at Exposition Park)
"""

from __future__ import annotations

import sys as _sys

if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)

import argparse
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "street_ta"
RAW = Path.home() / "street_ta" / "clim"
YEARS = range(2006, 2026)
STATIONS = {  # ISD id: (short name, group)
    "72288593197": ("Santa Monica", "coast"),
    "72295023174": ("LAX", "coast"),
    "72297023129": ("Long Beach", "coast"),
    "72287493134": ("Downtown USC", "central"),
    "72295603167": ("Hawthorne", "central"),
    "74704303165": ("El Monte", "inland"),
    "72297603166": ("Fullerton", "inland"),
    "72288023152": ("Burbank", "valley"),
    "72288623130": ("Van Nuys", "valley"),
    "74505753130": ("Whitman (Pacoima)", "valley"),
}
ISD = "https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/{sid}.csv"
OM = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={a}&end_date={b}"
      "&hourly=shortwave_radiation,direct_radiation,diffuse_radiation&models=era5&timezone=UTC")
SIGMA = 5.67e-8


# ------------------------------------------------------------------------------------------------ data

def get(url, tries=4):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}),
                                          timeout=180).read()
        except Exception as e:
            if k == tries - 1:
                raise
            time.sleep(10 * (k + 1))


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    meta = {}
    for sid in STATIONS:
        for y in YEARS:
            p = RAW / f"isd_{sid}_{y}.csv"
            if p.exists():
                continue
            try:
                p.write_bytes(get(ISD.format(y=y, sid=sid)))
            except Exception as e:
                print(f"[isd] {sid} {y} missing: {repr(e)[:80]}", flush=True)
        first = next(iter(sorted(RAW.glob(f"isd_{sid}_*.csv"))), None)
        if first is None:
            continue
        h = pd.read_csv(first, nrows=1, usecols=["LATITUDE", "LONGITUDE", "ELEVATION", "NAME"])
        meta[sid] = {"lat": float(h.LATITUDE[0]), "lon": float(h.LONGITUDE[0]), "elev": float(h.ELEVATION[0]),
                     "name_isd": str(h.NAME[0])}
        p = RAW / f"era5_{sid}.json"
        if not p.exists():
            p.write_bytes(get(OM.format(lat=meta[sid]["lat"], lon=meta[sid]["lon"], a=f"{YEARS[0]}-06-01",
                                        b=f"{YEARS[-1]}-09-30")))
            time.sleep(2)
        print(f"[fetch] {sid} {STATIONS[sid][0]} ok", flush=True)
    (RAW / "meta.json").write_text(json.dumps(meta, indent=1))


def _val(s, scale=10.0, missing=9999):
    """ISD 'value,quality' -> float; drops missing and flagged (quality not in 0,1,4,5,9)."""
    v = s.str.split(",", expand=True)
    x = pd.to_numeric(v[0], errors="coerce")
    q = v[1].astype(str)
    x[(x.abs() >= missing) | ~q.isin(["0", "1", "4", "5", "9"])] = np.nan
    return x / scale


def load_station(sid) -> pd.DataFrame:
    parts = []
    for p in sorted(RAW.glob(f"isd_{sid}_*.csv")):
        d = pd.read_csv(p, usecols=["DATE", "REPORT_TYPE", "TMP", "DEW", "WND"], dtype=str)
        d = d[d.REPORT_TYPE.str.strip().isin(["FM-15", "FM-16", "FM-12"]) & d.TMP.notna() & d.WND.notna()]
        d = d[d.DATE.str[5:7].isin(["06", "07", "08", "09"])]
        if d.empty:
            continue
        t = pd.to_datetime(d.DATE, utc=True)
        d = d.assign(t=t, ta=_val(d.TMP), td=_val(d.DEW),
                     ws=_val(d.WND.str.split(",", expand=True)[3] + "," + d.WND.str.split(",", expand=True)[4],
                             missing=999.9))
        d = d[(d.t.dt.month >= 6) & (d.t.dt.month <= 9)]
        hr = d.t.dt.round("h")
        d = d.assign(hour=hr, off=(d.t - hr).abs())
        d = d.sort_values("off").drop_duplicates("hour").drop(columns=["off"])
        parts.append(d[["hour", "ta", "td", "ws"]])
    df = pd.concat(parts).set_index("hour").sort_index()
    df = df[(df.ta > -10) & (df.ta < 55)]
    df.loc[(df.td > df.ta) | (df.td < -40), "td"] = np.nan
    return df


def load_era5(sid) -> pd.DataFrame:
    j = json.loads((RAW / f"era5_{sid}.json").read_text())["hourly"]
    e = pd.DataFrame({k: j[k] for k in ("shortwave_radiation", "direct_radiation", "diffuse_radiation")},
                     index=pd.to_datetime(j["time"], utc=True))
    e.columns = ["ghi", "dirh", "dif"]
    # Open-Meteo radiation = mean over the preceding hour; the value at the full hour = mean of the two intervals
    return (e + e.shift(-1)) / 2


# ------------------------------------------------------------------------------------------------ physics

def sun_position(t: pd.DatetimeIndex, lat, lon):
    """Solar elevation and cos(zenith) (NOAA approximation, ~0.1 deg)."""
    doy = t.dayofyear.values
    hour = t.hour.values + t.minute.values / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    tst = hour * 60 + eqt + 4 * lon
    ha = np.radians(tst / 4 - 180)
    la = np.radians(lat)
    cz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    elev = np.degrees(np.arcsin(np.clip(cz, -1, 1)))
    i0 = 1361 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365))
    return elev, np.clip(cz, 0, 1), i0


def rh_from(ta, td):
    es = lambda x: 6.112 * np.exp(17.62 * x / (243.12 + x))  # noqa: E731
    return np.clip(100 * es(td) / es(ta), 1, 100), es(td)


def tmrt(ta, ea_hpa, dirh, dif, elev, cz, i0, shade: bool, clf=None):
    """Six-directional Tmrt (see module docstring). ta in C, ea in hPa, radiation in W/m2. clf: cloud fraction given
    by the caller (any array shape broadcasting with ta); default: from the clearness index along a 1-D time series."""
    TK = ta + 273.15
    ghi = dirh + dif
    # sky longwave: Prata clear-sky emissivity, cloud from the clearness index (Crawford & Duchon)
    w = 46.5 * ea_hpa / TK
    eps_clr = 1 - (1 + w) * np.exp(-np.sqrt(1.2 + 3 * w))
    if clf is None:
        kt = np.where(cz > 0.1, np.clip(ghi / np.maximum(i0 * cz, 1), 0, 1), np.nan)
        clf = np.clip(1 - kt / 0.75, 0, 1)
        clf = pd.Series(clf).ffill().bfill().fillna(0.2).values  # night: carry the last daytime cloudiness
    eps_sky = clf + (1 - clf) * eps_clr
    Ldown = eps_sky * SIGMA * TK ** 4
    beam_n = np.where(cz > 0.05, dirh / np.maximum(cz, 0.05), 0.0)
    a_k, a_l, alb, eg = 0.70, 0.97, 0.15, 0.95
    if shade:
        Tg = TK
        Kd = 0.5 * dif  # half the sky blocked by the canopy/wall
        Ku = alb * 0.5 * dif
        Lsky = 0.5 * Ldown + 0.5 * eg * SIGMA * TK ** 4  # blocked half radiates at Ta
        beam = 0.0
    else:
        Tg = TK + 0.025 * ghi
        Kd = ghi
        Ku = alb * ghi
        Lsky = Ldown
        beta = np.clip(elev, 0, 90)
        fp = 0.308 * np.cos(np.radians(beta * (0.998 - beta ** 2 / 50000)))
        beam = fp * beam_n
    Lu = eg * SIGMA * Tg ** 4 + (1 - eg) * Lsky
    # vertical surface: half sky (diffuse only; the beam is counted separately via f_p), half ground
    Kside = 0.5 * (Kd if shade else dif) + 0.5 * Ku
    Lside = 0.5 * Lsky + 0.5 * Lu
    S = a_k * (0.06 * Kd + 0.06 * Ku + 0.88 * Kside + beam) + a_l * (0.06 * Lsky + 0.06 * Lu + 0.88 * Lside)
    return (S / (a_l * SIGMA)) ** 0.25 - 273.15


def utci(ta, rh, tm, ws):
    import torch
    from solweig_gpu.calculate_utci import utci_calculator

    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))  # noqa: E731
    out = np.full(len(ta), np.nan, dtype=np.float32)
    ok = np.isfinite(ta) & np.isfinite(rh) & np.isfinite(tm) & np.isfinite(ws)
    out[ok] = utci_calculator(t(ta[ok]), t(rh[ok]), t(tm[ok]), torch.clamp(t(ws[ok]), min=0.5)).numpy()
    return out


def wet_bulb_stull(ta, rh):
    """Psychrometric wet-bulb temperature (Stull 2011, J. Appl. Meteorol. Climatol. 50:2267), C."""
    return (ta * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(ta + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def globe_from_tmrt(ta, tm, ws, d=0.15, eps=0.95):
    """Black-globe temperature that gives this Tmrt (ISO 7726 forced convection, 150 mm globe), by bisection."""
    v = np.maximum(ws, 0.5) ** 0.6
    lo, hi = np.minimum(ta, tm) - 5, np.maximum(ta, tm) + 5
    for _ in range(40):
        g = (lo + hi) / 2
        f = ((g + 273.15) ** 4 + 1.1e8 * v / (eps * d ** 0.4) * (g - ta)) ** 0.25 - 273.15 - tm
        hi = np.where(f > 0, g, hi)
        lo = np.where(f > 0, lo, g)
    return (lo + hi) / 2


def wbgt(ta, rh, tm, ws):
    """Outdoor WBGT = 0.7 Tnwb + 0.2 Tg + 0.1 Ta (ISO 7243), with the natural wet bulb approximated by the
    psychrometric one (no radiation or wind correction: low by about 0.5-2 K in full sun) and the globe from Tmrt."""
    return 0.7 * wet_bulb_stull(ta, rh) + 0.2 * globe_from_tmrt(ta, tm, ws) + 0.1 * ta


# ------------------------------------------------------------------------------------------------ analysis

def first_order(u, x, bins=20):
    ok = np.isfinite(u) & np.isfinite(x)
    u, x = u[ok], x[ok]
    q = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    k = np.clip(np.digitize(x, q[1:-1]), 0, len(q) - 2)
    m = pd.Series(u).groupby(k).transform("mean").values
    return float(np.var(m) / np.var(u))


def build(sid, meta):
    d = load_station(sid).join(load_era5(sid), how="inner")
    lat, lon = meta[sid]["lat"], meta[sid]["lon"]
    elev, cz, i0 = sun_position(d.index, lat, lon)
    rh, ea = rh_from(d.ta.values, d.td.values)
    d = d.assign(rh=rh, ea=ea, elev=elev)
    for shade in (False, True):
        tm = tmrt(d.ta.values, ea, d.dirh.values, d.dif.values, elev, cz, i0, shade)
        d[f"tmrt_{'shade' if shade else 'sun'}"] = tm
        d[f"utci_{'shade' if shade else 'sun'}"] = utci(d.ta.values, rh, tm, d.ws.values)
        d[f"wbgt_{'shade' if shade else 'sun'}"] = wbgt(d.ta.values, rh, tm, d.ws.values)
    d["local"] = d.index.tz_convert("America/Los_Angeles")
    return d.dropna(subset=["ta", "utci_sun"])


def analyse():
    meta = json.loads((RAW / "meta.json").read_text())
    rep = {"stations": {}, "notes": "UTCI categories: 32 strong, 38 very strong, 46 extreme heat stress."}
    frames = {}
    for sid in STATIONS:
        if sid not in meta:
            continue
        d = build(sid, meta)
        frames[sid] = d
        name, group = STATIONS[sid]
        lh = d.local.dt.hour
        r = {"group": group, "years": [int(d.index.year.min()), int(d.index.year.max())], "n_hours": int(len(d))}
        for case in ("sun", "shade"):
            u = d[f"utci_{case}"]
            day = d.local.dt.date
            h32 = (u >= 32).groupby(day).sum()
            h38 = (u >= 38).groupby(day).sum()
            r[case] = {
                "pct_afternoons_15h_ge32": round(100 * float((u[lh == 15] >= 32).mean()), 1),
                "pct_afternoons_15h_ge38": round(100 * float((u[lh == 15] >= 38).mean()), 1),
                "pct_afternoons_15h_ge46": round(100 * float((u[lh == 15] >= 46).mean()), 2),
                "pct_days_4h_ge32": round(100 * float((h32 >= 4).mean()), 1),
                "mean_hours_per_day_ge32": round(float(h32.mean()), 2),
                "mean_hours_per_day_ge38": round(float(h38.mean()), 2),
                "by_month_pct_15h_ge32": {int(m): round(100 * float((u[(lh == 15) & (d.local.dt.month == m)] >= 32)
                                                                     .mean()), 1) for m in (6, 7, 8, 9)},
                "late_july_pct_15h_ge32": round(100 * float((u[(lh == 15) & (d.local.dt.month == 7)
                                                                 & (d.local.dt.day >= 14)] >= 32).mean()), 1),
                "max_utci": round(float(u.max()), 1),
            }
            wb = d[f"wbgt_{case}"]
            r[case]["wbgt_pct_afternoons_15h_ge28"] = round(100 * float((wb[lh == 15] >= 28).mean()), 1)
            r[case]["wbgt_pct_afternoons_15h_ge32p2"] = round(100 * float((wb[lh == 15] >= 32.2).mean()), 2)
            r[case]["wbgt_late_july_pct_15h_ge28"] = round(100 * float((wb[(lh == 15) & (d.local.dt.month == 7)
                                                                           & (d.local.dt.day >= 14)] >= 28).mean()), 1)
            r[case]["wbgt_max"] = round(float(wb.max()), 1)
        # what drives UTCI over the summer, at 15:00 and at 04:00 local
        for hh in (15, 4):
            s = d[lh == hh].dropna(subset=["ta", "ea", "ws", "ghi", "utci_sun"])
            if len(s) < 200:
                r[f"drivers_{hh:02d}h_sun"] = None
                continue
            u = s.utci_sun.values
            fo = {k: round(first_order(u, s[c].values), 2) for k, c in
                  (("air_temperature", "ta"), ("humidity_ea", "ea"), ("wind", "ws"), ("global_radiation", "ghi"))}
            # freeze one input at its median at that hour, recompute UTCI (sun): share of variance it carries
            frz = {}
            for k, c in (("air_temperature", "ta"), ("humidity_ea", "ea"), ("wind", "ws"), ("global_radiation", "ghi")):
                ta = s.ta.values.copy()
                ea = s.ea.values.copy()
                ws = s.ws.values.copy()
                dirh, dif = s.dirh.values.copy(), s.dif.values.copy()
                if c == "ta":
                    ta[:] = np.nanmedian(ta)
                elif c == "ea":
                    ea[:] = np.nanmedian(ea)
                elif c == "ws":
                    ws[:] = np.nanmedian(ws)
                else:
                    dirh[:], dif[:] = np.nanmedian(dirh), np.nanmedian(dif)
                es = 6.112 * np.exp(17.62 * ta / (243.12 + ta))
                rh = np.clip(100 * ea / es, 1, 100)
                el, cz, i0 = sun_position(s.index, meta[sid]["lat"], meta[sid]["lon"])
                tm = tmrt(ta, ea, dirh, dif, el, cz, i0, False)
                u2 = utci(ta, rh, tm, ws)
                frz[k] = round(float(1 - np.nanvar(u2) / np.nanvar(u)), 2)
            r[f"drivers_{hh:02d}h_sun"] = {"utci_sd": round(float(np.nanstd(u)), 2), "first_order": fo,
                                           "variance_removed_when_frozen": frz}
        rep["stations"][name] = r
        print(name, json.dumps({k: r.get(k) for k in ("sun", "shade", "drivers_15h_sun", "drivers_04h_sun")}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "la_utci_climatology.json").write_text(json.dumps(rep, indent=1))
    figure(rep, frames)


def figure(rep, frames):
    import matplotlib.pyplot as plt

    names = list(rep["stations"])
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    x = np.arange(len(names))
    for k, (case, c) in enumerate((("sun", "#c2410c"), ("shade", "#0f766e"))):
        ax[0].bar(x + (k - 0.5) * 0.4, [rep["stations"][n][case]["pct_afternoons_15h_ge32"] for n in names], 0.4,
                  color=c, label=f"{case}: UTCI >= 32 C")
        ax[0].bar(x + (k - 0.5) * 0.4, [rep["stations"][n][case]["pct_afternoons_15h_ge38"] for n in names], 0.4,
                  color="k", alpha=0.35)
    ax[0].set_xticks(x, names, rotation=55, ha="right", fontsize=8)
    ax[0].set_ylabel("% of summer afternoons (15:00)")
    ax[0].set_title("a  Strong heat stress at 15:00 (dark: >= 38 C)", loc="left", fontsize=10)
    ax[0].legend(fontsize=8)
    for n, sid in zip(names, [s for s in STATIONS if STATIONS[s][0] in names]):
        d = frames[sid]
        prof = d.groupby(d.local.dt.hour).utci_sun.mean()
        ax[1].plot(prof.index, prof.values, label=n, lw=1.2)
    ax[1].set_xlabel("local hour"); ax[1].set_ylabel("mean UTCI in sun (C)")
    ax[1].set_title("b  Mean summer day, in sun", loc="left", fontsize=10); ax[1].legend(fontsize=6, ncol=2)
    keys = ["air_temperature", "humidity_ea", "wind", "global_radiation"]
    for j, kk in enumerate(keys):
        v = [rep["stations"][n]["drivers_15h_sun"]["first_order"][kk] for n in names
             if rep["stations"][n]["drivers_15h_sun"]]
        ax[2].scatter(np.full(len(v), j) + np.linspace(-0.25, 0.25, len(v)), v, s=14)
    ax[2].set_xticks(range(4), ["air temp.", "humidity", "wind", "radiation"])
    ax[2].set_ylabel("first-order share of variance")
    ax[2].set_title("c  What drives 15:00 UTCI (sun) over 20 summers", loc="left", fontsize=10)
    ax[2].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(OUT / "la_utci_climatology.png", dpi=150)


def check():
    """Tmrt brackets vs SOLWEIG's sunlit/shaded pixels at Exposition Park, 30 July 2019 (met file radiation, split
    into beam and diffuse with the Erbs model)."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from solweig_sens.analysis import read_stack
    from osgeo import gdal

    met = np.loadtxt(ROOT / "data/la/met_expo_20190730.txt", skiprows=1)
    t = pd.date_range("2019-07-30 07:00", periods=24, freq="h", tz="UTC")  # met hours are local PDT -> UTC +7
    ta, rh, ghi = met[:, 11], met[:, 10], met[:, 14]
    es = 6.112 * np.exp(17.62 * ta / (243.12 + ta))
    ea = rh / 100 * es
    elev, cz, i0 = sun_position(t, 34.014, -118.288)
    kt = np.where(cz > 0.05, np.clip(ghi / np.maximum(i0 * cz, 1), 0, 1), 0)
    fd = np.where(kt <= 0.22, 1 - 0.09 * kt, np.where(kt <= 0.8, 0.9511 - 0.1604 * kt + 4.388 * kt ** 2
                                                       - 16.638 * kt ** 3 + 12.336 * kt ** 4, 0.165))
    dif = ghi * fd
    dirh = ghi - dif
    sun = tmrt(ta, ea, dirh, dif, elev, cz, i0, False)
    shd = tmrt(ta, ea, dirh, dif, elev, cz, i0, True)
    tm = read_stack(Path.home() / "case_study/expo/days/ours/base", "TMRT")
    lc = gdal.Open(str(ROOT / "data/la/expo_park/Landcover.tif")).ReadAsArray()[: tm.shape[1], : tm.shape[2]]
    out = (lc != 2) & np.isfinite(tm).all(axis=0)
    print("hour  Ta   GHI | model sun  SOLWEIG p95 p75 | model shade  SOLWEIG p5 p25")
    for h in range(6, 21):
        p = np.percentile(tm[h][out], [5, 25, 75, 95])
        print(f"{h:02d}  {ta[h]:4.1f} {ghi[h]:4.0f} | {sun[h]:5.1f}  {p[3]:5.1f} {p[2]:5.1f} | {shd[h]:5.1f}  "
              f"{p[0]:5.1f} {p[1]:5.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.fetch:
        fetch()
    elif a.check:
        check()
    else:
        analyse()


if __name__ == "__main__":
    main()
