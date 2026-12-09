"""Is Los Angeles a special case? Air-temperature uniformity on the hottest days in other US cities.

heatwave_uniformity.py found that in LA the afternoon spread across stations is no smaller on the hottest days (the
coast stays ~7 K cooler), that HRRR resolves most of it, that ~1.3 K remains below its 3 km grid by day, and that hot
nights are less uniform. Here the same measures for three other cities, with the same data and quality control:
    Phoenix    flat desert, inland (Middel's measurements)
    Austin     inland, humid subtropical (SOLWEIG-GPU's home)
    San Diego  coastal with a marine layer, like LA
At local 15:00 and 04:00, Jun-Sep 2021-2023: spread of observed air temperature across stations (SD, 10-90% range),
of HRRR (1 h forecast) at the stations, and below the grid (station minus HRRR, height-corrected by day as in
street_ta_structure.py, minus its mean over the city at that time); mean abs difference of station pairs under 1 km;
hottest 10% of days (HRRR 15:00 city mean) vs the rest. Citizen stations (APRSWXNET) are left out of the measures.

Raw data in ~/city_ta (not in git). Output: figures/street_ta/city_uniformity.json
Usage:
    python scripts/city_uniformity.py madis --threads 4      (env with scipy)
    python scripts/city_uniformity.py hrrr --threads 6       (env with herbie-data, eccodes)
    python scripts/city_uniformity.py analyse                (env with scipy, pyproj, matplotlib)
"""

from __future__ import annotations

import sys as _sys

if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)

import argparse
import csv
import gzip
import io
import json
import shutil
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
from pathlib import Path

import numpy as np

_sys.path.insert(0, str(Path(__file__).resolve().parent))
import street_ta_structure as S  # noqa: E402

RAW = Path.home() / "city_ta"
CITIES = {  # box (lat), (lon), UTC hours of local 15:00 and 04:00 in summer, UTC offset
    "Phoenix": {"lat": (33.25, 33.75), "lon": (-112.40, -111.60), "day": 22, "night": 11, "utc_off": -7},
    "Austin": {"lat": (30.10, 30.55), "lon": (-97.95, -97.55), "day": 20, "night": 9, "utc_off": -5},
    "San Diego": {"lat": (32.60, 33.05), "lon": (-117.30, -116.90), "day": 22, "night": 11, "utc_off": -7},
}
HOURS = sorted({c[k] for c in CITIES.values() for k in ("day", "night")})


def _in(c, lat, lon):
    return (lat > c["lat"][0]) & (lat < c["lat"][1]) & (lon > c["lon"][0]) & (lon < c["lon"][1])


def madis_hour(v):
    from scipy.io import netcdf_file

    url = S.MADIS.format(d=v, h=v.hour)
    for attempt in range(3):
        try:
            raw = urllib.request.urlopen(url, timeout=120).read()
            break
        except Exception as e:
            if attempt == 2:
                return repr(e)[:120]
            time.sleep(5)
    nc = netcdf_file(io.BytesIO(gzip.decompress(raw)), mmap=False)
    V = nc.variables
    lat = V["latitude"][:].astype(float)
    lon = V["longitude"][:].astype(float)
    T = V["temperature"][:].astype(float)
    tobs = V["observationTime"][:].astype(float)
    t0 = v.timestamp()
    rows = []
    for name, c in CITIES.items():
        if v.hour not in (c["day"], c["night"]):
            continue
        sel = np.where(_in(c, lat, lon) & (T > 250) & (T < 335) & (tobs >= t0) & (tobs <= t0 + 600))[0]
        if len(sel) == 0:
            continue
        sid = S._chars(V["stationId"][:][sel])
        prov = S._chars(V["dataProvider"][:][sel])
        dd = [x.decode() if isinstance(x, bytes) else str(x) for x in V["temperatureDD"][:][sel]]
        elev = V["elevation"][:].astype(float)[sel]
        best = {}
        for k, i in enumerate(sel):
            if dd[k] in ("X", "B"):
                continue
            dt = tobs[i] - t0
            if sid[k] not in best or dt < best[sid[k]][0]:
                best[sid[k]] = (dt, [name, v.strftime("%Y-%m-%dT%H"), sid[k], prov[k], f"{lat[i]:.5f}", f"{lon[i]:.5f}",
                                     f"{elev[k]:.1f}", f"{T[i] - 273.15:.2f}"])
        rows += [b[1] for b in best.values()]
    nc.close()
    return rows


def madis(args):
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "obs.csv"
    done = set()
    if path.exists():
        with open(path) as f:
            done = {r["valid"] for r in csv.DictReader(f)}
    jobs = [v for v in S.valid_times([2021, 2022, 2023], hours=tuple(HOURS)) if v.strftime("%Y-%m-%dT%H") not in done]
    print(f"[madis] {len(jobs)} hours to fetch", flush=True)
    new = not path.exists()
    with open(path, "a", newline="") as f, ThreadPoolExecutor(args.threads) as ex:
        w = csv.writer(f)
        if new:
            w.writerow(["city", "valid", "station", "provider", "lat", "lon", "elev", "t_c"])
        futs = {ex.submit(madis_hour, v): v for v in jobs}
        for k, fu in enumerate(as_completed(futs)):
            rows = fu.result()
            if isinstance(rows, str):
                w.writerow(["", futs[fu].strftime("%Y-%m-%dT%H"), "MISSING", rows, "", "", "", ""])
            else:
                w.writerows(rows)
            if k % 50 == 0:
                f.flush()
                print(f"[madis] {k + 1}/{len(jobs)}", flush=True)
    print("[madis] done", flush=True)


def crop_all(path, want):
    """Crops of one GRIB field for every city: {city: (val, lat, lon)}."""
    import eccodes

    out = {}
    with open(path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                if eccodes.codes_get(gid, "shortName") not in want:
                    continue
                ny, nx = eccodes.codes_get(gid, "Ny"), eccodes.codes_get(gid, "Nx")
                val = eccodes.codes_get_values(gid).reshape(ny, nx)
                lat = eccodes.codes_get_array(gid, "latitudes").reshape(ny, nx)
                lon = eccodes.codes_get_array(gid, "longitudes").reshape(ny, nx)
                lon = np.where(lon > 180, lon - 360, lon)
                for name, c in CITIES.items():
                    m = ((lat > c["lat"][0] - 0.1) & (lat < c["lat"][1] + 0.1) & (lon > c["lon"][0] - 0.1)
                         & (lon < c["lon"][1] + 0.1))
                    ii, jj = np.where(m)
                    sl = (slice(ii.min(), ii.max() + 1), slice(jj.min(), jj.max() + 1))
                    out[name] = (val[sl].astype(np.float32), lat[sl], lon[sl])
                return out
            finally:
                eccodes.codes_release(gid)
    raise RuntimeError(f"{want} not in {path}")


def hrrr(args):
    from herbie import Herbie

    out = RAW / "hrrr"
    out.mkdir(parents=True, exist_ok=True)
    tmp_root = RAW / "tmp"
    tmp_root.mkdir(exist_ok=True)
    if not (RAW / "grid_Phoenix.npz").exists():
        d = Path(tempfile.mkdtemp(dir=tmp_root))
        H = Herbie("2022-07-01 00:00", model="hrrr", product="sfc", fxx=0, save_dir=str(d), verbose=False)
        for name, (val, lat, lon) in crop_all(str(H.download(":HGT:surface")), ("orog", "h", "gh")).items():
            np.savez(RAW / f"grid_{name}.npz", hgt=val, lat=lat, lon=lon)
        shutil.rmtree(d, ignore_errors=True)
    jobs = [v for v in S.valid_times([2021, 2022, 2023], hours=tuple(HOURS)) if not (out / f"{v:%Y%m%d%H}.npz").exists()]
    print(f"[hrrr] {len(jobs)} times to fetch", flush=True)

    def one(v):
        d = Path(tempfile.mkdtemp(dir=tmp_root))
        try:
            H = Herbie((v - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M"), model="hrrr", product="sfc", fxx=1,
                       save_dir=str(d), verbose=False)
            crops = crop_all(str(H.download(":TMP:2 m above")), ("2t",))
            np.savez_compressed(out / f"{v:%Y%m%d%H}.npz", **{n: c[0] - 273.15 for n, c in crops.items()})
            return None
        except Exception as e:
            return repr(e)[:120]
        finally:
            shutil.rmtree(d, ignore_errors=True)

    bad = 0
    with ThreadPoolExecutor(args.threads) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one, v) for v in jobs])):
            bad += fu.result() is not None
            if k % 50 == 0:
                print(f"[hrrr] {k + 1}/{len(jobs)}, {bad} failed", flush=True)
    print(f"[hrrr] done, {bad} failed", flush=True)


def analyse(args):
    from pyproj import Proj
    from scipy.interpolate import RegularGridInterpolator

    P = Proj(proj="lcc", lat_1=38.5, lat_2=38.5, lat_0=38.5, lon_0=-97.5, R=6371229)
    obs = {}
    with open(RAW / "obs.csv") as f:
        for r in csv.DictReader(f):
            if r["station"] != "MISSING":
                obs.setdefault(r["city"], []).append(r)
    rep = {}
    for name, c in CITIES.items():
        rows = obs.get(name, [])
        st = {}
        for r in rows:
            st.setdefault(r["station"], {"p": [], "prov": r["provider"]})["p"].append(
                (float(r["lat"]), float(r["lon"]), float(r["elev"])))
        names = sorted(st)
        idx = {s: k for k, s in enumerate(names)}
        pos = np.array([np.median(np.array(st[s]["p"]), axis=0) for s in names])
        moved = np.array([np.ptp(np.array(st[s]["p"])[:, 0]) * 111e3 + np.ptp(np.array(st[s]["p"])[:, 1]) * 92e3
                          for s in names])
        cit = np.array([st[s]["prov"] == "APRSWXNET" for s in names])
        g = np.load(RAW / f"grid_{name}.npz")
        X, Y = P(g["lon"], g["lat"])
        x, y = X[0], Y[:, 0]
        sx, sy = P(pos[:, 1], pos[:, 0])
        pts = np.stack([sy, sx], axis=1)
        z_h = RegularGridInterpolator((y, x), g["hgt"], bounds_error=False, fill_value=np.nan)(pts)
        z_s = pos[:, 2]
        times = sorted({r["valid"] for r in rows})
        T = np.full((len(times), len(names)), np.nan)
        TH = np.full_like(T, np.nan)
        tix = {t: k for k, t in enumerate(times)}
        for r in rows:
            T[tix[r["valid"]], idx[r["station"]]] = float(r["t_c"])
        heat = {}
        for t in times:
            p = RAW / "hrrr" / f"{t.replace('-', '').replace('T', '')}.npz"
            if not p.exists():
                continue
            fld = np.load(p)[name]
            hr = int(t[-2:])
            lapse = -0.0065 if hr == c["day"] else 0.0
            TH[tix[t]] = RegularGridInterpolator((y, x), fld, bounds_error=False, fill_value=np.nan)(pts) + lapse * (z_s - z_h)
            if hr == c["day"]:
                heat[t[:10]] = float(np.mean(fld))
        R = T - TH
        keep = (np.abs(z_s - z_h) < 400) & (moved < 200)
        Rc, qc = S.clean(R, keep)
        Tq = np.where(np.isfinite(Rc), T, np.nan)
        Hq = np.where(np.isfinite(Rc), TH, np.nan)
        thr = np.percentile(list(heat.values()), 90)
        hot = {d for d, v in heat.items() if v >= thr}
        D = S.km(pos[:, 0][:, None], pos[:, 1][:, None], pos[:, 0][None, :], pos[:, 1][None, :])
        iu = np.triu_indices(len(names), 1)
        close = D[iu] < 1.0
        out = {"qc": qc, "stations_non_citizen": int((~cit & np.any(np.isfinite(Rc), axis=0)).sum()),
               "n_hot_days": len(hot), "hot_threshold_hrrr_15h_c": round(float(thr), 1)}
        for net, excl in (("no_citizen", cit), ("all", np.zeros_like(cit))):
          for lab, hr in (("15:00", c["day"]), ("04:00", c["night"])):
            for grp in ("hot", "other"):
                ks = []
                for t in times:
                    if int(t[-2:]) != hr:
                        continue
                    # local date of this report (night reports belong to the local date of their own morning)
                    d = t[:10]
                    if d not in heat:
                        continue
                    if (d in hot) != (grp == "hot"):
                        continue
                    ks.append(tix[t])
                so, sh, sr, rg, pairs = [], [], [], [], []
                for k in ks:
                    o = np.where(~excl, Tq[k], np.nan)
                    h = np.where(~excl, Hq[k], np.nan)
                    m = np.isfinite(o) & np.isfinite(h)
                    if m.sum() < 15:
                        continue
                    so.append(np.std(o[m])); sh.append(np.std(h[m]))
                    r = (o - h)[m]
                    sr.append(np.std(r - r.mean()))
                    rg.append(np.percentile(o[m], 90) - np.percentile(o[m], 10))
                    a, b = iu[0][close], iu[1][close]
                    okp = np.isfinite(o[a]) & np.isfinite(o[b])
                    pairs += list(np.abs(o[a] - o[b])[okp])
                if not so:
                    continue
                out[f"{net} {lab} {grp}"] = {"n_times": len(so), "obs_sd": round(float(np.median(so)), 2),
                                       "obs_p90_p10": round(float(np.median(rg)), 2),
                                       "hrrr_sd": round(float(np.median(sh)), 2),
                                       "below_grid_sd": round(float(np.median(sr)), 2),
                                       "close_pairs_mean_abs": round(float(np.mean(pairs)), 2) if pairs else None,
                                       "close_pair_reports": len(pairs)}
        rep[name] = out
        print(name, json.dumps(out), flush=True)
    la = json.loads((S.OUT / "heatwave_uniformity.json").read_text())
    rep["Los Angeles (heatwave_uniformity.py)"] = {
        f"{net} {lab} {grp}": {k: la[f"{lab} PDT_{net}"][grp][k] for k in ("obs_sd", "obs_p90_p10", "hrrr_sd", "below_grid_sd")}
        for net in ("no_citizen", "all") for lab in ("15:00", "04:00") for grp in ("hot", "other")}
    (S.OUT / "city_uniformity.json").write_text(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["madis", "hrrr", "analyse"])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    {"madis": madis, "hrrr": hrrr, "analyse": analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
