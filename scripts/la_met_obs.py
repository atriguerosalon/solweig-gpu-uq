"""Humidity, wind and solar radiation at Los Angeles stations, with HRRR's forecasts of the same.

Extends street_ta_structure.py (air temperature only) to the other UTCI inputs, for three questions:
  1. Is humidity (and wind) uniform across the basin, and does HRRR capture its spread?  (cf. heatwave_uniformity.py)
  2. How large are HRRR's errors in global radiation at station pyranometers, by hour and near the coast (marine
     layer)? The Sobol analysis assumed +-10%.
  3. Over a whole summer, which input drives the variation of UTCI?  (la_utci_summer.py)

Sources: MADIS public mesonet archive (no key), the same box and reports as street_ta_structure.py, keeping per
station the report nearest the hour (within 10 min after): temperature, dewpoint, relative humidity, wind speed,
solar radiation, each with MADIS's data descriptor. HRRR 1 h forecasts (Herbie): 2 m temperature, dewpoint and
relative humidity, 10 m wind components, surface downward shortwave (instantaneous), cropped to the box.

Pyranometers on citizen and many mesonet stations are not maintained to research standard (shading, dirt,
levelling); the analysis compares networks and uses robust statistics.

Raw data in ~/street_ta (not in git): met_obs.csv, hrrr_met/<YYYYMMDDHH>.npz.
Usage:
    python scripts/la_met_obs.py madis --years 2022 --hours all --threads 6        (env with scipy)
    python scripts/la_met_obs.py madis --years 2021 2023 --hours 11 16 19 22
    python scripts/la_met_obs.py hrrr  --years 2022 --hours all --threads 6        (env with herbie-data, eccodes)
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
import shutil
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

_sys.path.insert(0, str(Path(__file__).resolve().parent))
import street_ta_structure as S  # noqa: E402

VARS = ["temperature", "dewpoint", "relHumidity", "windSpeed", "solarRadiation"]
COLS = ["valid", "station", "provider", "lat", "lon", "elev", "dt_s", "t_c", "td_c", "rh", "wind", "sw",
        "t_dd", "td_dd", "rh_dd", "wind_dd", "sw_dd"]


def _num(V, k, sel):
    if k not in V:
        return np.full(len(sel), np.nan)
    x = V[k][:].astype(float)[sel]
    fv = getattr(V[k], "_FillValue", None)
    bad = ~np.isfinite(x) | (np.abs(x) > 1e5)
    if fv is not None:
        bad |= x == float(fv)
    x[bad] = np.nan
    return x


def _dd(V, k, sel):
    key = k + "DD" if k != "solarRadiation" else "solarRadiationDD"
    if key not in V:
        return [""] * len(sel)
    return [x.decode() if isinstance(x, bytes) else str(x) for x in V[key][:][sel]]


def madis_hour(v: datetime):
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
    tobs = V["observationTime"][:].astype(float)
    t0 = v.timestamp()
    sel = np.where((lat > S.LAT[0]) & (lat < S.LAT[1]) & (lon > S.LON[0]) & (lon < S.LON[1])
                   & (tobs >= t0) & (tobs <= t0 + 600))[0]
    if len(sel) == 0:
        nc.close()
        return "no reports"
    sid = S._chars(V["stationId"][:][sel])
    prov = S._chars(V["dataProvider"][:][sel])
    elev = V["elevation"][:].astype(float)[sel]
    x = {k: _num(V, k, sel) for k in VARS}
    dd = {k: _dd(V, k, sel) for k in VARS}
    best = {}
    for k, i in enumerate(sel):
        dt = tobs[i] - t0
        if sid[k] in best and dt >= best[sid[k]][0]:
            continue
        f = lambda a, d=1: "" if not np.isfinite(a) else f"{a:.{d}f}"
        row = [v.strftime("%Y-%m-%dT%H"), sid[k], prov[k], f"{lat[i]:.5f}", f"{lon[i]:.5f}", f"{elev[k]:.1f}",
               int(dt), f(x["temperature"][k] - 273.15, 2), f(x["dewpoint"][k] - 273.15, 2), f(x["relHumidity"][k]),
               f(x["windSpeed"][k], 2), f(x["solarRadiation"][k])] + [dd[n][k] for n in VARS]
        best[sid[k]] = (dt, row)
    nc.close()
    return [b[1] for b in best.values()]


def times(args):
    hours = range(24) if args.hours == ["all"] else [int(h) for h in args.hours]
    months = tuple(args.months) if args.months else (6, 7, 8, 9)
    return S.valid_times(args.years, months=months, hours=tuple(hours))


def madis(args) -> None:
    path = S.RAW / "met_obs.csv"
    done = set()
    if path.exists():
        with open(path) as f:
            done = {r["valid"] for r in csv.DictReader(f)}
    jobs = [v for v in times(args) if v.strftime("%Y-%m-%dT%H") not in done]
    print(f"[madis] {len(jobs)} hours to fetch ({len(done)} done)", flush=True)
    new = not path.exists()
    with open(path, "a", newline="") as f, ThreadPoolExecutor(args.threads) as ex:
        w = csv.writer(f)
        if new:
            w.writerow(COLS)
        futs = {ex.submit(madis_hour, v): v for v in jobs}
        for k, fu in enumerate(as_completed(futs)):
            rows = fu.result()
            if isinstance(rows, str):
                w.writerow([futs[fu].strftime("%Y-%m-%dT%H"), "MISSING", rows] + [""] * (len(COLS) - 3))
            else:
                w.writerows(rows)
            if k % 50 == 0:
                f.flush()
                print(f"[madis] {k + 1}/{len(jobs)}", flush=True)
    print("[madis] done", flush=True)


WANT = {"2t": "t2m", "2d": "d2m", "2r": "r2", "10u": "u10", "10v": "v10", "sdswrf": "sw"}
SEARCH = ":(?:TMP|DPT|RH):2 m above|:(?:UGRD|VGRD):10 m above|:DSWRF:surface"


def read_all(path: str) -> dict:
    import eccodes

    out = {}
    with open(path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                sn = eccodes.codes_get(gid, "shortName")
                name = WANT.get(sn)
                if name is None and sn in ("dswrf",):
                    name = "sw"
                if name is None or name in out:
                    continue
                ny, nx = eccodes.codes_get(gid, "Ny"), eccodes.codes_get(gid, "Nx")
                val = eccodes.codes_get_values(gid).reshape(ny, nx)
                lat = eccodes.codes_get_array(gid, "latitudes").reshape(ny, nx)
                lon = eccodes.codes_get_array(gid, "longitudes").reshape(ny, nx)
                i0, i1, j0, j1 = S._crop_index(lat, lon)
                out[name] = val[i0:i1, j0:j1].astype(np.float32)
            finally:
                eccodes.codes_release(gid)
    return out


def hrrr(args) -> None:
    from concurrent.futures import ProcessPoolExecutor
    from herbie import Herbie

    out = S.RAW / ("hrrr_met" if args.fxx == 1 else f"hrrr_met_f{args.fxx:02d}")
    out.mkdir(parents=True, exist_ok=True)
    tmp_root = S.RAW / "tmp"
    tmp_root.mkdir(exist_ok=True)
    jobs = [v for v in times(args) if not (out / f"{v:%Y%m%d%H}.npz").exists()]
    print(f"[hrrr] {len(jobs)} times to fetch", flush=True)

    def fetch(v):
        d = Path(tempfile.mkdtemp(dir=tmp_root))
        try:
            # lead fxx: the run started fxx hours before v; HRRR runs out to 48 h only from 00/06/12/18 UTC, so for
            # leads above 18 h take the latest such run at least fxx hours before v (lead between fxx and fxx + 5 h)
            if args.fxx <= 18:
                init, lead = v - timedelta(hours=args.fxx), args.fxx
            else:  # long runs reach 48 h: leads fxx..fxx+5 up to 42 h, fxx-5..fxx above
                init = v - timedelta(hours=args.fxx)
                if args.fxx <= 42:
                    init = init - timedelta(hours=init.hour % 6)
                else:
                    init = init + timedelta(hours=(6 - init.hour % 6) % 6)
                lead = int((v - init).total_seconds() // 3600)
            H = Herbie(init.strftime("%Y-%m-%d %H:%M"), model="hrrr", product="sfc", fxx=lead,
                       save_dir=str(d), verbose=False)
            return v, str(H.download(SEARCH)), d
        except Exception as e:
            return v, repr(e)[:150], d

    n_bad = 0

    def collect(r, v2, d2):
        nonlocal n_bad
        try:
            f = r.result()
            if len(f) < 6:
                print(f"[hrrr] {v2:%Y%m%d%H} has only {sorted(f)}", flush=True)
            np.savez_compressed(out / f"{v2:%Y%m%d%H}.npz", **f)
        except Exception as e:
            n_bad += 1
            print(f"[hrrr] {v2:%Y%m%d%H} failed {repr(e)[:100]}", flush=True)
        shutil.rmtree(d2, ignore_errors=True)

    with ThreadPoolExecutor(args.threads) as tex, ProcessPoolExecutor(3) as pex:
        reads = {}
        for k, fu in enumerate(as_completed([tex.submit(fetch, v) for v in jobs])):
            v, path, d = fu.result()
            if Path(path).exists():
                reads[pex.submit(read_all, path)] = (v, d)
            else:
                n_bad += 1
                shutil.rmtree(d, ignore_errors=True)
            for r in [r for r in reads if r.done()]:
                collect(r, *reads.pop(r))
            if k % 50 == 0:
                print(f"[hrrr] {k + 1}/{len(jobs)}, {n_bad} missing", flush=True)
        for r in as_completed(list(reads)):
            collect(r, *reads.pop(r))
    print(f"[hrrr] done, {n_bad} missing", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["madis", "hrrr"])
    ap.add_argument("--years", type=int, nargs="+", default=[2022])
    ap.add_argument("--hours", nargs="+", default=["all"])
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--months", type=int, nargs="+", default=None, help="consecutive months, default 6-9")
    ap.add_argument("--fxx", type=int, default=1, help="HRRR lead (h); 1 = the 1 h forecast (folder hrrr_met), else "
                    "hrrr_met_fNN; above 18 h from the 00/06/12/18 UTC runs (which reach 48 h): lead fxx to fxx + 5 h up to 42 "
                    "h, fxx - 5 to fxx above")
    args = ap.parse_args()
    S.RAW.mkdir(parents=True, exist_ok=True)
    {"madis": madis, "hrrr": hrrr}[args.cmd](args)


if __name__ == "__main__":
    main()
