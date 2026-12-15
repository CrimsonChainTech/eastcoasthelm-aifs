#!/usr/bin/env python3
"""
Slices ECMWF Open Data AIFS Single (stream=oper) and AIFS Single Wave (stream=wave)
across the entire U.S. East Coast marine corridor (Maine to Key West + 250 NM offshore):
  Latitude : 23.5 N .. 45.5 N  (0.25 deg -> 89 rows)
  Longitude: -82.5 W .. -65.0 W (0.25 deg -> 71 cols)

License & Attribution:
  Source data (c) ECMWF, licensed under Creative Commons Attribution 4.0 International (CC BY 4.0).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np

LAT_MIN = 23.5
LAT_MAX = 45.5
LON_MIN = -82.5
LON_MAX = -65.0
GRID_STEP = 0.25

N_LAT = int(round((LAT_MAX - LAT_MIN) / GRID_STEP)) + 1  # 89 rows (23.50 .. 45.50)
N_LON = int(round((LON_MAX - LON_MIN) / GRID_STEP)) + 1  # 71 cols (-82.50 .. -65.00)
STEPS_HOURS = list(range(0, 181, 6))                     # 31 steps (0h .. 180h = 7.5 days)

# Exact 27 East Coast stations matching CoastalSpotsCatalog.kt in EastCoastHelm
PRESET_STATIONS: List[Tuple[str, float, float]] = [
    ("portland_me", 43.6500, -70.2000),
    ("portsmouth_nh", 43.0715, -70.7115),
    ("boston_ma", 42.3550, -70.9500),
    ("chatham_ma", 41.6710, -69.9510),
    ("point_judith_ri", 41.3615, -71.4890),
    ("montauk_ny", 41.0710, -71.8570),
    ("shinnecock_ny", 40.8425, -72.4780),
    ("sandy_hook_nj", 40.4640, -73.9860),
    ("cape_may_nj", 38.9480, -74.8720),
    ("ocean_city_md", 38.3280, -75.0885),
    ("chesapeake_va", 36.9950, -76.0410),
    ("oregon_inlet_nc", 35.7954, -75.5488),
    ("hatteras_nc", 35.1905, -75.7540),
    ("morehead_nc", 34.6960, -76.6722),
    ("wrightsville_nc", 34.1869, -77.8058),
    ("southport_nc", 33.9182, -78.0192),
    ("oak_island_nc", 33.9048, -78.2345),
    ("murrells_sc", 33.5280, -79.0310),
    ("charleston_sc", 32.7525, -79.8580),
    ("hilton_head_sc", 32.1420, -80.7510),
    ("savannah_ga", 32.0285, -80.8520),
    ("mayport_fl", 30.3965, -81.4018),
    ("ponce_inlet_fl", 29.0760, -80.9165),
    ("canaveral_fl", 28.4100, -80.5800),
    ("jupiter_fl", 26.9440, -80.0715),
    ("miami_fl", 25.7600, -80.1250),
    ("key_west_fl", 24.5557, -81.8079),
]


def _empty_cube() -> np.ndarray:
    return np.full((len(STEPS_HOURS), N_LAT, N_LON), np.nan, dtype=np.float32)


def decode_grib_into_cubes(
    grib_path: str,
    step_to_idx: Dict[int, int],
    cubes: Dict[str, np.ndarray],
) -> Optional[datetime]:
    import eccodes

    cycle_dt: Optional[datetime] = None
    with open(grib_path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                short_name = eccodes.codes_get(gid, "shortName")
                if short_name not in cubes:
                    continue
                step_val = int(eccodes.codes_get(gid, "step"))
                if step_val not in step_to_idx:
                    continue
                s_idx = step_to_idx[step_val]

                if cycle_dt is None:
                    data_date = int(eccodes.codes_get(gid, "dataDate"))
                    data_time = int(eccodes.codes_get(gid, "dataTime"))
                    yyyy = data_date // 10000
                    mm = (data_date // 100) % 100
                    dd = data_date % 100
                    hh = data_time // 100
                    cycle_dt = datetime(yyyy, mm, dd, hh, 0, 0, tzinfo=timezone.utc)

                eccodes.codes_set(gid, "missingValue", -9999.0)
                ni = int(eccodes.codes_get(gid, "Ni"))
                nj = int(eccodes.codes_get(gid, "Nj"))
                lat_first = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                lon_first = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                j_scans_pos = int(eccodes.codes_get(gid, "jScansPositively"))

                vals = eccodes.codes_get_values(gid).reshape((nj, ni))
                lats = LAT_MIN + np.arange(N_LAT) * GRID_STEP
                lons = LON_MIN + np.arange(N_LON) * GRID_STEP
                if j_scans_pos:
                    j_idx = np.rint((lats - lat_first) / GRID_STEP).astype(int)
                else:
                    j_idx = np.rint((lat_first - lats) / GRID_STEP).astype(int)
                j_idx = np.clip(j_idx, 0, nj - 1)
                target_lons = np.where((lon_first >= 0.0) & (lons < 0.0), lons + 360.0, lons)
                i_idx = (np.rint(((target_lons - lon_first) % 360.0) / GRID_STEP).astype(int)) % ni
                sub = vals[np.ix_(j_idx, i_idx)].astype(np.float32)
                valid_mask = (sub != -9999.0) & np.isfinite(sub) & (np.abs(sub) < 1e15)
                cubes[short_name][s_idx] = np.where(valid_mask, sub, np.nan)
            finally:
                eccodes.codes_release(gid)
    return cycle_dt


def fetch_live_aifs_cubes(mirror: str) -> Tuple[datetime, Dict[str, np.ndarray], bool]:
    from ecmwf.opendata import Client

    step_to_idx = {h: idx for idx, h in enumerate(STEPS_HOURS)}
    cubes: Dict[str, np.ndarray] = {
        k: _empty_cube()
        for k in ("10u", "10v", "2t", "msl", "tcc", "tp", "swh", "mwp", "mwd", "h1012", "h1214", "h1417")
    }

    mirrors = [mirror, "ecmwf"] if mirror != "ecmwf" else ["ecmwf", "aws"]
    cycle_dt: Optional[datetime] = None
    has_waves = False

    with tempfile.TemporaryDirectory() as tmpdir:
        atm_grib = os.path.join(tmpdir, "aifs_atm.grib2")
        wav_grib = os.path.join(tmpdir, "aifs_wav.grib2")

        # 1. Fetch AIFS Single Atmosphere (Set IX: stream=oper, type=fc, levtype=sfc)
        last_err: Optional[Exception] = None
        res_meta = None
        used_client = None
        for src in mirrors:
            try:
                client = Client(source=src, model="aifs-single", resol="0p25")
                try:
                    res_meta = client.retrieve(
                        stream="oper",
                        type="fc",
                        levtype="sfc",
                        step=STEPS_HOURS,
                        param=["10u", "10v", "2t", "msl", "tcc", "tp"],
                        target=atm_grib,
                    )
                except Exception:
                    # Fallback to core 4 marine atmospheric variables if optional tcc/tp missing on a step
                    res_meta = client.retrieve(
                        stream="oper",
                        type="fc",
                        levtype="sfc",
                        step=STEPS_HOURS,
                        param=["10u", "10v", "2t", "msl"],
                        target=atm_grib,
                    )
                used_client = client
                break
            except Exception as exc:
                last_err = exc

        if used_client is None or not os.path.exists(atm_grib):
            raise RuntimeError(f"Unable to retrieve AIFS Single atmosphere: {last_err}")

        cycle_dt = decode_grib_into_cubes(atm_grib, step_to_idx, cubes)
        if cycle_dt is None and res_meta is not None and getattr(res_meta, "datetime", None):
            cycle_dt = res_meta.datetime.replace(tzinfo=timezone.utc)
        if cycle_dt is None:
            raise RuntimeError("Could not determine AIFS forecast cycle timestamp")

        # 2. Fetch AIFS Single Wave (Set XII: stream=wave, type=fc) for the exact same cycle date & time
        cycle_date_str = cycle_dt.strftime("%Y-%m-%d")
        cycle_hour_int = cycle_dt.hour
        for wave_params in (["swh", "mwp", "mwd", "h1012", "h1214", "h1417"], ["swh", "mwp", "mwd"]):
            try:
                used_client.retrieve(
                    date=cycle_date_str,
                    time=cycle_hour_int,
                    stream="wave",
                    type="fc",
                    step=STEPS_HOURS,
                    param=wave_params,
                    target=wav_grib,
                )
                decode_grib_into_cubes(wav_grib, step_to_idx, cubes)
                has_waves = bool(np.isfinite(cubes["swh"]).any())
                if has_waves:
                    break
            except Exception as w_exc:
                print(f"Wave subset {wave_params} note: {w_exc}")

    return cycle_dt, cubes, has_waves


def _bilinear_at(grid2d: np.ndarray, lat: float, lon: float) -> Optional[float]:
    rf = (lat - LAT_MIN) / GRID_STEP
    cf = (lon - LON_MIN) / GRID_STEP
    r0 = max(0, min(N_LAT - 2, int(math.floor(rf))))
    c0 = max(0, min(N_LON - 2, int(math.floor(cf))))
    dr = max(0.0, min(1.0, rf - r0))
    dc = max(0.0, min(1.0, cf - c0))
    v00 = float(grid2d[r0, c0])
    v01 = float(grid2d[r0, c0 + 1])
    v10 = float(grid2d[r0 + 1, c0])
    v11 = float(grid2d[r0 + 1, c0 + 1])
    vals = [v00, v01, v10, v11]
    if all(math.isfinite(v) for v in vals):
        top = v00 * (1.0 - dc) + v01 * dc
        bot = v10 * (1.0 - dc) + v11 * dc
        return top * (1.0 - dr) + bot * dr
    finite = [v for v in vals if math.isfinite(v)]
    return sum(finite) / len(finite) if finite else None


def _nearest_wet_wave_cell(swh2d: np.ndarray, lat: float, lon: float) -> Optional[Tuple[int, int]]:
    r_center = max(0, min(N_LAT - 1, int(round((lat - LAT_MIN) / GRID_STEP))))
    c_center = max(0, min(N_LON - 1, int(round((lon - LON_MIN) / GRID_STEP))))
    best: Optional[Tuple[float, int, int]] = None
    # Search up to 3 grid cells (~0.75 deg = ~45 NM, prioritizing eastward/seaward nodes)
    for radius in range(0, 4):
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                rr, cc = r_center + dr, c_center + dc
                if 0 <= rr < N_LAT and 0 <= cc < N_LON:
                    v = float(swh2d[rr, cc])
                    if math.isfinite(v) and 0.01 <= v <= 35.0:
                        dist = math.hypot(dr, dc) - (0.05 if dc > 0 else 0.0)
                        if best is None or dist < best[0]:
                            best = (dist, rr, cc)
        if best is not None:
            return best[1], best[2]
    return None


def _wind_uv_to_kt_deg(u_ms: float, v_ms: float) -> Tuple[float, int]:
    spd_ms = math.hypot(u_ms, v_ms)
    spd_kt = spd_ms * 1.943844
    deg = int(round((math.degrees(math.atan2(-u_ms, -v_ms)) + 360.0) % 360.0)) % 360
    return spd_kt, deg


def _normalize_temp_f(raw_t: float) -> float:
    c = raw_t - 273.15 if raw_t > 160.0 else raw_t
    return c * 9.0 / 5.0 + 32.0


def _normalize_msl_hpa(raw_p: float) -> float:
    return raw_p / 100.0 if raw_p > 2000.0 else raw_p


def export_static_json_tree(
    out_dir: str,
    cycle_dt: datetime,
    cubes: Dict[str, np.ndarray],
    has_waves: bool,
) -> Dict[str, int]:
    os.makedirs(os.path.join(out_dir, "stations"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "strips"), exist_ok=True)

    cycle_iso = cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    cycle_ms = int(cycle_dt.timestamp() * 1000)

    # Detect cloud cover scale (0..1 vs 0..100)
    tcc_finite = cubes["tcc"][np.isfinite(cubes["tcc"])]
    tcc_scale = 100.0 if (tcc_finite.size > 0 and float(np.nanmax(tcc_finite)) <= 1.05) else 1.0

    # 1. Write 27 Pre-Interpolated Preset Station Files
    for spot_id, slat, slon in PRESET_STATIONS:
        wet_rc = _nearest_wet_wave_cell(cubes["swh"][0], slat, slon) if has_waves else None
        series = []
        prev_tp = 0.0
        for s_idx, step_h in enumerate(STEPS_HOURS):
            t_ms = cycle_ms + step_h * 3_600_000
            u = _bilinear_at(cubes["10u"][s_idx], slat, slon)
            v = _bilinear_at(cubes["10v"][s_idx], slat, slon)
            tk = _bilinear_at(cubes["2t"][s_idx], slat, slon)
            msl = _bilinear_at(cubes["msl"][s_idx], slat, slon)
            if u is None or v is None:
                continue

            w_kt, w_deg = _wind_uv_to_kt_deg(u, v)
            # Marine boundary-layer gust estimate over open coastal water (~1.28x sustained, min +3 kt)
            g_kt = max(w_kt + 3.0, w_kt * 1.28)
            tmp_f = _normalize_temp_f(tk) if tk is not None else 66.0
            p_hpa = _normalize_msl_hpa(msl) if msl is not None else 1016.0

            cld_raw = _bilinear_at(cubes["tcc"][s_idx], slat, slon)
            cld_pct = int(round(max(0.0, min(100.0, cld_raw * tcc_scale)))) if cld_raw is not None else -1

            tp_raw = _bilinear_at(cubes["tp"][s_idx], slat, slon)
            pop_pct = -1
            if tp_raw is not None:
                delta_mm = max(0.0, tp_raw - prev_tp) if s_idx > 0 else 0.0
                prev_tp = max(prev_tp, tp_raw)
                mm_per_hr = delta_mm / 6.0
                pop_pct = (
                    85 if mm_per_hr >= 2.0 else
                    65 if mm_per_hr >= 0.7 else
                    42 if mm_per_hr >= 0.18 else
                    20 if mm_per_hr > 0.02 else 5
                )

            entry = {
                "t": t_ms,
                "wKt": round(w_kt, 1),
                "gKt": round(g_kt, 1),
                "wDeg": w_deg,
                "tmpF": round(tmp_f, 1),
                "pHpa": round(p_hpa, 1),
            }
            if cld_pct >= 0:
                entry["cld"] = cld_pct
            if pop_pct >= 0:
                entry["pop"] = pop_pct

            if wet_rc is not None:
                wr, wc = wet_rc
                swh_m = float(cubes["swh"][s_idx, wr, wc])
                mwp_s = float(cubes["mwp"][s_idx, wr, wc])
                mwd_d = float(cubes["mwd"][s_idx, wr, wc])
                if math.isfinite(swh_m) and 0.01 <= swh_m <= 35.0:
                    entry["swhFt"] = round(swh_m * 3.28084, 2)
                if math.isfinite(mwp_s) and 1.5 <= mwp_s <= 28.0:
                    entry["mwpS"] = round(mwp_s, 1)
                if math.isfinite(mwd_d) and 0.0 <= mwd_d <= 360.0:
                    entry["mwdDeg"] = int(round(mwd_d)) % 360

                long_sq = 0.0
                has_band = False
                for bk in ("h1214", "h1417"):
                    bv = float(cubes[bk][s_idx, wr, wc])
                    if math.isfinite(bv) and 0.0 <= bv <= 30.0:
                        long_sq += bv * bv
                        has_band = True
                if has_band:
                    entry["lSwFt"] = round(math.sqrt(long_sq) * 3.28084, 2)

            series.append(entry)

        payload = {
            "v": 1,
            "id": spot_id,
            "cycle": cycle_iso,
            "lat": slat,
            "lon": slon,
            "series": series,
        }
        with open(os.path.join(out_dir, "stations", f"{spot_id}.json"), "w", encoding="utf-8") as sf:
            json.dump(payload, sf, separators=(",", ":"))

    # 2. Write 22 One-Degree Latitude Strip Files (lat_23.json .. lat_44.json) for Custom Chart Pins
    # Each strip lat_{L}.json covers [L.00 .. (L+1).00] inclusive (5 rows x 71 cols) so any custom pin
    # anywhere in [23.5..45.5 N, -82.5..-65.0 W] interpolates bilinearly from a single file!
    strip_count = 0
    for lat_band in range(23, 45):
        band_min = max(LAT_MIN, float(lat_band))
        band_max = min(LAT_MAX, float(lat_band + 1))
        r_start = int(round((band_min - LAT_MIN) / GRID_STEP))
        r_end = int(round((band_max - LAT_MIN) / GRID_STEP))
        rows = list(range(r_start, r_end + 1))
        lats = [round(LAT_MIN + r * GRID_STEP, 2) for r in rows]

        # Store compact integer-quantized arrays per step to keep each strip ~35 KB raw (~11 KB gzipped):
        # u10_kt10, v10_kt10 (tenths of a knot), tmp_f10 (tenths degF), p_hpa10 (tenths hPa),
        # swh_ft100 (hundredths ft, -1 if land), mwp_s10 (tenths sec, -1 if land), mwd_deg (-1 if land)
        steps_payload = []
        for s_idx, step_h in enumerate(STEPS_HOURS):
            t_ms = cycle_ms + step_h * 3_600_000
            u_arr, v_arr, t_arr, p_arr, sw_arr, mp_arr, md_arr = [], [], [], [], [], [], []
            for r in rows:
                for c in range(N_LON):
                    u_val = float(cubes["10u"][s_idx, r, c])
                    v_val = float(cubes["10v"][s_idx, r, c])
                    t_val = float(cubes["2t"][s_idx, r, c])
                    p_val = float(cubes["msl"][s_idx, r, c])

                    u_arr.append(int(round(u_val * 19.43844)) if math.isfinite(u_val) else 0)
                    v_arr.append(int(round(v_val * 19.43844)) if math.isfinite(v_val) else 0)
                    t_arr.append(int(round(_normalize_temp_f(t_val) * 10.0)) if math.isfinite(t_val) else 660)
                    p_arr.append(int(round(_normalize_msl_hpa(p_val) * 10.0)) if math.isfinite(p_val) else 10160)

                    swh_m = float(cubes["swh"][s_idx, r, c])
                    mwp_s = float(cubes["mwp"][s_idx, r, c])
                    mwd_d = float(cubes["mwd"][s_idx, r, c])
                    if has_waves and math.isfinite(swh_m) and 0.01 <= swh_m <= 35.0:
                        sw_arr.append(int(round(swh_m * 328.084)))
                        mp_arr.append(int(round(mwp_s * 10.0)) if (math.isfinite(mwp_s) and 1.5 <= mwp_s <= 28.0) else 75)
                        md_arr.append(int(round(mwd_d)) % 360 if (math.isfinite(mwd_d) and 0.0 <= mwd_d <= 360.0) else -1)
                    else:
                        sw_arr.append(-1)
                        mp_arr.append(-1)
                        md_arr.append(-1)

            steps_payload.append({
                "t": t_ms,
                "u10": u_arr,
                "v10": v_arr,
                "tmp10": t_arr,
                "p10": p_arr,
                "swh100": sw_arr,
                "mwp10": mp_arr,
                "mwd": md_arr,
            })

        strip_obj = {
            "v": 1,
            "band": lat_band,
            "cycle": cycle_iso,
            "lats": lats,
            "lonMin": LON_MIN,
            "lonStep": GRID_STEP,
            "nLon": N_LON,
            "steps": steps_payload,
        }
        with open(os.path.join(out_dir, "strips", f"lat_{lat_band}.json"), "w", encoding="utf-8") as lf:
            json.dump(strip_obj, lf, separators=(",", ":"))
        strip_count += 1

    # 3. Write meta.json
    meta_obj = {
        "schemaVersion": 1,
        "model": "ecmwf-aifs-single-v2",
        "hasWaveStream": has_waves,
        "cycleIsoUtc": cycle_iso,
        "cycleEpochMs": cycle_ms,
        "generatedIsoUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stepsHours": STEPS_HOURS,
        "stationCount": len(PRESET_STATIONS),
        "stripCount": strip_count,
        "bbox": {
            "latMin": LAT_MIN,
            "latMax": LAT_MAX,
            "lonMin": LON_MIN,
            "lonMax": LON_MAX,
            "stepDeg": GRID_STEP,
        },
        "license": "CC-BY-4.0",
        "attribution": "Based on ECMWF AIFS Single & AIFS Single Wave Open Data (CC BY 4.0)",
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as mf:
        json.dump(meta_obj, mf, indent=2)

    total_bytes = sum(
        os.path.getsize(os.path.join(r, fn))
        for r, _, fs in os.walk(out_dir)
        for fn in fs
    )
    return {
        "stations": len(PRESET_STATIONS),
        "strips": strip_count,
        "total_bytes": total_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Slice US East Coast ECMWF AIFS + AIFS Single Wave to static JSON")
    parser.add_argument("--out-dir", default="dist/v1", help="Output directory for v1 static JSON tree")
    parser.add_argument("--mirror", default=os.environ.get("ECMWF_MIRROR", "aws"), help="aws or ecmwf")
    args = parser.parse_args()

    cycle_dt, cubes, has_waves = fetch_live_aifs_cubes(args.mirror)
    stats = export_static_json_tree(args.out_dir, cycle_dt, cubes, has_waves)
    print(
        f"Sliced cycle {cycle_dt.isoformat()} (waves={has_waves}): "
        f"{stats['stations']} stations + {stats['strips']} 1-deg strips "
        f"({stats['total_bytes'] / 1024:.1f} KB total)"
    )


if __name__ == "__main__":
    main()
