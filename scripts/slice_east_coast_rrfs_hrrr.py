#!/usr/bin/env python3
"""
EastCoast Helm — 3 km NOAA RRFS / HRRR Storm-Scale Coastal Slicer (Hours 0..18, $0/mo).
Uses HTTP Range byte-slice requests against NOAA Open Data Dissemination (NODD) AWS S3 .idx files
so only 5 fields (UGRD:10m, VGRD:10m, GUST:surface, TMP:2m, REFC:entire atmosphere) are downloaded
(~2 MB/hour instead of ~150 MB full GRIB2 files), rotating Lambert Conformal / rotated-pole
grid-relative winds to true Earth-relative East/North vectors and sanitizing NaN/Inf fill cells
before cropping the U.S. Atlantic corridor (23.5N..45.5N, 82.5W..65.0W) under dist/v1/rrfs/.
"""
import argparse
import datetime as dt
import json
import math
import os
import tempfile
import time
import cfgrib
import numpy as np
import requests

PRESET_SPOTS = [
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
    ("murrells_sc", 33.5240, -79.0320),
    ("charleston_sc", 32.7525, -79.8580),
    ("hilton_head_sc", 32.1420, -80.7510),
    ("savannah_ga", 31.9910, -80.8420),
    ("mayport_fl", 30.3980, -81.3920),
    ("ponce_inlet_fl", 29.0735, -80.9160),
    ("canaveral_fl", 28.4110, -80.5620),
    ("jupiter_fl", 26.9440, -80.0680),
    ("miami_fl", 25.7585, -80.1250),
    ("key_west_fl", 24.5450, -81.8080),
]

WANTED_PATTERNS = [
    ":UGRD:10 m above ground:",
    ":VGRD:10 m above ground:",
    ":GUST:surface:",
    ":TMP:2 m above ground:",
    ":REFC:entire atmosphere:",
]

def get_with_retry(sess, url, headers=None, timeout=25, attempts=3):
    last_err = None
    for attempt in range(attempts):
        try:
            resp = sess.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp
        except requests.RequestException as err:
            last_err = err
            if attempt + 1 < attempts:
                time.sleep(1.2 * (attempt + 1))
    raise last_err

def find_latest_cycle():
    now_utc = dt.datetime.now(dt.timezone.utc)
    sess = requests.Session()
    for lag_hr in range(1, 9):
        cand = (now_utc - dt.timedelta(hours=lag_hr)).replace(minute=0, second=0, microsecond=0)
        ymd = cand.strftime("%Y%m%d")
        hh = cand.strftime("%H")
        candidates = [
            (
                "NOAA 3km RRFS",
                f"https://noaa-rrfs-pds.s3.amazonaws.com/rrfs_a/rrfs.{ymd}/{hh}/rrfs.t{hh}z.prslev.3km.f{{fhr:03d}}.conus.grib2",
                18,
            ),
            (
                "NOAA 3km HRRR",
                f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{ymd}/conus/hrrr.t{hh}z.wrfsfcf{{fhr:02d}}.grib2",
                18,
            ),
        ]
        for label, tmpl, check_fhr in candidates:
            test_idx = tmpl.format(fhr=check_fhr) + ".idx"
            try:
                r = sess.head(test_idx, timeout=6)
                if r.status_code == 200:
                    return cand, label, tmpl
            except requests.RequestException:
                continue
    raise RuntimeError("No complete 0..18h NOAA 3km RRFS or HRRR cycle found on AWS NODD")

def fetch_byte_sliced_grib(sess, grib_url):
    idx_resp = get_with_retry(sess, grib_url + ".idx", timeout=15)
    lines = [ln.strip() for ln in idx_resp.text.splitlines() if ln.strip()]
    entries = []
    for ln in lines:
        parts = ln.split(":")
        if len(parts) >= 3 and parts[1].isdigit():
            entries.append((int(parts[1]), ln))

    ranges = []
    for i, (start_b, raw_ln) in enumerate(entries):
        if any(pat in raw_ln for pat in WANTED_PATTERNS):
            end_b = entries[i + 1][0] - 1 if i + 1 < len(entries) else ""
            ranges.append((start_b, end_b))

    if not ranges:
        return None

    blob = bytearray()
    for s_b, e_b in ranges:
        hdr = {"Range": f"bytes={s_b}-{e_b}"}
        part = get_with_retry(sess, grib_url, headers=hdr, timeout=25)
        blob.extend(part.content)
    return bytes(blob)

def decode_hour_slice(grib_bytes):
    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tf:
        tf.write(grib_bytes)
        tmp_path = tf.name
    try:
        datasets = cfgrib.open_datasets(tmp_path, backend_kwargs={"indexpath": ""})
        fields = {}
        uv_grid_relative = False
        lats2d, lons2d = None, None
        for ds in datasets:
            if lats2d is None and "latitude" in ds.coords and "longitude" in ds.coords:
                la = np.asarray(ds.coords["latitude"].values, dtype=np.float32)
                lo = np.asarray(ds.coords["longitude"].values, dtype=np.float32)
                lo = np.where(lo > 180.0, lo - 360.0, lo)
                if la.ndim == 2 and lo.ndim == 2:
                    lats2d, lons2d = la, lo
            for var_name, da in ds.data_vars.items():
                key = var_name.lower()
                if key in ("u10", "u", "v10", "v") and int(da.attrs.get("GRIB_uvRelativeToGrid", 0)) == 1:
                    uv_grid_relative = True
                fields[key] = np.asarray(da.values, dtype=np.float32).squeeze()
        for ds in datasets:
            ds.close()
        return lats2d, lons2d, fields, uv_grid_relative
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def compute_grid_to_earth_jacobian(lats2d, lons2d):
    cos_lat = np.cos(np.radians(lats2d.astype(np.float64)))
    dlat_dy, dlat_dx = np.gradient(lats2d.astype(np.float64))
    dlon_dy, dlon_dx = np.gradient(lons2d.astype(np.float64))

    ix_e = dlon_dx * cos_lat
    iy_n = dlat_dx
    imag = np.hypot(ix_e, iy_n)
    imag = np.where(imag < 1e-12, 1.0, imag)
    ix_e = (ix_e / imag).astype(np.float32)
    iy_n = (iy_n / imag).astype(np.float32)

    jx_e = dlon_dy * cos_lat
    jy_n = dlat_dy
    jmag = np.hypot(jx_e, jy_n)
    jmag = np.where(jmag < 1e-12, 1.0, jmag)
    jx_e = (jx_e / jmag).astype(np.float32)
    jy_n = (jy_n / jmag).astype(np.float32)
    return ix_e, iy_n, jx_e, jy_n

def sanitize_to_int_list(arr, lo, hi, nan_fill=0.0):
    clean = np.nan_to_num(arr, nan=nan_fill, posinf=float(hi), neginf=float(lo))
    return np.clip(np.rint(clean), lo, hi).astype(np.int32).tolist()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="dist/v1/rrfs")
    args = ap.parse_args()

    cycle_dt, model_label, url_tmpl = find_latest_cycle()
    cycle_iso = cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"Slicing {model_label} cycle {cycle_iso} (Hours 0..18) -> {args.out_dir}")

    os.makedirs(os.path.join(args.out_dir, "stations"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "strips"), exist_ok=True)

    sess = requests.Session()
    station_series = {sid: [] for sid, _, _ in PRESET_SPOTS}
    station_ij = {}
    rot_jacobian = None

    lon_grid = np.round(np.arange(-82.5, -64.99, 0.08), 2)
    band_defs = {}
    for band in range(23, 45):
        band_lats = np.round(np.arange(float(band), float(band) + 1.001, 0.08), 2)
        band_defs[band] = {"lats": band_lats, "steps": [], "nn_ij": None}

    for fhr in range(0, 19):
        grib_url = url_tmpl.format(fhr=fhr)
        try:
            raw_bytes = fetch_byte_sliced_grib(sess, grib_url)
        except requests.RequestException as err:
            print(f"Warning: skipping fhr={fhr:02d} due to download error: {err}")
            continue
        if not raw_bytes:
            continue
        lats2d, lons2d, fields, uv_grid_rel = decode_hour_slice(raw_bytes)
        if lats2d is None:
            continue

        u_raw = fields.get("u10", fields.get("u"))
        v_raw = fields.get("v10", fields.get("v"))
        if u_raw is None or v_raw is None:
            continue
        u_raw = np.nan_to_num(u_raw, nan=0.0, posinf=0.0, neginf=0.0)
        v_raw = np.nan_to_num(v_raw, nan=0.0, posinf=0.0, neginf=0.0)
        g_ms = fields.get("gust")
        t_k = fields.get("t2m", fields.get("t"))
        refc = fields.get("refc", fields.get("veril"))

        if uv_grid_rel:
            if rot_jacobian is None:
                rot_jacobian = compute_grid_to_earth_jacobian(lats2d, lons2d)
            ix_e, iy_n, jx_e, jy_n = rot_jacobian
            u_ms = u_raw * ix_e + v_raw * jx_e
            v_ms = u_raw * iy_n + v_raw * jy_n
        else:
            u_ms, v_ms = u_raw, v_raw

        valid_ms = int((cycle_dt + dt.timedelta(hours=fhr)).timestamp() * 1000)

        if not station_ij:
            mask = (lats2d >= 22.8) & (lats2d <= 45.8) & (lons2d >= -83.2) & (lons2d <= -64.5)
            ys, xs = np.where(mask)
            sub_la = lats2d[ys, xs]
            sub_lo = lons2d[ys, xs]

            for sid, slat, slon in PRESET_SPOTS:
                cos_lat = math.cos(math.radians(slat))
                d2 = (sub_la - slat) ** 2 + ((sub_lo - slon) * cos_lat) ** 2
                k = int(np.argmin(d2))
                station_ij[sid] = (int(ys[k]), int(xs[k]))

            for band, binfo in band_defs.items():
                blats = binfo["lats"]
                ij_list = []
                for la in blats:
                    cos_l = math.cos(math.radians(float(la)))
                    d_la2 = (sub_la - la) ** 2
                    for lo in lon_grid:
                        d2 = d_la2 + ((sub_lo - lo) * cos_l) ** 2
                        k = int(np.argmin(d2))
                        ij_list.append((int(ys[k]), int(xs[k])))
                binfo["nn_ij"] = (
                    np.array([p[0] for p in ij_list], dtype=np.int32),
                    np.array([p[1] for p in ij_list], dtype=np.int32),
                )

        for sid, _, _ in PRESET_SPOTS:
            iy, ix = station_ij[sid]
            u_kt = float(u_ms[iy, ix]) * 1.94384
            v_kt = float(v_ms[iy, ix]) * 1.94384
            if not (math.isfinite(u_kt) and math.isfinite(v_kt)):
                u_kt, v_kt = 0.0, 0.0
            spd_kt = math.hypot(u_kt, v_kt)
            w_deg = (math.degrees(math.atan2(-u_kt, -v_kt)) + 360.0) % 360.0
            g_val = float(g_ms[iy, ix]) if g_ms is not None else float("nan")
            gst_kt = max(spd_kt + 2.0, g_val * 1.94384) if math.isfinite(g_val) else max(spd_kt + 3.0, spd_kt * 1.30)
            rec = {
                "t": valid_ms,
                "wKt": round(spd_kt, 1),
                "gKt": round(gst_kt, 1),
                "wDeg": round(w_deg, 0),
            }
            if t_k is not None:
                tk_val = float(t_k[iy, ix])
                if math.isfinite(tk_val) and 180.0 < tk_val < 340.0:
                    rec["tmpF"] = round((tk_val - 273.15) * 9.0 / 5.0 + 32.0, 1)
            if refc is not None:
                rf_val = float(refc[iy, ix])
                rec["dbz"] = max(0, int(round(rf_val))) if math.isfinite(rf_val) else 0
            station_series[sid].append(rec)

        for band, binfo in band_defs.items():
            iy_arr, ix_arr = binfo["nn_ij"]
            u_sub = u_ms[iy_arr, ix_arr] * 1.94384
            v_sub = v_ms[iy_arr, ix_arr] * 1.94384
            spd_sub = np.hypot(u_sub, v_sub)
            u10_deci = sanitize_to_int_list(u_sub * 10.0, -1800, 1800, nan_fill=0.0)
            v10_deci = sanitize_to_int_list(v_sub * 10.0, -1800, 1800, nan_fill=0.0)
            step_obj = {"t": valid_ms, "u10": u10_deci, "v10": v10_deci}
            if g_ms is not None:
                g_raw_kt = g_ms[iy_arr, ix_arr] * 1.94384
                g_fallback_kt = np.maximum(spd_sub + 3.0, spd_sub * 1.30)
                g_clean_kt = np.where(np.isfinite(g_raw_kt), np.maximum(spd_sub + 2.0, g_raw_kt), g_fallback_kt)
                step_obj["g10"] = sanitize_to_int_list(g_clean_kt * 10.0, 0, 2200, nan_fill=0.0)
            if t_k is not None:
                tk_sub = t_k[iy_arr, ix_arr]
                tf_arr = np.where(np.isfinite(tk_sub), (tk_sub - 273.15) * 9.0 / 5.0 + 32.0, 68.0)
                step_obj["tmp10"] = sanitize_to_int_list(tf_arr * 10.0, -400, 1300, nan_fill=680.0)
            if refc is not None:
                step_obj["dbz"] = sanitize_to_int_list(refc[iy_arr, ix_arr], 0, 80, nan_fill=0.0)
            binfo["steps"].append(step_obj)

    for sid, series in station_series.items():
        out_p = os.path.join(args.out_dir, "stations", f"{sid}.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump({"cycle": cycle_iso, "model": model_label, "spotId": sid, "series": series}, f, separators=(",", ":"))

    for band, binfo in band_defs.items():
        out_p = os.path.join(args.out_dir, "strips", f"lat_{band}.json")
        payload = {
            "cycle": cycle_iso,
            "model": model_label,
            "lats": [float(x) for x in binfo["lats"]],
            "lonMin": float(lon_grid[0]),
            "lonStep": 0.08,
            "nLon": len(lon_grid),
            "steps": binfo["steps"],
        }
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))

    meta_p = os.path.join(args.out_dir, "meta.json")
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump(
            {
                "cycleIsoUtc": cycle_iso,
                "model": model_label,
                "horizonHours": 18,
                "earthRelativeRotated": True,
                "nanHardened": True,
                "stationsCount": len(PRESET_SPOTS),
                "latBands": [23, 44],
                "source": "NOAA Open Data Dissemination (NODD) AWS S3 Public Domain",
            },
            f,
            indent=2,
        )
    print(f"Done: wrote {len(PRESET_SPOTS)} stations & 22 coastal 3km strips to {args.out_dir}")

if __name__ == "__main__":
    main()
