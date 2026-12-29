#!/usr/bin/env python3
"""
Slices ECMWF Open Data AIFS Single (stream=oper) and AIFS Single Wave (stream=wave)
across the U.S. East Coast & Gulf of Mexico marine corridor (Maine to Key West + Gulf Coast):
  Latitude : 23.0 N .. 46.0 N  (0.25 deg -> 93 rows)
  Longitude: -98.0 W .. -65.0 W (0.25 deg -> 133 cols; masked N of 31.2N & W of -83.5W)

Upgrades:
  - Pre-flight complete-cycle verification (+180h & 0h .index check) to avoid mid-rollout hangs
  - Parallel .index + HTTP Range byte-slice downloader with thread-local keep-alive pooling
  - Automatic mirror failover across AWS S3, US multi-region GCS, and ECMWF Open Data portal
  - Per-step wave retrieval with prior-cycle valid-time backfill if wave lags atmosphere
  - Full AIFS v2 long-period swell energy integration (12s-30s: h1214..h2530)
  - Vectorized NumPy strip quantization (lat_23..lat_45) and atomic JSON writes

License & Attribution:
  Source data (c) ECMWF, licensed under Creative Commons Attribution 4.0 International (CC BY 4.0).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    import requests
    from requests.adapters import HTTPAdapter
    _HAS_REQUESTS = True
except ImportError:
    _HAS_REQUESTS = False

LAT_MIN = 23.0
LAT_MAX = 46.0
LON_MIN = -98.0
LON_MAX = -65.0
GRID_STEP = 0.25

N_LAT = int(round((LAT_MAX - LAT_MIN) / GRID_STEP)) + 1  # 89 rows (23.50 .. 45.50)
N_LON = int(round((LON_MAX - LON_MIN) / GRID_STEP)) + 1  # 71 cols (-82.50 .. -65.00)
STEPS_HOURS = list(range(0, 181, 6))                     # 31 steps (0h .. 180h = 7.5 days)

TARGET_LATS = LAT_MIN + np.arange(N_LAT, dtype=np.float64) * GRID_STEP
TARGET_LONS = LON_MIN + np.arange(N_LON, dtype=np.float64) * GRID_STEP

ATM_PARAMS: Tuple[str, ...] = ("10u", "10v", "2t", "msl", "tcc", "tp")
CORE_ATM_PARAMS: Tuple[str, ...] = ("10u", "10v", "2t", "msl")
LONG_SWELL_BANDS: Tuple[str, ...] = ("h1214", "h1417", "h1721", "h2125", "h2530")
WAVE_PARAMS: Tuple[str, ...] = ("swh", "mwp", "mwd", "h1012") + LONG_SWELL_BANDS
ALL_CUBE_KEYS: Tuple[str, ...] = ATM_PARAMS + WAVE_PARAMS

MIRROR_ROOTS: Dict[str, str] = {
    "aws": "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
    "gcs": "https://storage.googleapis.com/ecmwf-open-data",
    "ecmwf": "https://data.ecmwf.int/forecasts",
}

USER_AGENT = "EastCoastHelm-AIFS-Slicer/2.0"
CONNECT_TIMEOUT_S = 6.0
READ_TIMEOUT_S = 25.0

_THREAD_LOCAL = threading.local()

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
    # Florida Gulf Coast (14 presets)
    ("naples_fl", 26.0920, -81.8050),
    ("fort_myers_fl", 26.4520, -82.0180),
    ("boca_grande_fl", 26.7180, -82.2640),
    ("venice_sarasota_fl", 27.3180, -82.5850),
    ("tampa_bay_fl", 27.6010, -82.7620),
    ("clearwater_fl", 27.9760, -82.8350),
    ("crystal_river_fl", 28.8850, -82.7520),
    ("cedar_key_fl", 29.1260, -83.0480),
    ("steinhatchee_fl", 29.6650, -83.4250),
    ("st_marks_fl", 30.0450, -84.1850),
    ("apalachicola_fl", 29.6120, -84.9580),
    ("panama_city_fl", 30.1220, -85.7350),
    ("destin_fl", 30.3840, -86.5140),
    ("pensacola_fl", 30.3220, -87.3080),
]


def _empty_cube() -> np.ndarray:
    return np.full((len(STEPS_HOURS), N_LAT, N_LON), np.nan, dtype=np.float32)


def _mirror_order(preferred: str) -> List[str]:
    pref = (preferred or "aws").strip().lower()
    if pref == "ecmwf":
        base = ["ecmwf", "gcs", "aws"]
    elif pref == "gcs":
        base = ["gcs", "aws", "ecmwf"]
    else:
        base = ["aws", "gcs", "ecmwf"]
    if pref in MIRROR_ROOTS and pref not in base:
        base.insert(0, pref)
    return base


def _get_http_session() -> Any:
    if not _HAS_REQUESTS:
        return None
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=0)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update({"User-Agent": USER_AGENT})
        _THREAD_LOCAL.session = sess
    return sess


def _http_get_bytes(
    url: str,
    byte_range: Optional[Tuple[int, int]] = None,
    retries: int = 3,
    allow_404_fast: bool = False,
) -> Optional[bytes]:
    headers: Dict[str, str] = {}
    if byte_range is not None:
        off, length = byte_range
        headers["Range"] = f"bytes={off}-{off + length - 1}"

    for attempt in range(1, retries + 1):
        try:
            sess = _get_http_session()
            if sess is not None:
                resp = sess.get(
                    url,
                    headers=headers,
                    timeout=(CONNECT_TIMEOUT_S, READ_TIMEOUT_S),
                )
                code = resp.status_code
                if code == 404:
                    return None if allow_404_fast else None
                if code in (200, 206):
                    data = resp.content
                    if byte_range is not None and code == 200:
                        off, length = byte_range
                        if len(data) >= off + length:
                            return data[off : off + length]
                    return data
                if code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(0.8 * attempt)
                    continue
                resp.raise_for_status()
            else:
                req_headers = {"User-Agent": USER_AGENT, **headers}
                req = urllib.request.Request(url, headers=req_headers)
                with urllib.request.urlopen(req, timeout=READ_TIMEOUT_S) as r:
                    code = getattr(r, "status", 200)
                    data = r.read()
                    if byte_range is not None and code == 200:
                        off, length = byte_range
                        if len(data) >= off + length:
                            return data[off : off + length]
                    return data
        except urllib.error.HTTPError as he:
            if he.code == 404:
                return None
            if attempt >= retries:
                raise
            time.sleep(0.8 * attempt)
        except Exception:
            if attempt >= retries:
                raise
            time.sleep(0.8 * attempt)
    return None


def _build_step_urls(mirror_key: str, cycle_dt: datetime, stream: str, step_h: int) -> Tuple[str, str]:
    root = MIRROR_ROOTS[mirror_key]
    ymd = cycle_dt.strftime("%Y%m%d")
    hh = f"{cycle_dt.hour:02d}"
    stamp = f"{ymd}{hh}0000"
    stem = f"{root}/{ymd}/{hh}z/aifs-single/0p25/{stream}/{stamp}-{step_h}h-{stream}-fc"
    return f"{stem}.index", f"{stem}.grib2"


def _candidate_cycles(now_utc: datetime, count: int = 6) -> List[datetime]:
    floored_hour = (now_utc.hour // 6) * 6
    latest = datetime(now_utc.year, now_utc.month, now_utc.day, floored_hour, 0, 0, tzinfo=timezone.utc)
    out: List[datetime] = []
    for i in range(count):
        cand = latest - timedelta(hours=6 * i)
        # ECMWF AIFS +180h does not finish disseminating earlier than ~T+5h
        if (now_utc - cand) >= timedelta(hours=4, minutes=30) or i >= 1:
            out.append(cand)
    return out


def _probe_stream_complete(mirror_key: str, cycle_dt: datetime, stream: str) -> bool:
    # Check +180h first: since ECMWF publishes steps sequentially, +180h missing means incomplete
    for check_step in (180, 0):
        idx_url, _ = _build_step_urls(mirror_key, cycle_dt, stream, check_step)
        try:
            raw = _http_get_bytes(idx_url, retries=2, allow_404_fast=True)
            if not raw or len(raw) < 32:
                return False
        except Exception:
            return False
    return True


def discover_best_cycle_and_mirror(
    preferred_mirror: str,
    explicit_cycle: Optional[str] = None,
) -> Tuple[datetime, str, Optional[str]]:
    mirrors = _mirror_order(preferred_mirror)
    if explicit_cycle:
        dt = datetime.strptime(explicit_cycle.strip(), "%Y%m%d%H").replace(tzinfo=timezone.utc)
        candidates = [dt]
    else:
        candidates = _candidate_cycles(datetime.now(timezone.utc), count=6)

    oper_only_fallback: Optional[Tuple[datetime, str]] = None

    for cand in candidates:
        oper_mirror: Optional[str] = None
        wave_mirror: Optional[str] = None
        for m in mirrors:
            if oper_mirror is None and _probe_stream_complete(m, cand, "oper"):
                oper_mirror = m
            if wave_mirror is None and _probe_stream_complete(m, cand, "wave"):
                wave_mirror = m
            if oper_mirror and wave_mirror:
                return cand, oper_mirror, wave_mirror

        if oper_mirror is not None and oper_only_fallback is None:
            oper_only_fallback = (cand, oper_mirror)

    if oper_only_fallback is not None:
        return oper_only_fallback[0], oper_only_fallback[1], None

    raise RuntimeError(
        f"No complete 0..180h AIFS Single cycle found across mirrors {mirrors} "
        f"for candidates {[c.strftime('%Y-%m-%d %Hz') for c in candidates]}"
    )


def _parse_index_spans(
    index_bytes: bytes,
    wanted_params: Set[str],
    require_sfc_levtype: bool,
) -> List[Tuple[int, int]]:
    seen_offsets: Set[int] = set()
    spans: List[Tuple[int, int]] = []
    for line in index_bytes.decode("utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError:
            continue
        param = str(rec.get("param", ""))
        if param not in wanted_params:
            continue
        if require_sfc_levtype:
            levtype = str(rec.get("levtype", "sfc"))
            if levtype != "sfc":
                continue
        if "number" in rec:
            continue
        off = rec.get("_offset")
        length = rec.get("_length")
        if isinstance(off, int) and isinstance(length, int) and off >= 0 and length > 0:
            if off not in seen_offsets:
                seen_offsets.add(off)
                spans.append((off, length))

    spans.sort(key=lambda x: x[0])
    merged: List[Tuple[int, int]] = []
    for off, length in spans:
        if merged and (merged[-1][0] + merged[-1][1] == off):
            merged[-1] = (merged[-1][0], merged[-1][1] + length)
        else:
            merged.append((off, length))
    return merged


def _download_step_slice(
    mirrors: Sequence[str],
    cycle_dt: datetime,
    stream: str,
    step_h: int,
    wanted_params: Set[str],
    require_sfc: bool,
    out_path: str,
) -> bool:
    for m in mirrors:
        idx_url, grib_url = _build_step_urls(m, cycle_dt, stream, step_h)
        try:
            idx_bytes = _http_get_bytes(idx_url, retries=2, allow_404_fast=True)
            if not idx_bytes:
                continue
            spans = _parse_index_spans(idx_bytes, wanted_params, require_sfc_levtype=require_sfc)
            if not spans:
                continue
            chunks: List[bytes] = []
            for off, length in spans:
                chunk = _http_get_bytes(grib_url, byte_range=(off, length), retries=3)
                if not chunk:
                    raise IOError(f"Empty range {off}+{length} from {grib_url}")
                chunks.append(chunk)
            with open(out_path, "wb") as f:
                for ch in chunks:
                    f.write(ch)
            return True
        except Exception as exc:
            print(f"[{stream} +{step_h}h] mirror {m} note: {exc}")
            continue
    return False


def decode_grib_into_cubes(
    grib_path: str,
    step_to_idx: Dict[int, int],
    cubes: Dict[str, np.ndarray],
    target_cycle_dt: Optional[datetime] = None,
    only_fill_empty: bool = False,
) -> Optional[datetime]:
    import eccodes

    detected_cycle: Optional[datetime] = None
    with open(grib_path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                short_name = str(eccodes.codes_get(gid, "shortName"))
                if short_name not in cubes:
                    continue

                data_date = int(eccodes.codes_get(gid, "dataDate"))
                data_time = int(eccodes.codes_get(gid, "dataTime"))
                msg_cycle = datetime(
                    data_date // 10000,
                    (data_date // 100) % 100,
                    data_date % 100,
                    data_time // 100,
                    0,
                    0,
                    tzinfo=timezone.utc,
                )
                if detected_cycle is None:
                    detected_cycle = msg_cycle

                try:
                    msg_step_h = int(eccodes.codes_get(gid, "endStep"))
                except Exception:
                    raw_step = str(eccodes.codes_get(gid, "step"))
                    msg_step_h = int(raw_step.split("-")[-1])

                ref_cycle = target_cycle_dt or detected_cycle
                valid_dt = msg_cycle + timedelta(hours=msg_step_h)
                eff_step_h = int(round((valid_dt - ref_cycle).total_seconds() / 3600.0))
                if eff_step_h not in step_to_idx:
                    continue
                s_idx = step_to_idx[eff_step_h]

                if only_fill_empty and np.isfinite(cubes[short_name][s_idx]).any():
                    continue

                eccodes.codes_set(gid, "missingValue", -9999.0)
                ni = int(eccodes.codes_get(gid, "Ni"))
                nj = int(eccodes.codes_get(gid, "Nj"))
                lat_first = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                lon_first = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                j_scans_pos = int(eccodes.codes_get(gid, "jScansPositively"))

                vals = eccodes.codes_get_values(gid).reshape((nj, ni))
                if j_scans_pos:
                    j_idx = np.rint((TARGET_LATS - lat_first) / GRID_STEP).astype(int)
                else:
                    j_idx = np.rint((lat_first - TARGET_LATS) / GRID_STEP).astype(int)
                j_idx = np.clip(j_idx, 0, nj - 1)

                target_lons = np.where((lon_first >= 0.0) & (TARGET_LONS < 0.0), TARGET_LONS + 360.0, TARGET_LONS)
                i_idx = (np.rint(((target_lons - lon_first) % 360.0) / GRID_STEP).astype(int)) % ni

                sub = vals[np.ix_(j_idx, i_idx)].astype(np.float32)
                valid_mask = (sub != -9999.0) & np.isfinite(sub) & (np.abs(sub) < 1e15)

                if short_name == "tp":
                    try:
                        units = str(eccodes.codes_get(gid, "units")).strip().lower()
                    except Exception:
                        units = ""
                    if units == "m":
                        sub = sub * np.float32(1000.0)

                cubes[short_name][s_idx] = np.where(valid_mask, sub, np.nan)
            finally:
                eccodes.codes_release(gid)
    return detected_cycle


def _fallback_ecmwf_opendata_client(
    mirror: str,
    cycle_dt: datetime,
    step_to_idx: Dict[int, int],
    cubes: Dict[str, np.ndarray],
    tmpdir: str,
) -> None:
    from ecmwf.opendata import Client

    src = "aws" if mirror == "gcs" else mirror
    client = Client(source=src, model="aifs-single", resol="0p25")
    cycle_date = cycle_dt.strftime("%Y-%m-%d")
    cycle_hour = cycle_dt.hour

    atm_grib = os.path.join(tmpdir, "fallback_atm.grib2")
    client.retrieve(
        date=cycle_date,
        time=cycle_hour,
        stream="oper",
        type="fc",
        levtype="sfc",
        step=STEPS_HOURS,
        param=list(CORE_ATM_PARAMS),
        target=atm_grib,
    )
    decode_grib_into_cubes(atm_grib, step_to_idx, cubes, target_cycle_dt=cycle_dt)

    wav_grib = os.path.join(tmpdir, "fallback_wav.grib2")
    try:
        client.retrieve(
            date=cycle_date,
            time=cycle_hour,
            stream="wave",
            type="fc",
            step=STEPS_HOURS,
            param=["swh", "mwp", "mwd"],
            target=wav_grib,
        )
        decode_grib_into_cubes(wav_grib, step_to_idx, cubes, target_cycle_dt=cycle_dt)
    except Exception as exc:
        print(f"Fallback wave client note: {exc}")


def fetch_live_aifs_cubes(
    mirror: str,
    workers: int = 10,
    explicit_cycle: Optional[str] = None,
) -> Tuple[datetime, Dict[str, np.ndarray], bool, str]:
    t0 = time.monotonic()
    step_to_idx = {h: idx for idx, h in enumerate(STEPS_HOURS)}
    cubes: Dict[str, np.ndarray] = {k: _empty_cube() for k in ALL_CUBE_KEYS}

    cycle_dt, oper_primary, wave_primary = discover_best_cycle_and_mirror(mirror, explicit_cycle)
    oper_mirrors = [oper_primary] + [m for m in _mirror_order(mirror) if m != oper_primary]
    wave_start = wave_primary or oper_primary
    wave_mirrors = [wave_start] + [m for m in _mirror_order(mirror) if m != wave_start]

    # Throttle parallel connections slightly if hitting ECMWF portal directly
    eff_workers = min(workers, 6) if oper_primary == "ecmwf" else workers
    print(
        f"Selected complete AIFS cycle {cycle_dt.strftime('%Y-%m-%d %Hz')} "
        f"(oper={oper_primary}, wave={wave_primary or 'partial/backfill'}, workers={eff_workers})"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Parallel byte-range fetch for AIFS Single Atmosphere (oper)
        atm_wanted = set(ATM_PARAMS)
        atm_paths: Dict[int, str] = {
            h: os.path.join(tmpdir, f"oper_{h:03d}.grib2") for h in STEPS_HOURS
        }
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as ex:
            futs = {
                ex.submit(
                    _download_step_slice,
                    oper_mirrors,
                    cycle_dt,
                    "oper",
                    h,
                    atm_wanted,
                    True,
                    atm_paths[h],
                ): h
                for h in STEPS_HOURS
            }
            oper_ok = sum(1 for fut in concurrent.futures.as_completed(futs) if fut.result())

        for h in STEPS_HOURS:
            if os.path.exists(atm_paths[h]):
                decode_grib_into_cubes(atm_paths[h], step_to_idx, cubes, target_cycle_dt=cycle_dt)

        # Fallback to cycle-pinned ecmwf-opendata only if direct index layout failed
        if oper_ok < len(STEPS_HOURS) - 2:
            print(f"Direct index fetch got {oper_ok}/{len(STEPS_HOURS)} oper steps; running pinned client fallback...")
            _fallback_ecmwf_opendata_client(oper_primary, cycle_dt, step_to_idx, cubes, tmpdir)

        for core_key in CORE_ATM_PARAMS:
            valid_steps = int(np.isfinite(cubes[core_key]).any(axis=(1, 2)).sum())
            if valid_steps < len(STEPS_HOURS) - 2:
                raise RuntimeError(
                    f"Incomplete AIFS atmosphere cube for {core_key}: only {valid_steps}/{len(STEPS_HOURS)} valid steps"
                )

        # 2. Parallel byte-range fetch for AIFS Single Wave (wave)
        wave_wanted = set(WAVE_PARAMS)
        wav_paths: Dict[int, str] = {
            h: os.path.join(tmpdir, f"wave_{h:03d}.grib2") for h in STEPS_HOURS
        }
        wave_workers = min(workers, 6) if wave_start == "ecmwf" else workers
        with concurrent.futures.ThreadPoolExecutor(max_workers=wave_workers) as ex:
            wfuts = {
                ex.submit(
                    _download_step_slice,
                    wave_mirrors,
                    cycle_dt,
                    "wave",
                    h,
                    wave_wanted,
                    False,
                    wav_paths[h],
                ): h
                for h in STEPS_HOURS
            }
            wave_ok = sum(1 for fut in concurrent.futures.as_completed(wfuts) if fut.result())

        for h in STEPS_HOURS:
            if os.path.exists(wav_paths[h]):
                decode_grib_into_cubes(wav_paths[h], step_to_idx, cubes, target_cycle_dt=cycle_dt)

        # If wave dissemination trailed atmosphere on the newest cycle, backfill missing valid times from cycle - 6h
        missing_wave_steps = [
            h for idx, h in enumerate(STEPS_HOURS) if not np.isfinite(cubes["swh"][idx]).any()
        ]
        if missing_wave_steps:
            prev_cycle = cycle_dt - timedelta(hours=6)
            backfill_source_steps = [h + 6 for h in missing_wave_steps if (h + 6) <= 180]
            if backfill_source_steps:
                print(
                    f"Backfilling {len(backfill_source_steps)} wave steps from prior cycle "
                    f"{prev_cycle.strftime('%Y-%m-%d %Hz')}..."
                )
                bf_paths: Dict[int, str] = {
                    sh: os.path.join(tmpdir, f"wave_bf_{sh:03d}.grib2") for sh in backfill_source_steps
                }
                with concurrent.futures.ThreadPoolExecutor(max_workers=wave_workers) as ex:
                    list(
                        ex.map(
                            lambda sh: _download_step_slice(
                                wave_mirrors,
                                prev_cycle,
                                "wave",
                                sh,
                                wave_wanted,
                                False,
                                bf_paths[sh],
                            ),
                            backfill_source_steps,
                        )
                    )
                for sh in backfill_source_steps:
                    if os.path.exists(bf_paths[sh]):
                        decode_grib_into_cubes(
                            bf_paths[sh],
                            step_to_idx,
                            cubes,
                            target_cycle_dt=cycle_dt,
                            only_fill_empty=True,
                        )

    has_waves = bool(np.isfinite(cubes["swh"]).any())
    elapsed = time.monotonic() - t0
    print(
        f"Fetched & decoded AIFS {cycle_dt.strftime('%Y-%m-%d %Hz')} in {elapsed:.1f}s "
        f"(oper_steps={oper_ok}/{len(STEPS_HOURS)}, wave_steps={wave_ok}/{len(STEPS_HOURS)}, has_waves={has_waves})"
    )
    return cycle_dt, cubes, has_waves, oper_primary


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


def _reference_wave_grid(swh_cube: np.ndarray) -> np.ndarray:
    for s_idx in range(swh_cube.shape[0]):
        if np.isfinite(swh_cube[s_idx]).any():
            return swh_cube[s_idx]
    return swh_cube[0]


def _is_gulf_basin(lat: float, lon: float) -> bool:
    if lat >= 30.8 or lon > -80.35:
        return False
    if lon <= -83.5:
        return True
    if lat < 25.25:
        keys_spine_lat = (
            24.55 + max(0.0, (lon - (-81.80))) * 0.45
            if lon >= -81.80
            else 24.55
        )
        return lat > keys_spine_lat or lon < -81.85
    fl_spine_lon = -80.95 - max(0.0, lat - 25.5) * 0.34
    return lon < fl_spine_lon


def _nearest_wet_wave_cell(swh2d: np.ndarray, lat: float, lon: float) -> Optional[Tuple[int, int]]:
    r_center = max(0, min(N_LAT - 1, int(round((lat - LAT_MIN) / GRID_STEP))))
    c_center = max(0, min(N_LON - 1, int(round((lon - LON_MIN) / GRID_STEP))))
    is_gulf = _is_gulf_basin(lat, lon)
    candidates = []
    # Search up to 3 grid cells (~0.75 deg = ~45 NM) by radial distance with seaward tie-break
    for dr in range(-3, 4):
        for dc in range(-3, 4):
            dist2 = dr * dr + dc * dc
            if dist2 > 10:
                continue
            seaward_bias = (dc * 0.01 + dr * 0.005) if is_gulf else (-dc * 0.01 + dr * 0.005)
            candidates.append((dist2 + seaward_bias, dr, dc))
    candidates.sort(key=lambda item: item[0])
    for _, dr, dc in candidates:
        rr = r_center + dr
        cc = c_center + dc
        if 0 <= rr < N_LAT and 0 <= cc < N_LON:
            val = float(swh2d[rr, cc])
            if math.isfinite(val) and 0.01 <= val <= 35.0:
                return (rr, cc)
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


def _atomic_write_json(path: str, payload: Any, indent: Optional[int] = None) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        if indent is not None:
            json.dump(payload, f, indent=indent)
        else:
            json.dump(payload, f, separators=(",", ":"))
    os.replace(tmp_path, path)


def export_static_json_tree(
    out_dir: str,
    cycle_dt: datetime,
    cubes: Dict[str, np.ndarray],
    has_waves: bool,
    source_mirror: str = "aws",
) -> Dict[str, int]:
    os.makedirs(os.path.join(out_dir, "stations"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "strips"), exist_ok=True)

    cycle_iso = cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    cycle_ms = int(cycle_dt.timestamp() * 1000)

    # Detect cloud cover scale (0..1 vs 0..100)
    tcc_finite = cubes["tcc"][np.isfinite(cubes["tcc"])]
    tcc_scale = 100.0 if (tcc_finite.size > 0 and float(np.nanmax(tcc_finite)) <= 1.05) else 1.0

    ref_swh = _reference_wave_grid(cubes["swh"]) if has_waves else None

    # 1. Write 27 Pre-Interpolated Preset Station Files
    for spot_id, slat, slon in PRESET_STATIONS:
        wet_rc = _nearest_wet_wave_cell(ref_swh, slat, slon) if ref_swh is not None else None
        series = []
        prev_tp = 0.0
        prev_tp_step_h = 0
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
                if step_h > 0:
                    window_h = max(6.0, float(step_h - prev_tp_step_h))
                    delta_mm = max(0.0, tp_raw - prev_tp)
                    mm_per_hr = delta_mm / window_h
                else:
                    mm_per_hr = 0.0
                prev_tp = max(prev_tp, tp_raw)
                prev_tp_step_h = step_h
                pop_pct = (
                    85 if mm_per_hr >= 2.0 else
                    65 if mm_per_hr >= 0.7 else
                    42 if mm_per_hr >= 0.18 else
                    20 if mm_per_hr > 0.02 else 5
                )

            entry: Dict[str, Any] = {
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
                for bk in LONG_SWELL_BANDS:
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
            "spotId": spot_id,
            "cycle": cycle_iso,
            "lat": slat,
            "lon": slon,
            "series": series,
        }
        _atomic_write_json(os.path.join(out_dir, "stations", f"{spot_id}.json"), payload)

    # 2. Write 23 One-Degree Latitude Strip Files (lat_23.json .. lat_45.json) for Custom Chart Pins
    # Vectorized pre-quantization across full (31, 89, 71) cubes
    u_cube = cubes["10u"]
    v_cube = cubes["10v"]
    t_cube = cubes["2t"]
    p_cube = cubes["msl"]

    u10_q = np.where(np.isfinite(u_cube), np.rint(u_cube * 19.43844), 0.0).astype(np.int32)
    v10_q = np.where(np.isfinite(v_cube), np.rint(v_cube * 19.43844), 0.0).astype(np.int32)

    t_c = np.where(t_cube > 160.0, t_cube - 273.15, t_cube)
    t_f10 = np.rint((t_c * (9.0 / 5.0) + 32.0) * 10.0)
    tmp10_q = np.where(np.isfinite(t_cube), t_f10, 660.0).astype(np.int32)

    p_hpa = np.where(p_cube > 2000.0, p_cube / 100.0, p_cube)
    p10_q = np.where(np.isfinite(p_cube), np.rint(p_hpa * 10.0), 10160.0).astype(np.int32)

    swh_cube = cubes["swh"]
    mwp_cube = cubes["mwp"]
    mwd_cube = cubes["mwd"]
    if has_waves:
        wet_mask = np.isfinite(swh_cube) & (swh_cube >= 0.01) & (swh_cube <= 35.0)
        mwp_ok = np.isfinite(mwp_cube) & (mwp_cube >= 1.5) & (mwp_cube <= 28.0)
        mwd_ok = np.isfinite(mwd_cube) & (mwd_cube >= 0.0) & (mwd_cube <= 360.0)

        swh100_q = np.where(wet_mask, np.rint(swh_cube * 328.084), -1.0).astype(np.int32)
        mwp10_q = np.where(wet_mask, np.where(mwp_ok, np.rint(mwp_cube * 10.0), 75.0), -1.0).astype(np.int32)
        mwd_mod = np.mod(np.rint(np.where(mwd_ok, mwd_cube, 0.0)).astype(np.int32), 360)
        mwd_q = np.where(wet_mask & mwd_ok, mwd_mod, -1).astype(np.int32)
    else:
        swh100_q = np.full_like(u10_q, -1)
        mwp10_q = np.full_like(u10_q, -1)
        mwd_q = np.full_like(u10_q, -1)

    strip_count = 0
    for lat_band in range(23, 46):
        band_min = max(LAT_MIN, float(lat_band))
        band_max = min(LAT_MAX, float(lat_band + 1))
        if band_min > band_max + 1e-6:
            continue
        r_start = int(round((band_min - LAT_MIN) / GRID_STEP))
        r_end = int(round((band_max - LAT_MIN) / GRID_STEP))
        r_slice = slice(r_start, r_end + 1)
        lats = [round(LAT_MIN + r * GRID_STEP, 2) for r in range(r_start, r_end + 1)]

        band_lon_min = -98.0 if lat_band <= 31 else -83.5
        c_start = max(0, int(round((band_lon_min - LON_MIN) / GRID_STEP)))
        c_slice = slice(c_start, N_LON)
        actual_lon_min = round(LON_MIN + c_start * GRID_STEP, 2)
        band_n_lon = N_LON - c_start

        steps_payload = []
        for s_idx, step_h in enumerate(STEPS_HOURS):
            t_ms = cycle_ms + step_h * 3_600_000
            steps_payload.append({
                "t": t_ms,
                "u10": u10_q[s_idx, r_slice, c_slice].ravel().tolist(),
                "v10": v10_q[s_idx, r_slice, c_slice].ravel().tolist(),
                "tmp10": tmp10_q[s_idx, r_slice, c_slice].ravel().tolist(),
                "p10": p10_q[s_idx, r_slice, c_slice].ravel().tolist(),
                "swh100": swh100_q[s_idx, r_slice, c_slice].ravel().tolist(),
                "mwp10": mwp10_q[s_idx, r_slice, c_slice].ravel().tolist(),
                "mwd": mwd_q[s_idx, r_slice, c_slice].ravel().tolist(),
            })

        strip_obj = {
            "v": 1,
            "band": lat_band,
            "cycle": cycle_iso,
            "lats": lats,
            "lonMin": actual_lon_min,
            "lonStep": GRID_STEP,
            "nLon": band_n_lon,
            "steps": steps_payload,
        }
        _atomic_write_json(os.path.join(out_dir, "strips", f"lat_{lat_band}.json"), strip_obj)
        strip_count += 1

    # 3. Write meta.json last as atomic commit marker
    meta_obj = {
        "schemaVersion": 1,
        "model": "ecmwf-aifs-single-v2",
        "sourceMirror": source_mirror,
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
    _atomic_write_json(os.path.join(out_dir, "meta.json"), meta_obj, indent=2)

    total_bytes = sum(
        os.path.getsize(os.path.join(r, fn))
        for r, _, fs in os.walk(out_dir)
        for fn in fs
        if not fn.endswith(".tmp")
    )
    return {
        "stations": len(PRESET_STATIONS),
        "strips": strip_count,
        "total_bytes": total_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Slice US East Coast ECMWF AIFS + AIFS Single Wave to static JSON")
    parser.add_argument("--out-dir", default="dist/v1", help="Output directory for v1 static JSON tree")
    parser.add_argument("--mirror", default=os.environ.get("ECMWF_MIRROR", "aws"), help="aws, gcs, or ecmwf")
    parser.add_argument("--workers", type=int, default=10, help="Concurrent HTTP byte-range worker threads")
    parser.add_argument("--cycle", default=None, help="Optional explicit UTC cycle YYYYMMDDHH (e.g. 2026122100)")
    args = parser.parse_args()

    cycle_dt, cubes, has_waves, used_mirror = fetch_live_aifs_cubes(
        mirror=args.mirror,
        workers=max(1, min(20, args.workers)),
        explicit_cycle=args.cycle,
    )
    stats = export_static_json_tree(args.out_dir, cycle_dt, cubes, has_waves, source_mirror=used_mirror)
    print(
        f"Sliced cycle {cycle_dt.isoformat()} via {used_mirror} (waves={has_waves}): "
        f"{stats['stations']} stations + {stats['strips']} 1-deg strips "
        f"({stats['total_bytes'] / 1024:.1f} KB total)"
    )


if __name__ == "__main__":
    main()
