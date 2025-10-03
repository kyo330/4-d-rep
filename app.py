import io
import gzip
from pathlib import Path
import json
import re
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.components.v1 import html as st_html

# =========================
# Page config
# =========================
st.set_page_config(page_title="HLMA Lightning — Clusters + Storm Paths + Time", layout="wide")
st.title("⚡ HLMA Lightning — 4D (x,y,z,t) + 🌪️ Storm Reports")
st.caption("Upload HLMA .dat/.dat.gz for lightning and an optional storm CSV. Lightning is clustered or animated over time; storms overlay as paths with start/end markers.")

# =========================
# Helpers
# =========================

def _is_gz(bytes_buf: bytes) -> bool:
    return len(bytes_buf) >= 2 and bytes_buf[0] == 0x1F and bytes_buf[1] == 0x8B

def _open_text_from_upload(uploaded) -> io.StringIO:
    raw = uploaded.read()
    if _is_gz(raw) or str(uploaded.name).lower().endswith(".gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
            text = gz.read().decode("utf-8", errors="replace")
    else:
        text = raw.decode("utf-8", errors="replace")
    return io.StringIO(text)

def _read_hlma_block(text: str) -> pd.DataFrame | None:
    """
    HLMA export format:
      - header block
      - a sentinel line: *** data ***
      - numeric rows (typically 8 columns): time_uts lat lon alt_m chi2 nstations p_dbw mask
    Keep only numeric rows after sentinel, skip literal '...'.
    """
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if '*** data ***' in ln.lower():
            start = i + 1
            break
    if start is None:
        return None  # indicates "not HLMA block format"

    num_line = re.compile(r'^\s*[+-]?\d')
    data_lines = []
    for ln in lines[start:]:
        s = ln.strip()
        if not s or s == '...':
            continue
        if not num_line.match(s):
            continue
        data_lines.append(ln)

    if not data_lines:
        return pd.DataFrame()

    try:
        df = pd.read_csv(
            io.StringIO("\n".join(data_lines)),
            sep=r"\s+",
            engine="python",
            header=None,
            on_bad_lines="skip",
            skip_blank_lines=True,
        )
    except TypeError:
        # pandas < 1.4 fallback
        df = pd.read_csv(
            io.StringIO("\n".join(data_lines)),
            sep=r"\s+",
            engine="python",
            header=None,
            error_bad_lines=False,
            warn_bad_lines=False,
            skip_blank_lines=True,
        )

    if df.shape[1] == 8:
        df.columns = ["time_uts", "lat", "lon", "alt_m", "chi2", "nstations", "p_dbw", "mask"]
    else:
        df.columns = [f"col_{i}" for i in range(df.shape[1])]
        if df.shape[1] >= 4:
            df = df.rename(columns={
                df.columns[0]: "time_uts",
                df.columns[1]: "lat",
                df.columns[2]: "lon",
                df.columns[3]: "alt_m",
            })
    return df

def _generic_parse(text: str) -> pd.DataFrame:
    """Rugged parser for arbitrary .dat: strip comments, try multiple strategies, never crash."""
    data_lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not data_lines:
        return pd.DataFrame()

    try:
        df = pd.read_csv(
            io.StringIO("\n".join(data_lines)),
            sep=None,
            engine="python",
            header=None,
            on_bad_lines="skip",
            skip_blank_lines=True,
        )
    except TypeError:
        try:
            df = pd.read_csv(
                io.StringIO("\n".join(data_lines)),
                sep=None,
                engine="python",
                header=None,
                error_bad_lines=False,
                warn_bad_lines=False,
                skip_blank_lines=True,
            )
        except Exception:
            df = None
    except Exception:
        df = None

    if df is None or df.empty:
        try:
            df = pd.read_csv(
                io.StringIO("\n".join(data_lines)),
                sep=r"\s+|,",
                engine="python",
                header=None,
                on_bad_lines="skip",
                skip_blank_lines=True,
            )
        except TypeError:
            try:
                df = pd.read_csv(
                    io.StringIO("\n".join(data_lines)),
                    sep=r"\s+|,",
                    engine="python",
                    header=None,
                    error_bad_lines=False,
                    warn_bad_lines=False,
                    skip_blank_lines=True,
                )
            except Exception:
                df = None
        except Exception:
            df = None

    if df is None or df.empty:
        splitter = re.compile(r"[, \t]+")
        rows, widths = [], []
        for ln in data_lines:
            parts = [p for p in splitter.split(ln.strip()) if p != ""]
            if parts:
                rows.append(parts)
                widths.append(len(parts))
        if not rows:
            return pd.DataFrame()
        most_w = Counter(widths).most_common(1)[0][0]
        fixed = []
        for parts in rows:
            if len(parts) < most_w:
                parts += [""] * (most_w - len(parts))
            elif len(parts) > most_w:
                parts = parts[:most_w]
            fixed.append(parts)
        df = pd.DataFrame(fixed)

    if df.columns.dtype == "int64" or any(isinstance(c, (int, np.integer)) for c in df.columns):
        df.columns = [f"col_{i}" for i in range(df.shape[1])]
    return df

def _read_dat_to_df(uploaded) -> pd.DataFrame:
    """
    Unified, non-crashy entry point:
      1) Try HLMA-aware block reader (*** data ***).
      2) Else, generic robust parser.
    """
    sio = _open_text_from_upload(uploaded)
    text = sio.getvalue()

    df = _read_hlma_block(text)
    if df is None:
        df = _generic_parse(text)

    if df.empty:
        return df

    df.columns = [
        f"col_{i}" if (str(c).strip() == "" or str(c).lower().startswith("unnamed")) else str(c)
        for i, c in enumerate(df.columns)
    ]
    return df

def _coerce_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")

def _lon_wrap(lon: pd.Series) -> pd.Series:
    """Wrap longitudes to [-180, 180] if they look like [0, 360]."""
    s = lon.copy()
    if s.max(skipna=True) > 180 and s.min(skipna=True) >= 0:
        s = ((s + 180) % 360) - 180
    return s

# -------- Time helpers (NEW) --------
def _infer_datetime_series(s: pd.Series) -> pd.Series:
    """
    Coerce mixed/unknown time column to UTC datetimes.
    Handles:
      - Unix seconds (>=1e9)
      - Unix milliseconds (>=1e12)
      - ISO-like strings or general parseable strings
    Returns a pandas datetime64[ns, UTC] series (NaT if unknown).
    """
    s_num = pd.to_numeric(s, errors="coerce")
    if s_num.notna().any():
        ms_mask = s_num >= 1_000_000_000_000
        sec_mask = (s_num >= 1_000_000_000) & ~ms_mask
        dt = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")
        if sec_mask.any():
            dt.loc[sec_mask] = pd.to_datetime(s_num.loc[sec_mask], unit="s", utc=True)
        if ms_mask.any():
            dt.loc[ms_mask] = pd.to_datetime(s_num.loc[ms_mask], unit="ms", utc=True)
        if dt.isna().any():
            leftover = s[dt.isna()].astype(str)
            dt.loc[dt.isna()] = pd.to_datetime(leftover, errors="coerce", utc=True)
        return dt
    return pd.to_datetime(s.astype(str), errors="coerce", utc=True)

def _iso8601_period_from_seconds(n: int) -> str:
    n = max(1, int(n))
    return f"PT{n}S"

# =========================
# Sidebar — Uploaders
# =========================
with st.sidebar:
    st.header("1) Upload HLMA .dat / .dat.gz")
    up_dat = st.file_uploader("Choose a .dat or .dat.gz file", type=["dat", "gz"], accept_multiple_files=False)

    st.header("2) Upload storm report CSV (optional)")
    up_csv = st.file_uploader("CSV with storm paths (BEGIN_/END_ columns)", type=["csv"], accept_multiple_files=False)
    st.caption("Needs: BEGIN_LAT/LON, END_LAT/LON (e.g., SPC tornado reports). Other fields are optional.")

if up_dat is None:
    st.info("Upload an HLMA .dat/.dat.gz file to start. Then add a storm report CSV to overlay.")
    st.stop()

# =========================
# Parse HLMA .dat
# =========================
raw_df = _read_dat_to_df(up_dat)

# Guess lat/lon defaults
if set(["lat", "lon"]).issubset(raw_df.columns):
    lat_default, lon_default = "lat", "lon"
else:
    lat_default = None
    lon_default = None
    for c in raw_df.columns:
        s = pd.to_numeric(raw_df[c], errors="coerce")
        if s.notna().mean() < 0.8:
            continue
        mn, mx = float(s.min()), float(s.max())
        if lat_default is None and -90.5 <= mn <= 90.5 and -90.5 <= mx <= 90.5:
            lat_default = c
        if lon_default is None and -180.5 <= mn <= 360.5 and -180.5 <= mx <= 360.5:
            lon_default = c
    if lat_default is None and len(raw_df.columns) >= 2:
        lat_default = raw_df.columns[1]
    if lon_default is None and len(raw_df.columns) >= 3:
        lon_default = raw_df.columns[2]

with st.sidebar:
    col_options = list(raw_df.columns.astype(str))
    lat_col = st.selectbox("Latitude column", options=col_options,
                           index=(col_options.index(lat_default) if lat_default in col_options else 0))
    lon_col = st.selectbox("Longitude column", options=col_options,
                           index=(col_options.index(lon_default) if lon_default in col_options else min(1, len(col_options)-1)))
    alt_candidates = [c for c in raw_df.columns if c.lower() in {"alt", "alt_m", "altitude", "altitude_m"}]
    alt_default = alt_candidates[0] if alt_candidates else None
    alt_col = st.selectbox("Altitude column (optional)", options=["(none)"] + col_options,
                           index=(0 if alt_default is None else (col_options.index(alt_default)+1)))
    time_candidates = [c for c in raw_df.columns if c.lower() in {"time", "time_uts", "time_sec", "t", "timestamp", "datetime"}]
    time_default = time_candidates[0] if time_candidates else None
    time_col = st.selectbox("Time column (optional)", options=["(none)"] + col_options,
                            index=(0 if time_default is None else (col_options.index(time_default)+1)))

# Clean lightning data
work_df = raw_df.copy()
work_df[lat_col] = _coerce_numeric(work_df[lat_col])
work_df[lon_col] = _coerce_numeric(work_df[lon_col])
if alt_col != "(none)":
    work_df[alt_col] = _coerce_numeric(work_df[alt_col])
else:
    work_df["altitude_m"] = np.nan
    alt_col = "altitude_m"
work_df[lon_col] = _lon_wrap(work_df[lon_col])
work_df = work_df[np.isfinite(work_df[lat_col]) & np.isfinite(work_df[lon_col])].copy()

if work_df.empty:
    st.error("No valid latitude/longitude rows found after parsing.")
    st.stop()

# =========================
# HLMA Filters
# =========================
with st.sidebar:
    st.header("3) Filters (Lightning)")
    lat_min = float(np.nanmin(work_df[lat_col])); lat_max = float(np.nanmax(work_df[lat_col]))
    lon_min = float(np.nanmin(work_df[lon_col])); lon_max = float(np.nanmax(work_df[lon_col]))
    lat_rng = st.slider("Latitude range", min_value=lat_min, max_value=lat_max, value=(lat_min, lat_max))
    lon_rng = st.slider("Longitude range", min_value=lon_min, max_value=lon_max, value=(lon_min, lon_max))

    alt_rng = None
    if work_df[alt_col].notna().any():
        a_min = float(np.nanmin(work_df[alt_col])); a_max = float(np.nanmax(work_df[alt_col]))
        if a_min != a_max:
            alt_rng = st.slider("Altitude range (units as in file)", min_value=a_min, max_value=a_max, value=(a_min, a_max))

flt = (work_df[lat_col].between(lat_rng[0], lat_rng[1])) & (work_df[lon_col].between(lon_rng[0], lon_rng[1]))
if alt_rng is not None:
    flt &= work_df[alt_col].between(alt_rng[0], alt_rng[1])

plot_df = work_df.loc[flt, [lat_col, lon_col, alt_col] + ([time_col] if time_col != "(none)" else [])].copy()
plot_df.rename(columns={lat_col: "lat", lon_col: "lon", alt_col: "alt"}, inplace=True)

# =========================
# Time playback controls (NEW)
# =========================
with st.sidebar:
    st.header("4) Time playback (optional)")
    has_time = (time_col != "(none)") and (time_col in work_df.columns)

    if has_time:
        animate_enabled = st.checkbox("Animate time (4D view)", value=True)
        step_seconds   = int(st.number_input("Step size (seconds per frame)", min_value=1, max_value=3600, value=60))
        speed_ms       = int(st.number_input("Playback speed (ms per frame)", min_value=50, max_value=5000, value=200))
        trail_seconds  = int(st.number_input("Trail duration (seconds)", min_value=0, max_value=3600*6, value=300))
    else:
        animate_enabled = False
        step_seconds   = 60
        speed_ms       = 200
        trail_seconds  = 300
        st.caption("Pick a time column above to enable animation (or leave off to keep static view).")

# Normalize time to ISO 8601 UTC if present and animation is enabled
plot_df["t_iso"] = pd.NaT
if has_time:
    dt_series = _infer_datetime_series(work_df.loc[flt, time_col])
    plot_df.loc[:, "t_iso"] = dt_series.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    # keep rows with valid time for animation mode; static still uses all points
    plot_df_anim = plot_df[~plot_df["t_iso"].isna()].copy()
else:
    plot_df_anim = pd.DataFrame(columns=list(plot_df.columns) + ["t_iso"])

# =========================
# Storm CSV (optional)
# =========================
storm_rows = []
if up_csv is not None:
    try:
        sdf = pd.read_csv(up_csv)
        req = {"BEGIN_LAT","BEGIN_LON","END_LAT","END_LON"}
        if not req.issubset(set(sdf.columns)):
            st.warning("Storm CSV missing required columns: BEGIN_LAT, BEGIN_LON, END_LAT, END_LON.")
        else:
            def safe_str(x):
                try:
                    return "" if (pd.isna(x)) else str(x)
                except Exception:
                    return ""
            for _, r in sdf.iterrows():
                try:
                    b_lat = float(r["BEGIN_LAT"]); b_lon = float(r["BEGIN_LON"])
                    e_lat = float(r["END_LAT"]);   e_lon = float(r["END_LON"])
                except Exception:
                    continue
                meta = {
                    "ef": safe_str(r.get("TOR_F_SCALE","")),
                    "len": safe_str(r.get("TOR_LENGTH","")),
                    "wid": safe_str(r.get("TOR_WIDTH","")),
                    "wfo": safe_str(r.get("WFO","")),
                    "state": safe_str(r.get("STATE_ABBR","")),
                    "begin_loc": safe_str(r.get("BEGIN_LOCATION","")),
                    "end_loc": safe_str(r.get("END_LOCATION","")),
                    "begin_time": safe_str(r.get("BEGIN_TIME","")),
                    "end_date": safe_str(r.get("END_DATE","")),
                    "end_time": safe_str(r.get("END_TIME","")),
                    "narr": safe_str(r.get("EVENT_NARRATIVE",""))
                }
                storm_rows.append({
                    "b_lat": b_lat, "b_lon": b_lon,
                    "e_lat": e_lat, "e_lon": e_lon,
                    "meta": meta
                })
    except Exception as e:
        st.warning(f"Could not read storm CSV: {e}")

st.success(f"Lightning parsed: {len(work_df):,} rows • Plotted: {len(plot_df):,} • Storm paths: {len(storm_rows)}")

# =========================
# Map (Leaflet with clustered lightning or time animation)
# =========================
if plot_df.empty and not storm_rows:
    st.warning("Nothing to plot yet. Adjust filters or upload a storm CSV.")
else:
    # Build data for JS
    if animate_enabled and not plot_df_anim.empty:
        lightning_records = plot_df_anim[["lat", "lon", "alt", "t_iso"]].to_dict(orient="records")
        has_time_js = True
        tmin = pd.to_datetime(plot_df_anim["t_iso"]).min()
        tmax = pd.to_datetime(plot_df_anim["t_iso"]).max()
        time_interval = f"{tmin.strftime('%Y-%m-%dT%H:%M:%SZ')}/{tmax.strftime('%Y-%m-%dT%H:%M:%SZ')}"
        period_iso = _iso8601_period_from_seconds(step_seconds)
        duration_iso = _iso8601_period_from_seconds(trail_seconds)
    else:
        # static mode data: keep full plot_df (t_iso may be NaN)
        lightning_records = plot_df[["lat", "lon", "alt", "t_iso"]].to_dict(orient="records")
        has_time_js = False
        time_interval = ""
        period_iso = _iso8601_period_from_seconds(step_seconds)
        duration_iso = _iso8601_period_from_seconds(trail_seconds)

    lightning_json = json.dumps(lightning_records)
    storm_json = json.dumps(storm_rows)

    html = f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Leaflet 4D Lightning Map</title>

  <!-- Leaflet core -->
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>

  <!-- MarkerCluster (for static mode) -->
  <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.css" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.Default.css" />
  <script src="https://unpkg.com/leaflet.markercluster@1.5.3/dist/leaflet.markercluster.js"></script>

  <!-- TimeDimension -->
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet.timedimension/1.1.0/leaflet.timedimension.control.min.css" />
  <script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet.timedimension/1.1.0/leaflet.timedimension.min.js"></script>

  <style>
    html, body, #map {{ height: 740px; margin: 0; padding: 0; }}
    .legend {{
      position: absolute; bottom: 16px; left: 16px; z-index: 500;
      background: rgba(255,255,255,0.97); padding:10px 12px; border-radius:8px; box-shadow:0 2px 6px rgba(0,0,0,0.2);
      font: 12px/1.2 system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; min-width: 240px;
    }}
    .legend h4 {{ margin:0 0 6px 0; font-size: 13px; }}
    .legend-item {{ display:flex; align-items:center; gap:8px; margin:4px 0; }}
    .dot {{ width:12px; height:12px; border-radius:50%; border:1px solid rgba(0,0,0,0.25); display:inline-block; }}
    .dot.low {{ background:#ffe633; }}
    .dot.med {{ background:#ffc300; }}
    .dot.high {{ background:#ff5733; }}
    .dot.extreme {{ background:#c70039; }}
    .line {{ width:22px; height:4px; background:#2e7d32; border:1px solid rgba(0,0,0,0.25); }}
    .layers-box {{
      position:absolute; top: 12px; left: 12px; z-index:600;
      background: rgba(255,255,255,0.96); padding:8px 10px; border-radius:8px; box-shadow:0 1px 4px rgba(0,0,0,0.2);
      font: 12px/1.2 system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
    }}
    .layers-box label {{ display:block; margin:4px 0; }}
    .dot-icon {{ display:inline-block; width:12px; height:12px; }}
    .leaflet-div-icon {{ background: transparent; border: none; }}
  </style>
</head>
<body>
  <div id="map"></div>

  <div class="layers-box">
    <label><input type="checkbox" id="toggleLightning" checked> Show lightning</label>
    <label><input type="checkbox" id="toggleStorms" {"checked" if len(storm_rows)>0 else ""}> Show storm reports</label>
    {"<div style='margin-top:6px;'><em>Animation enabled</em></div>" if has_time_js else "<div style='margin-top:6px;'><em>Static mode (no/disabled time)</em></div>"}
  </div>

  <div class="legend" id="legend">
    <h4>Legend</h4>
    <div class="legend-item"><span class="dot low"></span> <span>&lt; 12 km</span></div>
    <div class="legend-item"><span class="dot med"></span> <span>12–14 km</span></div>
    <div class="legend-item"><span class="dot high"></span> <span>14–16 km</span></div>
    <div class="legend-item"><span class="dot extreme"></span> <span>&gt; 16 km</span></div>
    <div class="legend-item"><span class="line"></span> <span>Storm path (begin→end)</span></div>
  </div>

  <script>
    // Injected data & params
    const points = {json.dumps(lightning_records)};
    const storms = {json.dumps(storm_rows)};
    const HAS_TIME = {str(has_time_js).lower()};
    const TIME_INTERVAL = "{time_interval}";
    const PERIOD_ISO = "{period_iso}";
    const DURATION_ISO = "{duration_iso}";
    const SPEED_MS = {speed_ms};

    function mean(arr){{ return arr.reduce((a,b)=>a+b,0)/Math.max(1,arr.length); }}
    function tierForAlt(a){{
      if (a < 12000) return 'low';
      if (a < 14000) return 'med';
      if (a < 16000) return 'high';
      return 'extreme';
    }}
    function colorForTier(t){{
      if (t==='low') return '#ffe633';
      if (t==='med') return '#ffc300';
      if (t==='high') return '#ff5733';
      return '#c70039';
    }}
    function safe(x){{ return (x===null || x===undefined) ? "" : String(x); }}

    // Initial center
    var lats=[], lons=[];
    for (var i=0;i<points.length;i++){{ if(!isNaN(points[i].lat)) lats.push(Number(points[i].lat)); if(!isNaN(points[i].lon)) lons.push(Number(points[i].lon)); }}
    if (lats.length===0 && storms.length>0){{
      for (var i=0;i<storms.length;i++){{ lats.push(Number(storms[i].b_lat), Number(storms[i].e_lat)); lons.push(Number(storms[i].b_lon), Number(storms[i].e_lon)); }}
    }}
    var center = [ (lats.length? mean(lats): 30.0), (lons.length? mean(lons): -95.0) ];

    // Map (enable timeDimension only when needed)
    var map = L.map('map', {{
      timeDimension: HAS_TIME,
      timeDimensionOptions: HAS_TIME ? {{
        timeInterval: TIME_INTERVAL,
        period: PERIOD_ISO
      }} : undefined,
      timeDimensionControl: HAS_TIME,
      timeDimensionControlOptions: HAS_TIME ? {{
        autoPlay: true,
        loopButton: true,
        timeZones: ["UTC"],
        playerOptions: {{
          transitionTime: SPEED_MS,
          loop: true,
          startOver: true
        }}
      }} : undefined
    }}).setView(center, 8);

    L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{ attribution: '© OpenStreetMap contributors' }}).addTo(map);

    // ---- Storms (always available) ----
    var stormsGroup = L.layerGroup();
    function buildStormPopup(meta, isStart){{
      var label = isStart ? "<b>Start</b>" : "<b>End</b>";
      var ef = safe((meta||{{}}).ef), len = safe((meta||{{}}).len), wid = safe((meta||{{}}).wid), wfo = safe((meta||{{}}).wfo);
      var st = safe((meta||{{}}).state), bl = safe((meta||{{}}).begin_loc), el = safe((meta||{{}}).end_loc);
      var bt = safe((meta||{{}}).begin_time), ed = safe((meta||{{}}).end_date), et = safe((meta||{{}}).end_time);
      var narr = safe((meta||{{}}).narr);
      return label + "<br>"
        + (ef? ("EF: " + ef + "<br>") : "")
        + (len? ("Length: " + len + " mi<br>") : "")
        + (wid? ("Width: " + wid + " yd<br>") : "")
        + (wfo? ("WFO: " + wfo + "<br>") : "")
        + (st? ("State: " + st + "<br>") : "")
        + (bl? ("Begin loc: " + bl + "<br>") : "")
        + (el? ("End loc: " + el + "<br>") : "")
        + (bt? ("Begin time: " + bt + "<br>") : "")
        + ((ed||et)? ("End: " + ed + " " + et + "<br>") : "")
        + (narr? ("<hr style='margin:6px 0'><div style='max-width:260px; white-space:normal'>" + narr + "</div>") : "");
    }}
    function renderStorms(){{
      stormsGroup.clearLayers();
      for (var i=0;i<storms.length;i++){{
        var s = storms[i];
        var bl = [Number(s.b_lat), Number(s.b_lon)], el = [Number(s.e_lat), Number(s.e_lon)];
        if (!isFinite(bl[0]) || !isFinite(bl[1]) || !isFinite(el[0]) || !isFinite(el[1])) continue;
        L.polyline([bl, el], {{ color:'#2e7d32', weight:4, opacity:0.95 }}).addTo(stormsGroup);
        L.circleMarker(bl, {{ radius: 6, color:'#2e7d32', fillColor:'#2e7d32', fillOpacity:0.95 }}).bindPopup(buildStormPopup(s.meta, true)).addTo(stormsGroup);
        L.circleMarker(el, {{ radius: 6, color:'#b71c1c', fillColor:'#b71c1c', fillOpacity:0.95 }}).bindPopup(buildStormPopup(s.meta, false)).addTo(stormsGroup);
      }}
    }}
    if (storms.length>0){{ renderStorms(); stormsGroup.addTo(map); }}

    // ---- Lightning: static vs animated ----
    var cbL = document.getElementById('toggleLightning');
    var cbS = document.getElementById('toggleStorms');

    // Static mode layers
    var lightningCluster = L.markerClusterGroup({{
      disableClusteringAtZoom: 12, maxClusterRadius: 60, spiderfyOnMaxZoom: true, showCoverageOnHover: false
    }});
    var lightningDetail = L.layerGroup();

    function makeSVGIcon(color) {{
      const svg = `<svg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'>
        <circle cx='6' cy='6' r='4.5' fill='${{color}}' stroke='rgba(0,0,0,0.45)' stroke-width='1'/></svg>`;
      return L.divIcon({{ html: svg, className: 'dot-icon', iconSize: [12,12], iconAnchor: [6,6] }});
    }}

    function renderStaticLightning(){{
      lightningCluster.clearLayers(); lightningDetail.clearLayers();
      for (var i=0;i<points.length;i++){{
        var p = points[i]; var lat = Number(p.lat), lon = Number(p.lon), alt = Number(p.alt);
        if (!isFinite(lat) || !isFinite(lon)) continue;
        var tier = tierForAlt(alt); var color = colorForTier(tier);
        var popup = "<b>Alt:</b> " + (isFinite(alt)? alt : "n/a") + " m<br>"
                  + "<b>Lat/Lon:</b> " + lat.toFixed(4) + ", " + lon.toFixed(4)
                  + (p.t_iso? ("<br><b>Time (UTC):</b> " + p.t_iso) : "");
        var m = L.marker([lat,lon], {{ icon: makeSVGIcon(color), title:"Lightning" }}).bindPopup(popup);
        lightningCluster.addLayer(m);
        var cm = L.circleMarker([lat,lon], {{ radius:4.5, color:'rgba(0,0,0,0.45)', weight:1, fillColor:color, fillOpacity:0.95 }}).bindPopup(popup);
        lightningDetail.addLayer(cm);
      }}
    }}

    var timeLayer = null, geojsonTimed = null;

    function buildTimedLayer(){{
      // Convert to GeoJSON with per-feature time
      var gj = {{
        "type":"FeatureCollection",
        "features": points
          .filter(p => isFinite(p.lat) && isFinite(p.lon) && p.t_iso)
          .map(p => ({{
            "type":"Feature",
            "geometry": {{ "type":"Point", "coordinates":[ Number(p.lon), Number(p.lat) ] }},
            "properties": {{
              "time": p.t_iso,
              "alt": Number(p.alt),
              "tier": tierForAlt(Number(p.alt))
            }}
          }}))
      }};

      function pointToLayer(feature, latlng){{
        var color = colorForTier(feature.properties.tier);
        return L.circleMarker(latlng, {{
          radius: 4.5,
          color: 'rgba(0,0,0,0.45)',
          weight: 1,
          fillColor: color,
          fillOpacity: 0.95
        }});
      }}

      function onEachFeature(feature, layer){{
        var a = feature.properties.alt;
        var ti = safe(feature.properties.time);
        layer.bindPopup("<b>Alt:</b> " + (isFinite(a)? a : "n/a") + " m<br><b>Time (UTC):</b> " + ti);
      }}

      geojsonTimed = L.geoJson(gj, {{ pointToLayer, onEachFeature }});
      timeLayer = L.timeDimension.layer.geoJson(geojsonTimed, {{
        duration: DURATION_ISO,    // last N seconds trail
        updateTimeDimension: true,
        addlastPoint: false,
        waitForReady: true
      }});
    }}

    function enterStaticMode(){{
      if (timeLayer) {{ map.removeLayer(timeLayer); }}
      renderStaticLightning();
      lightningCluster.addTo(map);
      syncLightningStatic();
    }}

    function enterTimedMode(){{
      if (!timeLayer) {{ buildTimedLayer(); }}
      if (map.hasLayer(lightningCluster)) map.removeLayer(lightningCluster);
      if (map.hasLayer(lightningDetail))  map.removeLayer(lightningDetail);
      timeLayer.addTo(map);
    }}

    function syncLightningStatic(){{
      var z = map.getZoom();
      var show = cbL.checked;
      if (!show){{
        if (map.hasLayer(lightningCluster)) map.removeLayer(lightningCluster);
        if (map.hasLayer(lightningDetail))  map.removeLayer(lightningDetail);
        return;
      }}
      if (z >= 12) {{
        if (map.hasLayer(lightningCluster)) map.removeLayer(lightningCluster);
        if (!map.hasLayer(lightningDetail)) map.addLayer(lightningDetail);
      }} else {{
        if (map.hasLayer(lightningDetail)) map.removeLayer(lightningDetail);
        if (!map.hasLayer(lightningCluster)) map.addLayer(lightningCluster);
      }}
    }}

    // Initial render
    if (HAS_TIME) {{ enterTimedMode(); }} else {{ enterStaticMode(); }}

    // Fit bounds to all data (storms + lightning)
    function fitData(){{
      var have=false, minLat=+90, maxLat=-90, minLon=+180, maxLon=-180;
      function acc(lat, lon){{ if (isFinite(lat) && isFinite(lon)){{ have=true; if(lat<minLat)minLat=lat; if(lat>maxLat)maxLat=lat; if(lon<minLon)minLon=lon; if(lon>maxLon)maxLon=lon; }} }}
      for (var i=0;i<points.length;i++) acc(Number(points[i].lat), Number(points[i].lon));
      for (var i=0;i<storms.length;i++){{ acc(Number(storms[i].b_lat), Number(storms[i].b_lon)); acc(Number(storms[i].e_lat), Number(storms[i].e_lon)); }}
      if (have) map.fitBounds([[minLat-0.05, minLon-0.05],[maxLat+0.05, maxLon+0.05]]);
    }}
    fitData();

    // Layer toggles
    function syncStorms(){{
      if (cbS.checked) stormsGroup.addTo(map);
      else map.removeLayer(stormsGroup);
    }}
    cbS.addEventListener('change', syncStorms);

    cbL.addEventListener('change', function(){{
      if (HAS_TIME) {{
        if (cbL.checked) {{
          if (timeLayer) timeLayer.addTo(map);
        }} else {{
          if (timeLayer) map.removeLayer(timeLayer);
        }}
      }} else {{
        syncLightningStatic();
      }}
    }});

    if (!HAS_TIME) map.on('zoomend', syncLightningStatic);
  </script>
</body>
</html>
    """

    st_html(html, height=780, scrolling=False)

# =========================
# Data Preview & Export
# =========================
with st.expander("Preview lightning table"):
    st.dataframe(plot_df.head(500), use_container_width=True)

if storm_rows:
    with st.expander("Preview storm rows"):
        st.dataframe(pd.DataFrame(storm_rows).head(500), use_container_width=True)

csv = plot_df.to_csv(index=False).encode("utf-8")
st.download_button("Download filtered lightning CSV",
                   data=csv,
                   file_name=(Path(up_dat.name).stem + "_filtered.csv"),
                   mime="text/csv")

st.caption(
    "Static mode: clustered markers (zoomed out) switch to crisp vector dots at zoom ≥ 12. "
    "4D mode: enable animation via the sidebar; time slider plays points with a trailing window."
)
