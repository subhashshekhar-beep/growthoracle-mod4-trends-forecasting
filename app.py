# Streamlit app — GrowthOracle (Module 4 only)
# Trends & Forecasting (Standalone Project)
# ----------------------------------------
# How to run:
#   pip install streamlit pandas numpy plotly pyyaml statsmodels
#   streamlit run app.py

import os, sys, json, logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

# Optional deps
try:
    import yaml
except Exception:
    yaml = None

try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.io import to_html
    _HAS_PLOTLY = True
except Exception:
    px = None
    go = None
    to_html = None
    _HAS_PLOTLY = False

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    _HAS_STM = True
except Exception:
    _HAS_STM = False

# ---- Page ----
st.set_page_config(
    page_title="GrowthOracle — Module 4: Trends & Forecasting",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="📈",
)
st.title("GrowthOracle — Module 4: Trends & Forecasting")
st.caption("Time-aware trends with a 14‑day forecast and exportable plots (Clicks chart intentionally removed)")

# ---- Logger ----
@st.cache_resource
def get_logger(level=logging.INFO):
    logger = logging.getLogger("growthoracle_mod4")
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger

logger = get_logger()

# ---- Defaults / Config ----
_DEFAULT_CONFIG = {
    "performance": {"sample_row_limit": 350_000, "seed": 42},
    "defaults": {"date_lookback_days": 60}
}

@st.cache_resource
def load_config():
    cfg = _DEFAULT_CONFIG.copy()
    if yaml is not None:
        for candidate in ["config.yaml", "growthoracle.yaml", "settings.yaml"]:
            if os.path.exists(candidate):
                try:
                    with open(candidate, "r", encoding="utf-8") as f:
                        user_cfg = yaml.safe_load(f) or {}
                    for k, v in user_cfg.items():
                        if isinstance(v, dict) and k in cfg and isinstance(cfg[k], dict):
                            cfg[k].update(v)
                        else:
                            cfg[k] = v
                    logger.info(f"Loaded configuration from {candidate}")
                    break
                except Exception as e:
                    logger.warning(f"Failed to load {candidate}: {e}")
    return cfg

CONFIG = load_config()

# ---- Validation Core (minimal) ----
@dataclass
class ValidationMessage:
    category: str  # "Critical" | "Warning" | "Info"
    code: str
    message: str
    context: Dict[str, Any] = field(default_factory=dict)

class ValidationCollector:
    def __init__(self):
        self.messages: List[ValidationMessage] = []

    def add(self, category: str, code: str, message: str, **ctx):
        self.messages.append(ValidationMessage(category, code, message, ctx))

    def to_dataframe(self) -> pd.DataFrame:
        if not self.messages:
            return pd.DataFrame(columns=["category", "code", "message", "context"])
        return pd.DataFrame([{
            "category": m.category,
            "code": m.code,
            "message": m.message,
            "context": json.dumps(m.context, ensure_ascii=False)
        } for m in self.messages])

# ---- Helpers ----
def download_df_button(df: pd.DataFrame, filename: str, label: str):
    if df is None or df.empty:
        st.warning(f"No data to download for {label}")
        return
    try:
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(label=label, data=csv, file_name=filename, mime="text/csv", use_container_width=True)
    except Exception as e:
        st.error(f"Failed to create download: {e}")

def export_plot_html(fig, name: str):
    if to_html is None or fig is None:
        st.info("Plotly HTML export not available.")
        return
    try:
        html_str = to_html(fig, include_plotlyjs="cdn", full_html=True)
        st.download_button(
            label=f"Export {name} (HTML)",
            data=html_str.encode("utf-8"),
            file_name=f"{name}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.html",
            mime="text/html",
            use_container_width=True,
        )
    except Exception as e:
        st.warning(f"Failed to export plot: {e}")

# ---- CSV Readers ----
def read_csv_safely(upload, name: str, vc: ValidationCollector) -> Optional[pd.DataFrame]:
    if upload is None:
        vc.add("Critical", "NO_FILE", f"{name} file not provided"); return None
    try_encodings = [None, "utf-8", "utf-8-sig", "latin-1", "cp1252"]
    last_err = None
    for enc in try_encodings:
        try:
            upload.seek(0)
            df = pd.read_csv(upload, encoding=enc) if enc else pd.read_csv(upload)
            if df.empty or df.shape[1] == 0:
                vc.add("Critical", "EMPTY_CSV", f"{name} appears empty"); return None
            return df
        except Exception as e:
            last_err = e
            continue
    vc.add("Critical", "CSV_ENCODING", f"Failed to read {name}", last_error=str(last_err))
    return None

# ---- Mapping ----
def _guess_colmap(prod_df, ga4_df, gsc_df):
    if prod_df is None:
        return {}, {}, {}
    prod_map = {
        "msid": "Msid" if "Msid" in prod_df.columns else next((c for c in prod_df.columns if c.lower()=="msid"), None),
        "title": "Title" if "Title" in prod_df.columns else next((c for c in prod_df.columns if "title" in c.lower()), None),
        "path": "Path" if "Path" in prod_df.columns else next((c for c in prod_df.columns if "path" in c.lower()), None),
        "publish": "Publish Time" if "Publish Time" in prod_df.columns else next((c for c in prod_df.columns if "publish" in c.lower()), None),
    }
    ga4_map = {}
    if ga4_df is not None and not ga4_df.empty:
        ga4_map = {
            "msid": "customEvent:msid" if "customEvent:msid" in ga4_df.columns else next((c for c in ga4_df.columns if "msid" in c.lower()), None),
            "date": "date" if "date" in ga4_df.columns else next((c for c in ga4_df.columns if c.lower()=="date"), None),
            "pageviews": "screenPageViews" if "screenPageViews" in ga4_df.columns else next((c for c in ga4_df.columns if "pageview" in c.lower()), None),
            "users": "totalUsers" if "totalUsers" in ga4_df.columns else next((c for c in ga4_df.columns if "users" in c.lower()), None),
        }
    gsc_map = {}
    if gsc_df is not None and not gsc_df.empty:
        gsc_map = {
            "date": "Date" if "Date" in gsc_df.columns else next((c for c in gsc_df.columns if c.lower()=="date"), None),
            "impr": "Impressions" if "Impressions" in gsc_df.columns else next((c for c in gsc_df.columns if "impr" in c.lower()), None),
            "clicks": "Clicks" if "Clicks" in gsc_df.columns else next((c for c in gsc_df.columns if "clicks" in c.lower()), None),
        }
    return prod_map, ga4_map, gsc_map

# ---- Standardization & Merge ----
def standardize_dates_early(prod_df, ga4_df, gsc_df, mappings, vc: ValidationCollector):
    p = prod_df.copy() if prod_df is not None else None
    if p is not None and mappings["prod"].get("publish") and mappings["prod"]["publish"] in p.columns:
        # Allow but not required here
        try:
            p["Publish Time"] = pd.to_datetime(p[mappings["prod"]["publish"]], errors="coerce", utc=True)
        except Exception:
            pass

    g4 = ga4_df.copy() if ga4_df is not None else None
    if g4 is not None and mappings["ga4"].get("date") and mappings["ga4"]["date"] in g4.columns:
        g4["date"] = pd.to_datetime(g4[mappings["ga4"]["date"]], errors="coerce").dt.date

    gs = gsc_df.copy() if gsc_df is not None else None
    if gs is not None and gsc_df is not None and mappings.get("gsc") and mappings["gsc"].get("date") and mappings["gsc"]["date"] in gs.columns:
        gs["date"] = pd.to_datetime(gs[mappings["gsc"]["date"]], errors="coerce").dt.date

    return p, g4, gs


def process_uploaded_files(prod_df_raw, ga4_df_raw, gsc_df_raw, prod_map, ga4_map, gsc_map):
    vc = ValidationCollector()
    prod_df = prod_df_raw.copy() if prod_df_raw is not None else None
    ga4_df = ga4_df_raw.copy() if ga4_df_raw is not None else None
    gsc_df = gsc_df_raw.copy() if gsc_df_raw is not None else None

    # Rename to standard names
    std_names = {
        "prod": {"msid": "msid", "title": "Title", "path": "Path", "publish": "Publish Time"},
        "ga4": {"msid": "msid", "date": "date", "pageviews": "screenPageViews", "users": "totalUsers"},
        "gsc": {"date": "date", "impr": "Impressions", "clicks": "Clicks"}
    }
    try:
        if prod_df is not None: prod_df.rename(columns={prod_map.get(k): v for k, v in std_names["prod"].items() if prod_map.get(k)}, inplace=True)
        if ga4_df is not None: ga4_df.rename(columns={ga4_map.get(k): v for k, v in std_names["ga4"].items() if ga4_map.get(k)}, inplace=True)
        if gsc_df is not None: gsc_df.rename(columns={gsc_map.get(k): v for k, v in std_names["gsc"].items() if gsc_map.get(k)}, inplace=True)
    except Exception as e:
        vc.add("Critical", "RENAME_FAIL", f"Column renaming failed: {e}")
        return None, vc

    # Dates
    prod_df, ga4_df, gsc_df = standardize_dates_early(prod_df, ga4_df, gsc_df, {"prod": std_names["prod"], "ga4": std_names["ga4"], "gsc": std_names["gsc"]}, vc)

    # MSID cleanup for GA4 join if present (not required for trends but keeps consistency)
    for df, name in [(prod_df, "Production"), (ga4_df, "GA4")]:
        if df is not None and "msid" in df.columns:
            df["msid"] = pd.to_numeric(df["msid"], errors="coerce")
            df.dropna(subset=["msid"], inplace=True)
            if not df.empty: df["msid"] = df["msid"].astype("int64")

    # Numeric conversions
    if gsc_df is not None:
        if "Impressions" in gsc_df.columns:
            gsc_df["Impressions"] = pd.to_numeric(gsc_df["Impressions"], errors="coerce")
        if "Clicks" in gsc_df.columns:
            gsc_df["Clicks"] = pd.to_numeric(gsc_df["Clicks"], errors="coerce")

    if ga4_df is not None:
        for c in ["screenPageViews", "totalUsers"]:
            if c in ga4_df.columns:
                ga4_df[c] = pd.to_numeric(ga4_df[c], errors="coerce")

    # Build a single daily table for trends (no need to join to prod)
    # We union daily metrics that exist
    frames = []
    if ga4_df is not None and "date" in ga4_df.columns:
        frames.append(ga4_df[[c for c in ["date","screenPageViews","totalUsers"] if c in ga4_df.columns]])
    if gsc_df is not None and "date" in gsc_df.columns:
        frames.append(gsc_df[[c for c in ["date","Impressions"] if c in gsc_df.columns]])

    if not frames:
        vc.add("Critical", "NO_DAILY", "No daily metrics with a date column found (need GA4 and/or GSC)")
        return None, vc

    daily = frames[0].copy()
    for f in frames[1:]:
        daily = daily.merge(f, on="date", how="outer")

    # Sort dates & coerce
    try:
        daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
    except Exception:
        pass
    daily = daily.sort_values("date").reset_index(drop=True)

    return daily, vc

# ---- Sidebar: Filters & Settings ----
with st.sidebar:
    st.subheader("Time Window")
    end = date.today()
    start = end - timedelta(days=CONFIG["defaults"]["date_lookback_days"])
    start_date = st.date_input("Start Date", value=start)
    end_date = st.date_input("End Date", value=end)
    if start_date > end_date:
        st.warning("Start date is after end date. Swapping.")
        start_date, end_date = end_date, start_date

    st.markdown("---")
    st.subheader("Logging")
    log_level = st.selectbox("Log Level", ["DEBUG","INFO","WARNING","ERROR"], index=1)
    get_logger(getattr(logging, log_level))

# ---- Stepper ----
st.markdown("### Onboarding & Data Ingestion")
step = st.radio("Steps", [
    "1) Get CSV Templates",
    "2) Upload & Map Columns",
    "3) Validate & Process",
    "4) Analyze (Module 4)"
], horizontal=True)

# Templates

def _make_template_ga4():
    return pd.DataFrame({
        "customEvent:msid": [101, 101, 102, 102, 103],
        "date": ["2025-08-01", "2025-08-02", "2025-08-10", "2025-08-11", "2025-09-01"],
        "screenPageViews": [5000, 6000, 15000, 12000, 7000],
        "totalUsers": [4000, 4500, 10000, 8000, 5200]
    })

def _make_template_gsc():
    return pd.DataFrame({
        "Date": ["2025-08-01", "2025-08-02", "2025-08-10", "2025-08-11", "2025-09-01"],
        "Impressions": [5000, 5500, 40000, 38000, 7000]
    })

if step == "1) Get CSV Templates":
    st.info("Download sample CSV templates to understand required structure.")
    colB, colC = st.columns(2)
    with colB:
        df = _make_template_ga4(); st.dataframe(df, use_container_width=True, hide_index=True)
        download_df_button(df, "template_ga4.csv", "Download GA4 Template")
    with colC:
        df = _make_template_gsc(); st.dataframe(df, use_container_width=True, hide_index=True)
        download_df_button(df, "template_gsc.csv", "Download GSC Template")
    st.stop()

# Step 2: uploads + mapping
st.subheader("Upload Your Data Files")
col1, col2 = st.columns(2)
with col1:
    ga4_file = st.file_uploader("GA4 Data (CSV) — optional but recommended", type=["csv"], key="ga4_csv")
    if ga4_file: st.success(f"✓ GA4: {ga4_file.name}")
with col2:
    gsc_file = st.file_uploader("GSC Data (CSV) — optional", type=["csv"], key="gsc_csv")
    if gsc_file: st.success(f"✓ GSC: {gsc_file.name}")

if not any([ga4_file, gsc_file]):
    st.warning("Upload GA4 and/or GSC to proceed (need at least one).")
    st.stop()

vc_read = ValidationCollector()
# prod not needed for trends, but mapping helper expects it; pass empty frame
prod_df_raw = pd.DataFrame({"Msid": []})
ga4_df_raw = read_csv_safely(ga4_file, "GA4", vc_read) if ga4_file else None
gsc_df_raw = read_csv_safely(gsc_file, "GSC", vc_read) if gsc_file else None

if all(df is None for df in [ga4_df_raw, gsc_df_raw]):
    st.error("Uploaded files appear empty/unreadable.")
    st.dataframe(vc_read.to_dataframe(), use_container_width=True, hide_index=True)
    st.stop()

# Column mapping UI
st.subheader("Column Mapping")
prod_guess, ga4_guess, gsc_guess = _guess_colmap(prod_df_raw, ga4_df_raw if ga4_df_raw is not None else pd.DataFrame(), gsc_df_raw if gsc_df_raw is not None else pd.DataFrame())

with st.expander("GA4 Mapping (optional)", expanded=True):
    if ga4_df_raw is not None:
        c1, c2, c3, c4 = st.columns(4)
        ga4_map = {}
        ga4_map["msid"] = c1.selectbox("MSID (GA4)", ga4_df_raw.columns, index=ga4_df_raw.columns.get_loc(ga4_guess.get("msid")) if ga4_guess.get("msid") in ga4_df_raw.columns else 0)
        ga4_map["date"] = c2.selectbox("Date (GA4)", ga4_df_raw.columns, index=ga4_df_raw.columns.get_loc(ga4_guess.get("date")) if ga4_guess.get("date") in ga4_df_raw.columns else 0)
        ga4_map["pageviews"] = c3.selectbox("Pageviews", ga4_df_raw.columns, index=ga4_df_raw.columns.get_loc(ga4_guess.get("pageviews")) if ga4_guess.get("pageviews") in ga4_df_raw.columns else 0)
        ga4_map["users"] = c4.selectbox("Users", ga4_df_raw.columns, index=ga4_df_raw.columns.get_loc(ga4_guess.get("users")) if ga4_guess.get("users") in ga4_df_raw.columns else 0)
    else:
        ga4_map = {}
        st.info("GA4 not provided — trends will rely on GSC only (Impressions).")

with st.expander("GSC Mapping (optional)", expanded=True):
    if gsc_df_raw is not None:
        c1, c2, c3 = st.columns(3)
        gsc_map = {}
        gsc_map["date"] = c1.selectbox("Date (GSC)", gsc_df_raw.columns, index=gsc_df_raw.columns.get_loc(gsc_guess.get("date")) if gsc_guess.get("date") in gsc_df_raw.columns else 0)
        gsc_map["impr"] = c2.selectbox("Impressions", gsc_df_raw.columns, index=gsc_df_raw.columns.get_loc(gsc_guess.get("impr")) if gsc_guess.get("impr") in gsc_df_raw.columns else 0)
        gsc_map["clicks"] = c3.selectbox("Clicks (ignored for charts)", gsc_df_raw.columns, index=gsc_df_raw.columns.get_loc(gsc_guess.get("clicks")) if gsc_guess.get("clicks") in gsc_df_raw.columns else 0)
    else:
        gsc_map = {}
        st.info("GSC not provided — trends will rely on GA4 only.")

# Process & merge
with st.spinner("Processing daily tables..."):
    daily_df, vc_after = process_uploaded_files(prod_df_raw, ga4_df_raw, gsc_df_raw, {}, ga4_map, gsc_map)

if daily_df is None or daily_df.empty:
    st.error("Daily aggregation failed. Please check mappings and file contents.")
    st.dataframe(vc_after.to_dataframe(), use_container_width=True, hide_index=True)
    st.stop()

# Date filter
m = daily_df.copy()
try:
    m["date"] = pd.to_datetime(m["date"], errors="coerce").dt.date
    mask = (m["date"] >= start_date) & (m["date"] <= end_date)
    filtered_df = m[mask].copy()
    st.info(f"Date filter applied: {len(filtered_df):,} rows from {start_date} to {end_date}")
except Exception:
    filtered_df = daily_df

st.success(f"✅ Daily dataset ready: {filtered_df.shape[0]:,} rows × {filtered_df.shape[1]} columns")

if step != "4) Analyze (Module 4)":
    st.info("Move to **Step 4** to run the Trend & Forecast analysis.")
    st.stop()

# -----------------------------
# ANALYSIS — Module 4 outputs
# -----------------------------
st.header("📈 Module 4: Trends & Forecasting")

available_metrics = [c for c in ["totalUsers", "screenPageViews", "Impressions"] if c in filtered_df.columns]
if not available_metrics:
    st.info("No supported metrics found (need Users, Pageviews, or Impressions).")
    st.stop()

metric = st.selectbox("Trend metric (Clicks excluded)", available_metrics, index=0)

# Time series line chart
D = filtered_df.copy()
D = D.dropna(subset=["date"])  # after filter

try:
    daily_series = D.groupby("date")[metric].sum()
except Exception:
    st.error("Failed to build daily series for the selected metric.")
    st.stop()

if daily_series.empty:
    st.info("No data points to chart.")
    st.stop()

if _HAS_PLOTLY:
    try:
        fig = px.line(daily_series, title=f"{metric} Over Time", labels={"value": metric, "date": "Date"})
        fig.update_layout(xaxis_rangeslider_visible=True)
        st.plotly_chart(fig, use_container_width=True, theme="streamlit")
        export_plot_html(fig, f"timeseries_{metric}")
    except Exception as e:
        st.error(f"Failed to create time series chart: {e}")
else:
    st.line_chart(daily_series)

# ---- Forecasting (14 days) ----
def forecast_series(daily_series: pd.Series, periods=14) -> Optional[pd.DataFrame]:
    if daily_series is None or len(daily_series) < 7:
        return None
    try:
        # reindex to daily freq
        s = pd.Series(daily_series.values, index=pd.to_datetime(daily_series.index)).asfreq("D")
        s = s.fillna(method="ffill").fillna(0)
        if _HAS_STM and len(s) >= 14:
            model = ExponentialSmoothing(s, trend="add", seasonal="add", seasonal_periods=7).fit()
            fc = model.forecast(periods)
            resid = model.resid if hasattr(model, "resid") else s - model.fittedvalues
            std_err = float(np.nanstd(resid))
            # simple growing band: sqrt(t) * std_err
            steps = np.sqrt(np.arange(1, periods + 1))
            low = fc - 1.96 * std_err * steps
            high = fc + 1.96 * std_err * steps
            return pd.DataFrame({"date": fc.index, "forecast": fc.values, "low": low.values, "high": high.values})
        # fallback: flat baseline at 7‑day mean
        last_val = float(pd.Series(s).rolling(7).mean().iloc[-1])
        future_dates = pd.date_range(start=s.index.max() + pd.Timedelta(days=1), periods=periods)
        return pd.DataFrame({"date": future_dates, "forecast": [last_val] * periods, "low": last_val * 0.8, "high": last_val * 1.2})
    except Exception as e:
        st.error(f"Forecasting failed: {e}")
        return None

fc_df = forecast_series(daily_series, periods=14)
if fc_df is not None and _HAS_PLOTLY:
    fig2 = go.Figure()
    # historical
    fig2.add_trace(go.Scatter(x=daily_series.index, y=daily_series.values, name="Historical"))
    # forecast
    fig2.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["forecast"], name="Forecast", line=dict(dash="dash")))
    # bands
    fig2.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["high"], fill=None, mode='lines', line_color='rgba(200,0,0,0.25)', name="Upper 95%"))
    fig2.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["low"], fill='tonexty', mode='lines', line_color='rgba(200,0,0,0.25)', name="Lower 95%"))
    fig2.update_layout(margin=dict(l=10,r=10,t=40,b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig2, use_container_width=True, theme="streamlit")

    st.caption("Dashed line = forecast, shaded band = 95% interval. Based on 7‑day seasonal smoothing when available.")

    total_fc = float(fc_df["forecast"].sum())
    total_lo = float(pd.to_numeric(fc_df["low"], errors="coerce").sum())
    total_hi = float(pd.to_numeric(fc_df["high"], errors="coerce").sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Projected next 14‑day total", f"{total_fc:,.0f}")
    c2.metric("Low (95%)", f"{total_lo:,.0f}")
    c3.metric("High (95%)", f"{total_hi:,.0f}")

    # CSV export
    out = fc_df.copy(); out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    download_df_button(out, f"forecast_{metric}_{pd.Timestamp.now().strftime('%Y%m%d')}.csv", f"Download {metric} Forecast (CSV)")
elif fc_df is None:
    st.info("Not enough history to forecast (need ≥ 7 daily points).")

st.markdown("---")
st.caption("GrowthOracle — Module 4 (Standalone)")
