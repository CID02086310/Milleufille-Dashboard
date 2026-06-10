#!/usr/bin/env python3
"""
Millefeuille Dashboard
======================
Interactive GUI for the Gorgon MHD simulation pipeline.

Launch with:
    ./launch_dashboard.sh
or:
    streamlit run mf_dashboard.py --server.port 8501
"""

import sys
import os
import re
import subprocess
import base64
from pathlib import Path
import json
import warnings

warnings.filterwarnings("ignore")

# ── libcuda.so.1 path fix ─────────────────────────────────────────────────────
# conda activation reorders LD_LIBRARY_PATH and can expose a stub libcuda.so.1
# before the real NVIDIA driver library.  We search standard locations and
# prepend the first real one found so that torch (imported lazily later) picks
# up the correct driver library.  Must run before the first `import torch`.
def _ensure_libcuda_in_path() -> None:
    import glob as _g
    for _d in ("/usr/lib64", "/usr/lib/x86_64-linux-gnu",
               "/usr/local/cuda/lib64", "/usr/local/cuda/lib64/stubs"):
        if _g.glob(f"{_d}/libcuda.so*"):
            _ld = os.environ.get("LD_LIBRARY_PATH", "")
            if _d not in _ld.split(":"):
                os.environ["LD_LIBRARY_PATH"] = f"{_d}:{_ld}" if _ld else _d
            return
_ensure_libcuda_in_path()

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.colors as pc
from plotly.subplots import make_subplots

# ============================================================
# Page config  (must be first Streamlit call)
# ============================================================
st.set_page_config(
    page_title="Millefuille Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Paths
# ============================================================
BASE_DIR = Path(__file__).parent
STATES_DIR = BASE_DIR / "states" / "states_1d_noCBET_noband_nozoom"
DOMAINS_DIR = BASE_DIR / "domains"
SURROGATES_DIR = BASE_DIR / "trained_surrogates" / "surrogates_1d_noCBET_noband_nozoom"
SINGLE_RUN_DIR = BASE_DIR / "single_run_outputs"

# Add repo root to path for millefeuille imports
sys.path.insert(0, str(BASE_DIR))

# ============================================================
# Column name constants  (exact strings from the CSV header)
# ============================================================
INPUT_COLS = [
    "Picket Power (TW)",
    "Foot Power (TW)",
    "Pulse Delay (ps)",
    "Foot Time (ps)",
    "Rise Time (ps)",
    "Outer Radius (µm)",
    "Ablator Thickness (µm)",
    "Ice Thickness (m)",
]

OUTPUT_COLS = [
    "DT Yield",
    "Burn Average Ti (eV)",
    "Bang Time (s)",
    "Implosion Velocity (m/s)",
    "Stagnated Mass (kg)",
    "Areal Density (kg/m^2)",
    "Harmonic Areal Density (kg/m^2)",
    "Absorption Fraction",
    "Fuel Adiabat",
    "Shell IFAR",
    "Chi no alpha",
    "Areal Density at Chi 1",
    "Loss",
]

# Short labels for display
INPUT_SHORT = [c.split(" (")[0].replace("(", "").strip() for c in INPUT_COLS]
OUTPUT_SHORT = [c.split(" (")[0].replace("(", "").strip() for c in OUTPUT_COLS]

# Optimization phases  (run-index intervals)
REGIMES = [
    (0,    800,    "Sobol",                   "#1C39BB"),
    (800,  4214,   "Probabilistic Threshold",  "#00A693"),
    (4214, 4538,   "BO-GP",                   "#C81D11"),
    (4538, 4700,   "Probabilistic Threshold",  "#00A693"),
    (4700, 999999, "BO-RF",                   "#32127D"),
]

REGIME_COLOR_MAP = {name: color for _, _, name, color in REGIMES}

# Threshold regions for Probabilistic Threshold phase  (start, end, threshold_value)
THRESHOLD_REGIONS = [
    (800,  1216, 0.10),
    (1216, 1920, 0.20),
    (1920, 2528, 0.30),
    (2528, 3104, 0.40),
    (3104, 3984, 0.50),
    (3984, 4214, 0.55),
    (4634, 4700, 0.60),
]


# ============================================================
# Helpers
# ============================================================
def read_driver_params() -> dict:
    """Extract key parameters from the driver script using regex (no import)."""
    try:
        text = (BASE_DIR / "millefeuille_ChimSOL_driver.py").read_text()
        def grab_int(name):
            m = re.search(rf"^\s*{name}\s*=\s*(\d+)", text, re.MULTILINE)
            return int(m.group(1)) if m else None
        def grab_float(name):
            m = re.search(rf"^\s*{name}\s*=\s*([\d.]+)", text, re.MULTILINE)
            return float(m.group(1)) if m else None
        return {
            "i_dimension":        grab_int("i_dimension"),
            "i_sampling":         grab_int("i_sampling"),
            "prob_lim":           grab_float("prob_lim"),
            "surrogate_threshold":grab_float("surrogate_threshold"),
            "Nlearningruns":      grab_int("Nlearningruns"),
        }
    except Exception:
        return {}


def get_sim_status() -> dict:
    """Check qstat for active ChimSOL_MF jobs, read driver params, compute remaining."""
    status: dict = {"is_active": False, "job_state": None, "chimsol_job_ids": []}
    try:
        proc = subprocess.run(
            ["qstat", "-u", "sa2621"], capture_output=True, text=True, timeout=5
        )
        _chimsol_jobs = []
        for _line in proc.stdout.splitlines():
            _parts = _line.split()
            # PBS Pro qstat -u format: JobID User Queue Jobname SessID NDS TSK Mem Time S Elapsed
            if len(_parts) >= 10 and "ChimSOL" in _parts[3]:
                _chimsol_jobs.append({"id": _parts[0], "state": _parts[9]})
        if _chimsol_jobs:
            status["is_active"] = True
            status["chimsol_job_ids"] = [j["id"] for j in _chimsol_jobs]
            _states = [j["state"] for j in _chimsol_jobs]
            status["job_state"] = "R" if "R" in _states else _states[0]
    except Exception:
        pass

    params = read_driver_params()
    status.update(params)

    # Load the two newest state files for run-index info
    state_files = sorted(STATES_DIR.glob("*.csv")) if STATES_DIR.exists() else []
    if state_files:
        try:
            df_latest = pd.read_csv(str(state_files[-1]), usecols=["Run Index"])
            df_latest.columns = [c.replace("]", "") for c in df_latest.columns]
            status["N"] = int(df_latest["Run Index"].max())
        except Exception:
            status["N"] = None
        if len(state_files) >= 2:
            try:
                df_prev = pd.read_csv(str(state_files[-2]), usecols=["Run Index"])
                df_prev.columns = [c.replace("]", "") for c in df_prev.columns]
                N_prev = int(df_prev["Run Index"].max())
                N = status.get("N")
                Nlearn = params.get("Nlearningruns") or 600
                if N is not None:
                    status["sims_completed"] = N - N_prev
            except Exception:
                pass
    return status


def _update_driver_params(i_sampling: int, surrogate_threshold, Nlearningruns: int) -> None:
    """Regex-replace USER PARAMETERS in millefeuille_ChimSOL_driver.py (no import needed)."""
    driver_path = BASE_DIR / "millefeuille_ChimSOL_driver.py"
    text = driver_path.read_text()
    text = re.sub(
        r"^(\s*i_sampling\s*=\s*)\d+",
        lambda m: f"{m.group(1)}{i_sampling}",
        text, flags=re.MULTILINE,
    )
    if surrogate_threshold is not None:
        text = re.sub(
            r"^(\s*surrogate_threshold\s*=\s*)[\d.]+",
            lambda m: f"{m.group(1)}{surrogate_threshold:.4f}",
            text, flags=re.MULTILINE,
        )
    text = re.sub(
        r"^(\s*Nlearningruns\s*=\s*)\d+",
        lambda m: f"{m.group(1)}{Nlearningruns}",
        text, flags=re.MULTILINE,
    )
    driver_path.write_text(text)


def regime_name(run_idx: float) -> str:
    for lo, hi, name, _ in REGIMES:
        if lo <= run_idx < hi:
            return name
    return "Unknown"


def regime_color(run_idx: float) -> str:
    for lo, hi, _, color in REGIMES:
        if lo <= run_idx < hi:
            return color
    return "#888888"


# ============================================================
# Cached data loaders
# ============================================================
@st.cache_data(show_spinner="Loading state file…")
def load_state(filepath: str, _mtime: float = 0.0) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    # Fix any corrupted column names (e.g. "Abso]rption Fraction" typo in some CSVs)
    df.columns = [c.replace("]", "") for c in df.columns]
    # Unit conversions for display
    _unit_conv = {
        "Picket Power (W)":      ("Picket Power (TW)",      1e-12),
        "Foot Power (W)":        ("Foot Power (TW)",         1e-12),
        "Pulse Delay (s)":       ("Pulse Delay (ps)",        1e12),
        "Rise Time(s)":          ("Rise Time (ps)",          1e12),
        "Foot Time (s)":         ("Foot Time (ps)",          1e12),
        "Outer Radius (m)":      ("Outer Radius (µm)",       1e6),
        "Ablator Thickness (m)": ("Ablator Thickness (µm)",  1e6),
    }
    rename_map = {}
    for old, (new, factor) in _unit_conv.items():
        if old in df.columns:
            df[old] = df[old] * factor
            rename_map[old] = new
    df = df.rename(columns=rename_map)
    return df


@st.cache_data(show_spinner="Loading domain config…")
def load_domain(filepath: str) -> dict:
    with open(filepath) as f:
        return json.load(f)


@st.cache_data(show_spinner="Loading streak data…")
def load_streak_data(run_dir: str) -> dict:
    """Return dict mapping variable name → 2D np.ndarray (Ntime × Nx)."""
    run_path = Path(run_dir)
    streak_dir = run_path / "streaks"
    if not streak_dir.exists():
        return {}

    run_id = run_path.name  # e.g. "xy004400"
    time_file = streak_dir / f"{run_id}Time.dat"

    result: dict = {}
    if time_file.exists():
        try:
            result["Time"] = np.loadtxt(time_file)
        except Exception:
            pass

    for f in sorted(streak_dir.glob(f"{run_id}*.dat")):
        name = f.name.replace(run_id, "").replace(".dat", "")
        if name == "Time":
            continue
        try:
            arr = np.loadtxt(f)
            result[name] = arr
        except Exception:
            pass

    # Derived quantities
    if "P_elec" in result and "P_ion" in result:
        P_total = result["P_elec"] + result["P_ion"]
        result["P_total"] = P_total
        if P_total.ndim == 2:
            result["dPdr"] = np.gradient(P_total, axis=1)
            result["|dPdr|/P"] = np.abs(result["dPdr"]) / (np.abs(P_total) + 1e-30)

    return result


@st.cache_data(show_spinner="Computing Lagrangian streaks (ImplosionObject)…")
def load_lagrangian_streaks(run_dir: str, run_index: str) -> dict:
    """
    Build Lagrangian streak data using ImplosionObject — matches notebook output.

    Returns a dict with keys:
      "Time"             : 1D array (Nt,) in seconds
      "n_lagr_points"   : int (~250 Lagrangian tracers)
      "lagr_streak_dict": dict[name → 2D array (Nt, n_lagr)]
      "diag_time"       : 1D array (optional) for overlay diagnostics
      "P_inc_TW"        : 1D array (optional) incident laser power in TW
      "frac_abs"        : 1D array (optional) absorbed fraction
      "fuel_adiabat"    : 1D array (optional) fuel adiabat
      "_error"          : str (only present on failure)
    """
    try:
        import types as _types

        # vtk / vtkmodules are only used for VTI loading, which we skip here.
        # Mock them so the top-level imports in chimera_implosion_object succeed
        # in environments where vtk is not installed.
        for _mod_name in ("vtk", "vtkmodules", "vtkmodules.util", "vtkmodules.util.numpy_support"):
            if _mod_name not in sys.modules:
                sys.modules[_mod_name] = _types.ModuleType(_mod_name)
        # Ensure attribute chain works for: from vtkmodules.util import numpy_support
        _vm = sys.modules["vtkmodules"]
        if not hasattr(_vm, "util"):
            _vm.util = sys.modules["vtkmodules.util"]  # type: ignore[attr-defined]
        _vu = sys.modules["vtkmodules.util"]
        if not hasattr(_vu, "numpy_support"):
            _vu.numpy_support = sys.modules["vtkmodules.util.numpy_support"]  # type: ignore[attr-defined]

        _tools_path = str(BASE_DIR / "tools")
        if _tools_path not in sys.path:
            sys.path.insert(0, _tools_path)
        from chimera_implosion_object import ImplosionObject  # noqa: F401

        run_path = Path(run_dir)

        # Prefer run-specific input deck; fall back to generic input.f90
        input_deck_path = run_path / f"input_{run_index}.f90"
        if not input_deck_path.exists():
            input_deck_path = run_path / "input.f90"
        input_deck_str = str(input_deck_path) if input_deck_path.exists() else None

        obj = ImplosionObject(
            base_dir=str(run_path),
            run_index=run_index,
            input_deck_str=input_deck_str,
            vti_load_names=[],  # skip slow VTI loading
            output=False,
        )

        if not obj.l_streaks:
            return {"_error": f"No streak data found in {run_path / 'streaks'}"}

        # Build Lagrangian mass-coordinate grid (~250 tracers)
        obj.calculate_lagr_coords()

        # Interpolate every available Eulerian streak to Lagrangian space
        for name in list(obj.streak_dict.keys()):
            if name == "Time":
                continue
            try:
                obj.interpolate_to_lagrangian(name)
            except Exception:
                pass

        # Compute |dP/dr|/P in Lagrangian space (the key visualisation)
        if "dPdr" in obj.lagr_streak_dict and "P_total" in obj.lagr_streak_dict:
            obj.lagr_streak_dict["|dPdr|/P"] = (
                np.abs(obj.lagr_streak_dict["dPdr"])
                / (np.abs(obj.lagr_streak_dict["P_total"]) + 1e-30)
            )

        result: dict = {
            "Time": np.array(obj.streak_dict["Time"]),
            "n_lagr_points": int(obj.n_lagr_points),
            "lagr_streak_dict": {k: np.array(v) for k, v in obj.lagr_streak_dict.items()},
        }

        # Diagnostic overlays from the main .dat file
        if obj.df is not None:
            result["diag_time"] = np.array(obj.df["time"].values)
            if "incident_laser_power" in obj.df.columns:
                result["P_inc_TW"] = np.array(obj.df["incident_laser_power"].values * 1e-12)
            if "frac_laser_absorbed" in obj.df.columns:
                result["frac_abs"] = np.array(obj.df["frac_laser_absorbed"].values)
            if "fuel_adiabat" in obj.df.columns:
                result["fuel_adiabat"] = np.array(obj.df["fuel_adiabat"].values)

        return result

    except Exception as exc:
        import traceback
        return {"_error": f"{exc}\n{traceback.format_exc()}"}


@st.cache_data(show_spinner="Loading Eulerian streaks…")
def load_eulerian_streaks(run_dir: str, run_index: str) -> dict:
    """
    Load Eulerian streak data from ImplosionObject.

    Returns a dict with keys:
      "streak_dict" : dict[name → 2D ndarray (Nt, Nr)]
      "tt_x_streak" : 2D ndarray (Nt, Nr) — time meshgrid (seconds)
      "xx_t_streak" : 2D ndarray (Nt, Nr) — radius meshgrid (metres)
      "_error"      : str (only present on failure)
    """
    try:
        import types as _types
        for _mod_name in ("vtk", "vtkmodules", "vtkmodules.util",
                          "vtkmodules.util.numpy_support"):
            if _mod_name not in sys.modules:
                sys.modules[_mod_name] = _types.ModuleType(_mod_name)
        _vm = sys.modules["vtkmodules"]
        if not hasattr(_vm, "util"):
            _vm.util = sys.modules["vtkmodules.util"]
        _vu = sys.modules["vtkmodules.util"]
        if not hasattr(_vu, "numpy_support"):
            _vu.numpy_support = sys.modules["vtkmodules.util.numpy_support"]

        _tools_path = str(BASE_DIR / "tools")
        if _tools_path not in sys.path:
            sys.path.insert(0, _tools_path)
        from chimera_implosion_object import ImplosionObject

        run_path = Path(run_dir)
        input_deck_path = run_path / f"input_{run_index}.f90"
        if not input_deck_path.exists():
            input_deck_path = run_path / "input.f90"
        input_deck_str = str(input_deck_path) if input_deck_path.exists() else None

        obj = ImplosionObject(
            base_dir=str(run_path),
            run_index=run_index,
            input_deck_str=input_deck_str,
            vti_load_names=[],
            output=False,
        )

        if not obj.l_streaks:
            return {"_error": f"No streak data found in {run_path / 'streaks'}"}

        obj.initialise_streak_grid()

        return {
            "streak_dict": {k: np.array(v) for k, v in obj.streak_dict.items()
                            if k != "Time"},
            "tt_x_streak": np.array(obj.tt_x_streak),
            "xx_t_streak": np.array(obj.xx_t_streak),
        }

    except Exception as exc:
        import traceback
        return {"_error": f"{exc}\n{traceback.format_exc()}"}


@st.cache_data(show_spinner="Loading diagnostics…")
def load_run_diagnostics(run_dir: str) -> "pd.DataFrame | None":
    run_path = Path(run_dir)
    run_id = run_path.name
    dat_file = run_path / f"{run_id}.dat"
    if dat_file.exists():
        try:
            return pd.read_csv(dat_file, sep=r"\s+")
        except Exception:
            return None
    return None


@st.cache_data(show_spinner="Loading SOLAS data…")
def load_solas_diagnostics(run_dir: str) -> "pd.DataFrame | None":
    run_path = Path(run_dir)
    run_id = run_path.name
    solas_file = run_path / "SOLAS_output" / run_id / f"{run_id}.dat"
    if solas_file.exists():
        try:
            return pd.read_csv(solas_file, sep=r"\s+")
        except Exception:
            return None
    return None


# ============================================================
# Simulation control dialogs
# ============================================================
_DIALOG_BTN_CSS = """
<style>
div.stMarkdown:has(.dlg-btn-red)   + div button,
div.stMarkdown:has(.dlg-btn-red)   + div button:hover {
    background-color: #c0392b !important;
    color: white !important; border-color: #c0392b !important;
}
div.stMarkdown:has(.dlg-btn-green) + div button,
div.stMarkdown:has(.dlg-btn-green) + div button:hover {
    background-color: #27ae60 !important;
    color: white !important; border-color: #27ae60 !important;
}
</style>"""


@st.dialog("Terminate Simulations")
def _dialog_terminate(job_ids: list) -> None:
    st.markdown(_DIALOG_BTN_CSS, unsafe_allow_html=True)
    st.warning("Are you sure you want to terminate **all** ChimSOL simulations?")
    if job_ids:
        st.markdown("The following job(s) will be terminated:")
        for jid in job_ids:
            st.code(jid, language=None)
    else:
        st.markdown("_(No job IDs found — will attempt a broad qdel by name.)_")
    st.write("")
    yes_col, no_col = st.columns(2, vertical_alignment="bottom")
    with yes_col:
        st.markdown('<span class="dlg-btn-red"></span>', unsafe_allow_html=True)
        if st.button("Yes, terminate", key="dlg_yes_term", use_container_width=True):
            errors = []
            for jid in job_ids:
                r = subprocess.run(
                    ["qdel", jid], capture_output=True, text=True, timeout=10
                )
                if r.returncode != 0:
                    errors.append(f"{jid}: {r.stderr.strip()}")
            if errors:
                st.error("Some jobs failed:\n" + "\n".join(errors))
            else:
                st.success("Termination submitted successfully.")
            st.rerun()
    with no_col:
        if st.button("No, abort", key="dlg_no_term", use_container_width=True):
            st.rerun()


@st.dialog("Start Simulations")
def _dialog_start_simulations(current_params: dict) -> None:
    st.markdown(_DIALOG_BTN_CSS, unsafe_allow_html=True)
    _MODELS = {"Sobol": 0, "Top-P": 1, "BO-GP": 2, "BO-RF": 4}
    _cur_isamp = current_params.get("i_sampling", 1)
    _cur_label = next((k for k, v in _MODELS.items() if v == _cur_isamp), "Top-P")

    sel_model = st.selectbox(
        "Model",
        list(_MODELS.keys()),
        index=list(_MODELS.keys()).index(_cur_label),
        key="dlg_start_model",
    )
    i_sampling = _MODELS[sel_model]

    # Threshold — only shown for Top-P
    surrogate_threshold = None
    if sel_model == "Top-P":
        _cur_thr = float(current_params.get("surrogate_threshold") or 0.65)
        surrogate_threshold = st.number_input(
            "Threshold", min_value=0.0, max_value=1.0,
            value=_cur_thr, step=0.05, format="%.2f",
            key="dlg_start_threshold",
            help="Probabilistic threshold (0 – 1)",
        )

    # Nlearningruns with ×8 multiplier display
    _cur_nlr = int(current_params.get("Nlearningruns") or 600)
    _nlr_col, _mul_col = st.columns([2, 3])
    with _nlr_col:
        nlr = st.number_input(
            "Nlearningruns", min_value=8, value=_cur_nlr, step=8,
            key="dlg_start_nlr",
        )
    with _mul_col:
        st.markdown(
            f'<p style="color:#6080bb;font-size:0.95em;margin-top:30px;">'
            f'× 8 &nbsp;=&nbsp; <b>{nlr * 8}</b> total runs</p>',
            unsafe_allow_html=True,
        )

    st.write("")
    _ab_col, _sub_col = st.columns(2, vertical_alignment="bottom")
    with _ab_col:
        st.markdown('<span class="dlg-btn-red"></span>', unsafe_allow_html=True)
        if st.button("Abort", key="dlg_start_abort", use_container_width=True):
            st.rerun()
    with _sub_col:
        st.markdown('<span class="dlg-btn-green"></span>', unsafe_allow_html=True)
        if st.button("Submit", key="dlg_start_submit", use_container_width=True):
            try:
                _update_driver_params(i_sampling, surrogate_threshold, nlr)
                _r = subprocess.run(
                    ["qsub", "ChimSOL_MF.pbs"],
                    capture_output=True, text=True, timeout=30,
                    cwd=str(BASE_DIR),
                )
                if _r.returncode == 0:
                    st.success(f"Job submitted: {_r.stdout.strip()}")
                    st.rerun()
                else:
                    st.error(f"Submission failed:\n{_r.stderr.strip()}")
            except Exception as _e:
                st.error(f"Error: {_e}")


# ============================================================
# Sidebar
# ============================================================
def render_sidebar() -> "tuple[pd.DataFrame | None, dict | None]":
    # ── Base64-encode CiFS logo ─────────────────────────────────────────────────
    _cifs_path = BASE_DIR / "logos" / "CiFSLogo.png"
    _cifs_b64 = (
        base64.b64encode(_cifs_path.read_bytes()).decode()
        if _cifs_path.exists() else ""
    )
    _cifs_img = (
        f'<img src="data:image/png;base64,{_cifs_b64}" '
        f'style="height:38px;object-fit:contain;">'
        if _cifs_b64 else ""
    )

    with st.sidebar:
        # ── Global CSS: compact sidebar spacing + sim-button colour ────────────
        sim = get_sim_status()
        _jstate = sim.get("job_state")
        if _jstate == "R":
            _sc_bg, _sc_hv = "#c0392b", "#a93226"
        elif _jstate in ("Q", "H", "E"):
            _sc_bg, _sc_hv = "#c89a00", "#b8890a"
        else:
            _sc_bg, _sc_hv = "#27ae60", "#229954"

        st.markdown(f"""
<style>
/* ── Sidebar spacing ── */
[data-testid="stSidebar"] > div:first-child {{
    padding-top: 1.8rem !important;
    padding-bottom: 1.8rem !important;
}}
[data-testid="stSidebar"] hr {{
    margin: 10px 0 !important;
}}
[data-testid="stSidebar"] .stSelectbox {{
    margin-bottom: 4px !important;
}}
[data-testid="stSidebar"] [data-testid="stMetric"] {{
    padding-bottom: 0 !important;
}}
[data-testid="stSidebar"] [data-testid="stMetricValue"] {{
    font-size: 1.9em !important;
    line-height: 1.1 !important;
}}
/* ── Sim-control button colour ── */
[data-testid="stSidebar"] button[kind="secondary"] {{
    background-color: {_sc_bg} !important;
    color: white !important;
    border-color: {_sc_bg} !important;
}}
[data-testid="stSidebar"] button[kind="secondary"]:hover {{
    background-color: {_sc_hv} !important;
    border-color: {_sc_hv} !important;
}}
[data-testid="stSidebar"] button[kind="secondary"]:disabled,
[data-testid="stSidebar"] button[kind="secondary"][disabled] {{
    opacity: 0.85 !important;
    cursor: not-allowed !important;
    background-color: {_sc_bg} !important;
    border-color: {_sc_bg} !important;
    color: white !important;
}}
</style>""", unsafe_allow_html=True)

        # ── Header: title (left) + CiFS logo (right) ───────────────────────────
        st.markdown(
            f'<div style="display:flex;align-items:center;'
            f'justify-content:space-between;margin:0 0 2px 0;">'
            f'<span style="font-size:1.4em;font-weight:700;'
            f'font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\',Roboto,sans-serif;'
            f'color:#0e1117;line-height:1.2;">⚡ Millefuille Dashboard</span>'
            f'{_cifs_img}'
            f'</div>'
            f'<p style="color:rgba(49,51,63,0.6);font-size:0.82em;margin:0 0 4px 0;">'
            f'Gorgon MHD Simulation Pipeline</p>',
            unsafe_allow_html=True,
        )
        st.divider()

        # ── State file selector ─────────────────────────────────────────────────
        state_files = sorted(STATES_DIR.glob("*.csv")) if STATES_DIR.exists() else []
        if not state_files:
            st.error("No state CSV files found in:\n" + str(STATES_DIR))
            return None, None

        state_names = {f.name: str(f) for f in state_files}
        sel_state = st.selectbox(
            "State file",
            list(state_names.keys()),
            index=len(state_names) - 1,
            help="Latest version recommended",
        )
        _sel_path = Path(state_names[sel_state])
        _mtime = _sel_path.stat().st_mtime if _sel_path.exists() else 0.0
        df = load_state(state_names[sel_state], _mtime)

        # ── Domain config selector ──────────────────────────────────────────────
        domain_config = None
        if DOMAINS_DIR.exists():
            dom_files = sorted(DOMAINS_DIR.glob("*.json"))
            if dom_files:
                dom_names = {f.name: str(f) for f in dom_files}
                sel_dom = st.selectbox("Domain config", list(dom_names.keys()))
                domain_config = load_domain(dom_names[sel_dom])

        st.divider()

        # ── Quick stats + sim-control buttons (two rows, each metric aligned with its button) ──
        _N = sim.get("N")
        _total_display = _N if (sim.get("is_active") and _N is not None) else len(df)

        # Row 1: Total runs  |  Sync
        _r1l, _r1r = st.columns([2, 1], vertical_alignment="center")
        with _r1l:
            st.metric("Total runs", _total_display)
        with _r1r:
            if st.button(
                "Sync",
                type="primary",
                use_container_width=True,
                help="Reload the latest state file and refresh all plots",
            ):
                load_state.clear()
                st.rerun()

        # Row 2: Best Loss  |  End / Start / Queued
        _r2l, _r2r = st.columns([2, 1], vertical_alignment="center")
        with _r2l:
            st.metric("Best Loss (max)", f"{df['Loss'].max():.5f}")
        with _r2r:
            if _jstate == "R":
                if st.button(
                    "End Simulations",
                    key="btn_end_sims",
                    use_container_width=True,
                    help="Terminate all running ChimSOL jobs",
                ):
                    _dialog_terminate(sim["chimsol_job_ids"])
            elif _jstate in ("Q", "H", "E"):
                st.button(
                    "Simulations Queued",
                    key="btn_sims_queued",
                    use_container_width=True,
                    disabled=True,
                    help="A ChimSOL job is waiting in the PBS queue",
                )
            else:
                if st.button(
                    "Start Simulations",
                    key="btn_start_sims",
                    use_container_width=True,
                    help="Configure and submit a new ChimSOL_MF PBS job",
                ):
                    _dialog_start_simulations(sim)

        st.divider()

        # ── Simulation status ───────────────────────────────────────────────────
        if sim["is_active"]:
            i_dim       = sim.get("i_dimension", 1)
            i_samp      = sim.get("i_sampling",  1)
            surr_thresh = sim.get("surrogate_threshold")
            samp_names  = {0: "Sobol", 1: "Probabilistic Threshold",
                           2: "BO-GP", 3: "Transfer", 4: "BO-RF"}
            parts = [
                "1D" if i_dim == 1 else "2D",
                samp_names.get(i_samp, f"Method {i_samp}"),
            ]
            if i_samp == 1 and surr_thresh is not None:
                parts.append(f"{int(surr_thresh * 100)}%")
            N = sim.get("N")
            run_line = f"Run {N + 1} currently in progress" if N is not None else ""
            html = (
                '<p style="font-size:1.0em;font-weight:700;color:green;margin:0 0 2px 0">'
                "Simulations Active</p>"
                f'<p style="color:#111;margin:0;font-size:0.85em">{", ".join(parts)}</p>'
            )
            if run_line:
                html += f'<p style="color:#111;margin:0;font-size:0.85em">{run_line}</p>'
            st.markdown(html, unsafe_allow_html=True)
            comp = sim.get("sims_completed")
            if comp is not None:
                st.caption(f"Sims completed: {comp}")
        else:
            st.markdown(
                '<p style="color:grey;font-style:italic;font-size:0.85em;margin:0">'
                "No active simulations</p>",
                unsafe_allow_html=True,
            )

        st.divider()

        # ── Credits ─────────────────────────────────────────────────────────────
        st.markdown(
            '<p style="font-size:0.72em;color:#555;margin:0;line-height:1.55;">'
            'Mille-feuille Dashboard &mdash; <b>Sam Ahadi</b> &amp; <b>Luke Kim</b><br>'
            'Based on <i>Mille-feuille</i> by <b>Dr. Aidan Crilly</b> &amp; <b>Phillip Moloney</b><br>'
            'Running <b>Gorgon</b> by <b>Prof. Jeremy Chittenden</b>'
            '</p>'
            '<p style="font-size:0.72em;color:#555;margin:4px 0 0 0;'
            'text-align:center;letter-spacing:0.04em;">Imperial College London</p>',
            unsafe_allow_html=True,
        )

    return df, domain_config


# ============================================================
# TAB 1 — Overview
# ============================================================
def render_overview(df: pd.DataFrame) -> None:
    st.header("State Overview")

    df["_regime"] = df["Run Index"].apply(regime_name)

    # ---- KPI row ----
    c1, c2, c3 = st.columns(3)
    c2.metric("Best Loss (max)", f"{df['Loss'].max():.5f}")
    with c3:
        sim = get_sim_status()
        if sim["is_active"]:
            i_dim       = sim.get("i_dimension", 1)
            i_samp      = sim.get("i_sampling",  1)
            surr_thresh = sim.get("surrogate_threshold")
            samp_names  = {0: "Sobol", 1: "Probabilistic Threshold",
                           2: "BO-GP", 3: "Transfer", 4: "BO-RF"}
            parts = [
                "1D" if i_dim == 1 else "2D",
                samp_names.get(i_samp, f"Method {i_samp}"),
            ]
            if i_samp == 1 and surr_thresh is not None:
                parts.append(f"{int(surr_thresh * 100)}%")
            N = sim.get("N")
            run_line = f"Run {N + 1} currently in progress" if N is not None else ""
            html = (
                '<p style="font-size:1.15em;font-weight:700;color:green;margin:0 0 4px 0">'
                "Simulations Active</p>"
                f'<p style="color:#111;margin:0 0 2px 0">{", ".join(parts)}</p>'
            )
            if run_line:
                html += f'<p style="color:#111;margin:0 0 6px 0">{run_line}</p>'
            st.markdown(html, unsafe_allow_html=True)
            comp = sim.get("sims_completed")
            if comp is not None:
                st.caption(f"Sims completed: {comp}")
        else:
            N = None
            st.markdown(
                '<p style="color:grey;font-style:italic;margin:0">No active simulations</p>',
                unsafe_allow_html=True,
            )

    # Total runs: use max Run Index when active so it matches "Run N+1 in progress"
    _total_display = N if (sim.get("is_active") and N is not None) else len(df)
    c1.metric("Total runs", _total_display)

    st.divider()

    # ---- Top 15 Performers (full width) ----
    st.subheader("Top 15 Performers")
    top_cols = [
        "Run Index", "_regime", "Loss", "Chi no alpha",
        "Fuel Adiabat", "Shell IFAR",
        "Picket Power (TW)", "Foot Power (TW)", "Pulse Delay (ps)",
        "Rise Time (ps)", "Foot Time (ps)",
        "Outer Radius (µm)", "Ablator Thickness (µm)", "Ice Thickness (m)",
    ]
    top_cols_avail = [c for c in top_cols if c in df.columns]
    top = (
        df.nlargest(15, "Loss")[top_cols_avail]
        .rename(columns={"_regime": "Model"})
        .reset_index(drop=True)
    )
    top["Run Index"] = top["Run Index"].astype(int)
    if "Model" in top.columns:
        top["Model"] = top["Model"].replace("Probabilistic Threshold", "Top-P")

    float_fmt = {
        "Loss": "{:.5f}",
        "Chi no alpha": "{:.5f}",
        "Fuel Adiabat": "{:.3f}",
        "Shell IFAR": "{:.3f}",
        "Picket Power (TW)": "{:.3f}",
        "Foot Power (TW)": "{:.3f}",
        "Pulse Delay (ps)": "{:.1f}",
        "Rise Time (ps)": "{:.1f}",
        "Foot Time (ps)": "{:.1f}",
        "Outer Radius (µm)": "{:.1f}",
        "Ablator Thickness (µm)": "{:.2f}",
        "Ice Thickness (m)": "{:.3e}",
    }
    float_fmt = {k: v for k, v in float_fmt.items() if k in top.columns}
    _num_cols = [c for c in top.columns if top[c].dtype.kind in "iufc"]
    st.dataframe(
        top.style.format(float_fmt)
           .background_gradient(subset=["Loss"], cmap="RdYlGn")
           .set_properties(subset=_num_cols, **{"text-align": "center"}),
        use_container_width=True,
        height=460,
    )

    st.divider()

    # ---- Optimization Timeline (from opt-progress tab) ----
    _render_sv_plot(df)

    st.divider()

    # ---- Latest 15 Runs ----
    st.subheader("Latest 15 Runs")
    latest = (
        df.nlargest(15, "Run Index")[top_cols_avail]
        .rename(columns={"_regime": "Model"})
        .reset_index(drop=True)
    )
    latest["Run Index"] = latest["Run Index"].astype(int)
    if "Model" in latest.columns:
        latest["Model"] = latest["Model"].replace("Probabilistic Threshold", "Top-P")
    _lat_fmt = {k: v for k, v in float_fmt.items() if k in latest.columns}
    _lat_num_cols = [c for c in latest.columns if latest[c].dtype.kind in "iufc"]
    st.dataframe(
        latest.style.format(_lat_fmt)
              .background_gradient(subset=["Loss"], cmap="RdYlGn")
              .set_properties(subset=_lat_num_cols, **{"text-align": "center"}),
        use_container_width=True,
        height=460,
    )


# ============================================================
# Optimization Timeline (StateVisualiser-style plot)
# ============================================================
# (render_opt_progress removed — Timeline now lives in render_overview)


# ============================================================
# Optimization Timeline (StateVisualiser-style plot)
# ============================================================
def _render_sv_plot(df: pd.DataFrame) -> None:
    """
    Recreate the StateVisualiser optimization timeline chart in Plotly.
    Shows Loss vs Run Index with a coloured regime strip and a zoom inset,
    all configurable via interactive controls.
    """
    st.subheader("Optimization Timeline")

    run_index = df["Run Index"].values.astype(float)
    loss      = df["Loss"].values.astype(float)

    # ── Session-state: threshold regions ──────────────────────────────
    if "sv_thresh_regions" not in st.session_state:
        st.session_state.sv_thresh_regions = pd.DataFrame([
            {"Start": 800,  "End": 1216, "Threshold": 0.10},
            {"Start": 1216, "End": 1920, "Threshold": 0.20},
            {"Start": 1920, "End": 2528, "Threshold": 0.30},
            {"Start": 2528, "End": 3104, "Threshold": 0.40},
            {"Start": 3104, "End": 3984, "Threshold": 0.50},
            {"Start": 3984, "End": 4214, "Threshold": 0.55},
            {"Start": 4634, "End": 4700, "Threshold": 0.60},
        ])
    if "sv_future_strips" not in st.session_state:
        st.session_state.sv_future_strips = pd.DataFrame({
            "Start": pd.Series([], dtype="Int64"),
            "End":   pd.Series([], dtype="Int64"),
            "Type":  pd.Series([], dtype=str),
            "Threshold": pd.Series([], dtype=float),
        })

    # ── Configure section boundaries ──────────────────────────────────
    with st.expander("Configure section boundaries", expanded=False):
        so_col, _ = st.columns([1, 3])
        sobol_end = so_col.number_input(
            "Sobol end (run index)", value=800, step=10, min_value=0, key="sv_sobol_end"
        )
        gp1, gp2, rf1, rf2 = st.columns(4)
        bo_gp_start = gp1.number_input("BO-GP start", value=4214, step=10, min_value=0, key="sv_gp_start")
        bo_gp_end   = gp2.number_input("BO-GP end",   value=4538, step=10, min_value=0, key="sv_gp_end")
        bo_rf_start = rf1.number_input("BO-RF start", value=4700, step=10, min_value=0, key="sv_rf_start")
        bo_rf_end   = rf2.number_input("BO-RF end",   value=4800, step=10, min_value=0, key="sv_rf_end")

        st.markdown("**Threshold regions** — edit rows or add new ones:")
        edited_thresh = st.data_editor(
            st.session_state.sv_thresh_regions,
            num_rows="dynamic",
            column_config={
                "Start":     st.column_config.NumberColumn("Start",     min_value=0, step=1),
                "End":       st.column_config.NumberColumn("End",       min_value=0, step=1),
                "Threshold": st.column_config.NumberColumn(
                    "Threshold", min_value=0.0, max_value=1.0, step=0.05, format="%.2f"
                ),
            },
            key="sv_thresh_editor",
            use_container_width=True,
        )
        st.session_state.sv_thresh_regions = edited_thresh

        st.markdown("**Future / planned strips** — add upcoming or completed phases:")
        edited_future = st.data_editor(
            st.session_state.sv_future_strips,
            num_rows="dynamic",
            column_config={
                "Start":     st.column_config.NumberColumn("Start",     min_value=0, step=1),
                "End":       st.column_config.NumberColumn("End",       min_value=0, step=1),
                "Type":      st.column_config.SelectboxColumn(
                    "Type", options=["Sobol", "Threshold", "BO-GP", "BO-RF"]
                ),
                "Threshold": st.column_config.NumberColumn(
                    "Threshold", min_value=0.0, max_value=1.0, step=0.05, format="%.2f"
                ),
            },
            key="sv_future_editor",
            use_container_width=True,
        )
        st.session_state.sv_future_strips = edited_future

    # ── Top N control ──────────────────────────────────────────────────
    _tn_col, _ = st.columns([1, 4])
    top_n = int(_tn_col.number_input(
        "Top N to label", value=5, min_value=1, max_value=50, key="sv_top_n"
    ))

    # ── Colour helpers ─────────────────────────────────────────────────
    def _pastel(rgb_str: str, amount: float = 0.45) -> str:
        nums = [int(x) for x in re.findall(r"\d+", rgb_str)[:3]]
        blended = [n + int((255 - n) * amount) for n in nums]
        return f"rgb({blended[0]},{blended[1]},{blended[2]})"

    thresh_rows = edited_thresh.dropna(subset=["Start", "End", "Threshold"])
    thresh_rows = thresh_rows.sort_values("Start").reset_index(drop=True)

    # ── Collect all non-Sobol segments (label only, no colour yet) ────────
    # Order: threshold regions → GP → RF → future strips, then sort by x0
    _segs: list = []  # (x0, x1, label)

    for _, row in thresh_rows.iterrows():
        _segs.append((int(row["Start"]), int(row["End"]),
                      f"{float(row['Threshold']):.2f}"))
    _segs.append((bo_gp_start, bo_gp_end, "GP"))
    _segs.append((bo_rf_start, bo_rf_end, "RF"))

    future_rows = edited_future.dropna(subset=["Start", "End", "Type"])
    for _, row in future_rows.iterrows():
        t_type = str(row.get("Type", "Sobol"))
        thr = float(row.get("Threshold") or 0.50)
        if t_type == "Sobol":
            flabel = "Sobol"
        elif t_type == "Threshold":
            flabel = f"{thr:.2f}"
        elif t_type == "BO-GP":
            flabel = "GP"
        else:
            flabel = "RF"
        _segs.append((int(row["Start"]), int(row["End"]), flabel))

    # Sort by start position so gradient runs left → right
    _segs.sort(key=lambda r: r[0])
    _N = len(_segs)

    # ── Assign colours by sequential position across the full gradient ───
    # Sobol stays grey; every other segment evenly spaced across full RdYlGn.
    strip_regions: list = [(0, sobol_end, "Sobol", "rgb(209,209,209)")]
    for _i, (_x0, _x1, _lbl) in enumerate(_segs):
        if _lbl == "Sobol":
            strip_regions.append((_x0, _x1, _lbl, "rgb(209,209,209)"))
        else:
            _t = _i / max(_N - 1, 1)
            _color = _pastel(pc.sample_colorscale("RdYlGn", [_t])[0])
            strip_regions.append((_x0, _x1, _lbl, _color))

    # ── Build main figure ──────────────────────────────────────────────
    _PLOT_H = 820
    x_max_plot = int(max(run_index.max() if len(run_index) else 0, bo_rf_end) + 200)

    fig_sv = go.Figure()

    # ── Main scatter ──
    fig_sv.add_trace(go.Scatter(
        x=run_index, y=loss,
        mode="markers",
        marker=dict(color="blue", size=6, opacity=0.7),
        name="Simulations", showlegend=False,
        hovertemplate="Run: %{x:.0f}<br>χ: %{y:.4f}<extra></extra>",
    ))

    # ── Top N performers labelled directly on main plot ──
    if len(run_index) >= top_n:
        top_idx = np.argsort(loss)[-top_n:]
        fig_sv.add_trace(go.Scatter(
            x=run_index[top_idx], y=loss[top_idx],
            mode="markers+text",
            marker=dict(color="red", size=7, line=dict(color="black", width=1)),
            text=[
                f"  {int(x)}<br>  {y:.4f}"
                for x, y in zip(run_index[top_idx], loss[top_idx])
            ],
            textposition="middle right",
            textfont=dict(size=10, color="black"),
            showlegend=False,
            hovertemplate="Run: %{x:.0f}<br>χ: %{y:.4f}<extra></extra>",
        ))

    # ── Coloured strip rectangles (above main plot in paper coords) ──
    strip_y0, strip_y1 = 1.05, 1.115
    hdr_y = strip_y1 + 0.025

    for x0, x1, label, color in strip_regions:
        fig_sv.add_shape(
            type="rect", x0=x0, x1=x1, y0=strip_y0, y1=strip_y1,
            fillcolor=color, opacity=1.0,
            line=dict(width=0.5, color="white"),
            xref="x", yref="paper",
        )
        _narrow = (x1 - x0) < 150
        fig_sv.add_annotation(
            x=(x0 + x1) / 2,
            y=(strip_y0 + strip_y1) / 2,
            text=label, showarrow=False,
            xref="x", yref="paper",
            font=dict(size=10, color="black"),
            xanchor="center", yanchor="middle",
            textangle=-90 if _narrow else 0,
        )

    # Section headers above strip
    if thresh_rows.shape[0] > 0:
        thr_x0 = int(thresh_rows["Start"].min())
        thr_x1 = int(thresh_rows["End"].max())
        fig_sv.add_annotation(
            x=(thr_x0 + thr_x1) / 2, y=hdr_y,
            text="<b>Threshold</b>", showarrow=False,
            xref="x", yref="paper",
            font=dict(size=13, color="black"),
            xanchor="center", yanchor="bottom",
        )
    bo_x0 = min(bo_gp_start, bo_rf_start)
    bo_x1 = max(bo_gp_end, bo_rf_end)
    fig_sv.add_annotation(
        x=(bo_x0 + bo_x1) / 2, y=hdr_y,
        text="<b>Bayesian Optimisation</b>", showarrow=False,
        xref="x", yref="paper",
        font=dict(size=13, color="black"),
        xanchor="center", yanchor="bottom",
    )

    fig_sv.update_layout(
        xaxis=dict(
            range=[0, x_max_plot],
            title=dict(text="Run Index", font=dict(size=15)),
            showgrid=True, gridcolor="#E0E0E0", gridwidth=1,
            dtick=500,
            minor=dict(showgrid=False),
            tickfont=dict(size=13),
        ),
        yaxis=dict(
            range=[0.01, 1.0],
            title=dict(text="χ<sub>nα</sub>", font=dict(size=15)),
            showgrid=True, gridcolor="#E0E0E0", gridwidth=1,
            dtick=0.1,
            minor=dict(showgrid=False),
            tickfont=dict(size=13),
        ),
        height=_PLOT_H,
        margin=dict(t=150, b=60, l=80, r=30),
        showlegend=False,
        plot_bgcolor="white",
    )
    st.plotly_chart(fig_sv, use_container_width=True)


# ============================================================
# TAB 3 — Parameter Sensitivity
# ============================================================
def render_sensitivity(df: pd.DataFrame) -> None:
    st.header("Parameter Sensitivity")

    df = df.copy()
    df["_regime"] = df["Run Index"].apply(regime_name)

    avail_inputs = [c for c in INPUT_COLS if c in df.columns]
    avail_outputs = [c for c in OUTPUT_COLS if c in df.columns]

    # ---- Correlation heatmap (top of page) ----
    st.subheader("Correlation Heatmap")
    _HEATMAP_COLS = [
        "Picket Power (TW)", "Foot Power (TW)", "Pulse Delay (ps)",
        "Foot Time (ps)", "Rise Time (ps)", "Outer Radius (µm)",
        "Ablator Thickness (µm)", "Ice Thickness (m)",
        "DT Yield", "Areal Density (kg/m^2)", "Fuel Adiabat",
        "Shell IFAR", "Chi no alpha",
    ]
    heatmap_cols = [c for c in _HEATMAP_COLS if c in df.columns]
    if len(heatmap_cols) >= 2:
        corr = df[heatmap_cols].corr()
        short_labels = [c.split(" (")[0].strip() for c in heatmap_cols]
        fig_corr = px.imshow(
            corr,
            x=short_labels, y=short_labels,
            color_continuous_scale="RdYlGn",
            zmin=-1, zmax=1,
            text_auto=".2f",
            title="Pearson Correlation (inputs → outputs)",
            aspect="equal",
            height=700,
        )
        fig_corr.update_traces(textfont_size=10)
        fig_corr.update_coloraxes(colorbar_title="r")
        st.plotly_chart(fig_corr, use_container_width=True)

    st.divider()

    # ---- Corner plot ----
    st.subheader("Corner Plot")
    st.caption("Expensive to generate — click the button below when ready.")
    cp_cols = st.columns([1, 1, 2])
    with cp_cols[0]:
        cp_thresh = st.slider(
            "Min Loss filter", 0.0, 1.0, 0.6, step=0.1, key="cp_thresh",
            help="Show only runs with Loss ≥ this value",
        )
    with cp_cols[1]:
        _run_corner = st.button("Generate corner plot", type="primary", key="cp_generate")

    _CORNER_INPUT_COLS = [c for c in INPUT_COLS if c in df.columns]
    df_cp = df[df["Loss"] >= cp_thresh].copy() if "Loss" in df.columns else df.copy()

    # Only compute when the button is pressed; cache result in session state
    if _run_corner:
        st.session_state["_cp_thresh_cached"] = cp_thresh
        st.session_state["_cp_fig_ready"] = False
        if df_cp.shape[0] < 5:
            st.warning(f"Only {df_cp.shape[0]} runs above threshold {cp_thresh:.1f} — lower the filter.")
        elif _CORNER_INPUT_COLS:
            try:
                import matplotlib as _mpl
                if _mpl.get_backend().lower() != "agg":
                    try:
                        _mpl.use("Agg")
                    except Exception:
                        pass
                import matplotlib.pyplot as _plt
                import seaborn as sns

                with st.spinner("Generating corner plot (this takes ~30 s)…"):
                    cp_data = df_cp[_CORNER_INPUT_COLS + (["Loss"] if "Loss" in df_cp.columns else [])].dropna()
                    short_rename = {c: c.split(" (")[0] for c in _CORNER_INPUT_COLS}
                    cp_data = cp_data.rename(columns=short_rename)
                    cp_vars = list(short_rename.values())

                    g = sns.pairplot(
                        cp_data,
                        vars=cp_vars,
                        hue="Loss" if "Loss" in cp_data.columns else None,
                        corner=True,
                        diag_kind="kde",
                        plot_kws={"alpha": 0.5, "s": 15},
                    )
                    for ax in g.axes.flatten():
                        if ax is not None:
                            ax.set_xlabel(ax.get_xlabel(), fontsize=11)
                            ax.set_ylabel(ax.get_ylabel(), fontsize=11)
                            ax.tick_params(axis="both", labelsize=9)
                    if g._legend is not None:
                        g._legend.set_title("Loss", prop={"size": 11})
                        for txt in g._legend.texts:
                            txt.set_fontsize(9)
                    g.figure.set_size_inches(14, 12)
                    st.session_state["_cp_figure"] = g.figure
                    st.session_state["_cp_fig_ready"] = True
            except ImportError:
                st.warning("seaborn is required for corner plots — `pip install seaborn`.")
            except Exception as _e:
                st.error(f"Corner plot error: {_e}")

    if st.session_state.get("_cp_fig_ready"):
        import matplotlib.pyplot as _plt
        st.pyplot(st.session_state["_cp_figure"], use_container_width=True)
        _plt.close(st.session_state["_cp_figure"])

    st.divider()

    # ---- Single scatter (bottom of page) ----
    st.subheader("Single Parameter Scatter")
    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        x_col = st.selectbox("X axis (input)", avail_inputs, index=0)
    with sc2:
        y_col = st.selectbox("Y axis (output)", avail_outputs,
                              index=avail_outputs.index("Loss") if "Loss" in avail_outputs else 0)
    with sc3:
        color_col = st.selectbox("Colour by", ["Model"] + avail_outputs, index=0)
    with sc4:
        chi_min = st.number_input("Filter: min χ_aug", value=0.0,
                                   step=0.05, min_value=0.0)

    df_filt = df[df["Loss"] >= chi_min] if "Loss" in df.columns else df

    if color_col == "Model":
        fig = px.scatter(
            df_filt, x=x_col, y=y_col,
            color="_regime", color_discrete_map=REGIME_COLOR_MAP,
            opacity=0.75, title=f"{x_col}  vs  {y_col}",
            hover_data=["Run Index", "Loss", "Fuel Adiabat"],
            labels={"_regime": "Model"},
        )
    else:
        fig = px.scatter(
            df_filt, x=x_col, y=y_col,
            color=color_col, color_continuous_scale="Viridis",
            opacity=0.55, title=f"{x_col}  vs  {y_col}",
            hover_data=["Run Index", "Loss"],
        )
    fig.update_traces(marker=dict(size=4))
    fig.update_layout(height=430)
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# TAB 3b — IFAR vs Adiabat
# ============================================================
def render_ifar_adiabat(df: pd.DataFrame) -> None:
    st.header("IFAR vs Adiabat")

    if "Fuel Adiabat" not in df.columns or "Shell IFAR" not in df.columns:
        st.warning("Columns 'Fuel Adiabat' and/or 'Shell IFAR' not found in data.")
        return

    df = df.copy()

    # ── Controls ──────────────────────────────────────────────────────
    ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 2])
    with ctrl1:
        x_lim = st.number_input("Adiabat x-max", value=20.0, step=1.0,
                                 min_value=1.0, key="ifar_xlim")
    with ctrl2:
        y_lim = st.number_input("IFAR y-max", value=60.0, step=5.0,
                                 min_value=5.0, key="ifar_ylim")
    with ctrl3:
        _default_hi = (
            ", ".join(str(int(x)) for x in df.nlargest(5, "Loss")["Run Index"].tolist())
            if "Loss" in df.columns else ""
        )
        highlight_raw = st.text_input(
            "Highlight run IDs (comma-separated)",
            value=_default_hi,
            key="ifar_highlight",
        )

    # Parse highlighted run IDs
    highlight_ids: list[int] = []
    for tok in highlight_raw.split(","):
        tok = tok.strip()
        if tok.isdigit():
            highlight_ids.append(int(tok))

    # ── Loss filter ───────────────────────────────────────────────────
    loss_min = st.slider("Min Loss (colour floor)", 0.0, 1.0, 0.0, step=0.05,
                          key="ifar_loss_min")
    df_plot = df[df["Loss"] >= loss_min] if "Loss" in df.columns else df

    # ── Build figure ──────────────────────────────────────────────────
    fig = go.Figure()

    # All runs: coloured by Loss (RdYlGn)
    if "Loss" in df_plot.columns:
        fig.add_trace(go.Scatter(
            x=df_plot["Fuel Adiabat"],
            y=df_plot["Shell IFAR"],
            mode="markers",
            name="All runs",
            marker=dict(
                color=df_plot["Loss"],
                colorscale="RdYlGn",
                cmin=0.0, cmax=1.0,
                size=4,
                opacity=0.7,
                colorbar=dict(title="Loss", thickness=15),
            ),
            customdata=np.column_stack([
                df_plot["Run Index"].values,
                df_plot["Loss"].values,
            ]),
            hovertemplate=(
                "Run: %{customdata[0]:.0f}<br>"
                "Adiabat: %{x:.3f}<br>"
                "IFAR: %{y:.3f}<br>"
                "Loss: %{customdata[1]:.5f}<extra></extra>"
            ),
        ))

    # Highlighted runs (cyan circles)
    if highlight_ids:
        hi_df = df[df["Run Index"].isin(highlight_ids)]
        if not hi_df.empty:
            fig.add_trace(go.Scatter(
                x=hi_df["Fuel Adiabat"],
                y=hi_df["Shell IFAR"],
                mode="markers+text",
                name="Highlighted",
                marker=dict(
                    color="cyan", size=7,
                    line=dict(color="black", width=1.2),
                ),
                text=hi_df["Run Index"].astype(int).astype(str),
                textposition="top center",
                textfont=dict(size=10, color="black"),
                customdata=hi_df[["Run Index", "Loss"]].values if "Loss" in hi_df.columns else hi_df[["Run Index"]].values,
                hovertemplate="Run: %{customdata[0]:.0f}<br>Adiabat: %{x:.3f}<br>IFAR: %{y:.3f}<extra></extra>",
            ))

    # IFAR = 20 × (α/3)^1.1 reference curve
    a_arr = np.linspace(0, float(x_lim), 500)
    ifar_arr = 20.0 * (a_arr / 3.0) ** 1.1
    fig.add_trace(go.Scatter(
        x=a_arr, y=ifar_arr,
        mode="lines",
        name="IFAR = 20×(α/3)<sup>1.1</sup>",
        line=dict(color="black", dash="dash", width=2),
    ))

    fig.update_layout(
        title="IFAR vs Adiabat (at R<sub>α₂/₃</sub>)",
        xaxis=dict(title="Adiabat", range=[0, x_lim]),
        yaxis=dict(title="IFAR",    range=[0, y_lim]),
        height=650,
        legend=dict(orientation="v", x=1.12, y=1.0),
        plot_bgcolor="white",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E0E0E0")
    fig.update_yaxes(showgrid=True, gridcolor="#E0E0E0")
    st.plotly_chart(fig, use_container_width=True)

    # ── Summary of highlighted runs ────────────────────────────────────
    if highlight_ids:
        hi_df2 = df[df["Run Index"].isin(highlight_ids)].copy()
        if not hi_df2.empty:
            _hi_cols = [
                "Run Index", "Loss", "Chi no alpha",
                "Fuel Adiabat", "Shell IFAR",
                "Picket Power (TW)", "Foot Power (TW)", "Pulse Delay (ps)",
                "Rise Time (ps)", "Foot Time (ps)",
                "Outer Radius (µm)", "Ablator Thickness (µm)", "Ice Thickness (m)",
            ]
            _hi_cols = [c for c in _hi_cols if c in hi_df2.columns]
            hi_df2["Run Index"] = hi_df2["Run Index"].astype(int)
            _hi_fmt = {
                "Loss": "{:.5f}", "Chi no alpha": "{:.5f}",
                "Fuel Adiabat": "{:.3f}", "Shell IFAR": "{:.3f}",
                "Picket Power (TW)": "{:.3f}", "Foot Power (TW)": "{:.3f}",
                "Pulse Delay (ps)": "{:.1f}", "Rise Time (ps)": "{:.1f}",
                "Foot Time (ps)": "{:.1f}", "Outer Radius (µm)": "{:.1f}",
                "Ablator Thickness (µm)": "{:.2f}", "Ice Thickness (m)": "{:.3e}",
            }
            _hi_fmt = {k: v for k, v in _hi_fmt.items() if k in _hi_cols}
            _hi_df_out = hi_df2[_hi_cols].reset_index(drop=True)
            _hi_num = [c for c in _hi_df_out.columns if _hi_df_out[c].dtype.kind in "iufc"]
            st.dataframe(
                _hi_df_out.style.format(_hi_fmt)
                          .set_properties(subset=_hi_num, **{"text-align": "center"}),
                use_container_width=True,
            )


# ============================================================
# TAB 4 — Lagrangian Streaks  (helpers)
# ============================================================

def _prepare_and_submit_streak_run(run_idx: int) -> None:
    """
    Copy input decks for run_idx into output_run_input_decks/,
    edit them for streak output, update Chimera_submission.pbs, and qsub.
    All status messages are appended to st.session_state["_streak_prep_status"].
    """
    import shutil as _shutil
    import subprocess as _sp

    msgs: list = []

    def _push(kind: str, text: str) -> None:
        msgs.append((kind, text))
        st.session_state["_streak_prep_status"] = msgs[:]

    def _replace_in_file(path: Path, search: str, replace: str) -> None:
        if path.exists():
            data = path.read_text()
            new_data = data.replace(search, replace)
            if new_data != data:
                path.write_text(new_data)

    idx = f"{run_idx:06d}"
    _push("info", f"Looking for run xy{idx}…")

    src_input = BASE_DIR / f"runs_1d_noCBET_noband_nozoom/xy{idx}/input_{idx}.f90"
    if not src_input.exists():
        _push("error", f"Run xy{idx} not found — expected at `{src_input}`")
        return
    _push("success", f"Run xy{idx} found.")

    # --- Copy decks ---
    dest_root   = BASE_DIR / "output_run_input_decks"
    destination = dest_root / f"xy{idx}"

    if destination.exists():
        _push("info", f"`{destination.name}` already exists — skipping copy.")
    else:
        destination.mkdir(parents=True, exist_ok=True)
        targets_dir = BASE_DIR / "targets_1d_noCBET_noband_nozoom"
        pulses_dir  = BASE_DIR / "pulses_1d_noCBET_noband_nozoom"
        srcs = [
            BASE_DIR / f"runs_1d_noCBET_noband_nozoom/xy{idx}/input_{idx}.f90",
            BASE_DIR / f"SOLAS_input_decks_1d_noCBET_noband_nozoom/SOLAS_input_{idx}.f90",
            targets_dir / f"target_{idx}.f90",
            pulses_dir  / f"pulse_{idx}.csv",
        ]
        missing = []
        for src in srcs:
            if src.exists():
                _shutil.copy2(src, destination / src.name)
            else:
                missing.append(src.name)
        if missing:
            _push("warning", f"Missing (non-fatal): {', '.join(missing)}")
        _push("success", "Input decks copied.")

    # --- Edit decks ---
    gorgon = destination / f"input_{idx}.f90"
    solas  = destination / f"SOLAS_input_{idx}.f90"
    _replace_in_file(gorgon, "l_streak = .false", "l_streak = .true")
    _replace_in_file(gorgon,
                     "output_dir = './runs_1d_noCBET_noband_nozoom/'",
                     "output_dir = './single_run_outputs/'")
    _replace_in_file(solas,
                     "laser_test_output_dir = './test_outputs/'",
                     "laser_test_output_dir = './single_run_outputs/'")
    _push("success", "Input decks edited (streaks enabled, output dir updated).")

    # --- Update Chimera_submission.pbs ---
    pbs_path = BASE_DIR / "Chimera_submission.pbs"
    if not pbs_path.exists():
        _push("error", "`Chimera_submission.pbs` not found — cannot submit.")
        return
    pbs_data = pbs_path.read_text()
    old_idx_m = re.search(r"xy(\d{6})", pbs_data)
    if old_idx_m:
        old_idx = old_idx_m.group(1)
        pbs_data = pbs_data.replace(old_idx, idx)          # replace bare 6-digit number
        pbs_data = pbs_data.replace(f"xy{old_idx}", f"xy{idx}")  # and the xy prefix
    # Belt-and-braces: replace any remaining xy######
    pbs_data = re.sub(r"xy\d{6}", f"xy{idx}", pbs_data)
    pbs_path.write_text(pbs_data)
    _push("success", "`Chimera_submission.pbs` updated.")

    # --- Submit ---
    try:
        result = _sp.run(
            ["qsub", "Chimera_submission.pbs"],
            cwd=str(BASE_DIR),
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0:
            job_id = result.stdout.strip()
            st.session_state["_streak_job_id"]      = job_id
            st.session_state["_streak_pending_run"] = f"xy{idx}"
            _push("success", f"Job submitted: `{job_id}`")
            _push("info",    "Waiting for simulation to complete… "
                             "Click **Check job status** to refresh.")
        else:
            _push("error", f"qsub failed:\n```\n{result.stderr.strip()}\n```")
    except Exception as exc:
        _push("error", f"Submission error: {exc}")


def render_streaks(df: "pd.DataFrame") -> None:
    st.header("Lagrangian Streaks Viewer")

    SINGLE_RUN_DIR.mkdir(parents=True, exist_ok=True)
    run_dirs  = sorted([d for d in SINGLE_RUN_DIR.iterdir() if d.is_dir()])
    _extra    = st.session_state.get("_streak_extra_runs", [])
    _dir_names = {d.name for d in run_dirs}
    run_names = [d.name for d in run_dirs] + [r for r in _extra if r not in _dir_names]

    # Default for "prepare new run": highest-Loss run not already in the dropdown
    _existing_idxs: set = set()
    for _rn in run_names:
        _m = re.search(r"\d+", _rn)
        if _m:
            _existing_idxs.add(int(_m.group()))
    _default_new_idx = 1
    if "Loss" in df.columns and "Run Index" in df.columns:
        for _ridx in df.sort_values("Loss", ascending=False)["Run Index"].astype(int):
            if _ridx not in _existing_idxs:
                _default_new_idx = int(_ridx)
                break

    # ---- Selector row + submission panel (bottom-aligned so boxes sit on same line) ----
    sel_col, num_col, btn_col = st.columns([3, 3, 2], vertical_alignment="bottom")

    with sel_col:
        if run_names:
            selected_run = st.selectbox("Select run", run_names, index=0)
        else:
            selected_run = None
            st.selectbox("Select run", ["(none)"], disabled=True)

    with num_col:
        new_run_num = st.number_input(
            "Or prepare a new run (index)",
            min_value=1, max_value=999999,
            value=_default_new_idx, step=1, key="streak_new_run_idx", format="%d",
        )

    with btn_col:
        if st.button("Prepare & Submit", type="primary",
                     use_container_width=True, key="streak_submit_btn"):
            import time as _t
            st.session_state["_streak_prep_status"]    = []
            st.session_state["_streak_notif_batch"]    = 0
            st.session_state["_streak_notif_batch_time"] = _t.time()
            st.session_state.pop("_streak_job_check_result", None)
            _prepare_and_submit_streak_run(int(new_run_num))
            st.rerun()

    # ---- Batched auto-fading notification bars (max 2 visible, 3 s each) ----
    import time as _t
    _msgs     = st.session_state.get("_streak_prep_status", [])
    _job_id   = st.session_state.get("_streak_job_id")
    _pend_run = st.session_state.get("_streak_pending_run")

    if _msgs:
        st.markdown("---")
        _batch  = st.session_state.get("_streak_notif_batch", 0)
        _bstart = st.session_state.get("_streak_notif_batch_time", _t.time())
        _age    = _t.time() - _bstart
        _n_batches = (_len := len(_msgs), (_len + 1) // 2)[1]

        if _age >= 3.0:
            if _batch + 1 < _n_batches:          # more batches to show
                _batch += 1
                _age    = 0.0
                _bstart = _t.time()
                st.session_state["_streak_notif_batch"]      = _batch
                st.session_state["_streak_notif_batch_time"] = _bstart
            else:                                # all batches shown → clear
                for _k in ("_streak_prep_status", "_streak_notif_batch",
                           "_streak_notif_batch_time"):
                    st.session_state.pop(_k, None)
                _msgs = []

        if _msgs:
            _remaining = max(0.3, 3.0 - _age)
            _cmap = {
                "info":    ("#1C39BB", "#EEF0FC"),
                "success": ("#1E6E32", "#ECFAEF"),
                "warning": ("#7D4E00", "#FFF8E1"),
                "error":   ("#8B0000", "#FEEDED"),
            }
            _bars = ""
            for _k, _tx in _msgs[_batch * 2 : _batch * 2 + 2]:
                _fg, _bg = _cmap.get(_k, ("#333", "#F5F5F5"))
                _bars += (f'<div style="background:{_bg};color:{_fg};'
                          f'border-left:4px solid {_fg};padding:12px 16px;'
                          f'border-radius:4px;margin-bottom:8px;font-size:14px;">'
                          f'{_tx}</div>')
            st.markdown(
                f'<style>.sn-wrap{{animation:snFade {_remaining:.2f}s forwards}}'
                f'@keyframes snFade{{0%,50%{{opacity:1}}'
                f'100%{{opacity:0;max-height:0;overflow:hidden}}}}</style>'
                f'<div class="sn-wrap">{_bars}</div>',
                unsafe_allow_html=True,
            )

    # ---- Job status check (inline result next to button) ----
    if _job_id and _pend_run:
        import subprocess as _sp
        if _msgs:
            st.markdown("")
        _chk_col, _stat_col = st.columns([1, 3], vertical_alignment="center")
        with _chk_col:
            _check_clicked = st.button("↺ Check job status", key="streak_check_status")
        with _stat_col:
            if _check_clicked:
                try:
                    _r = _sp.run(["qstat", "-f", _job_id],
                                 capture_output=True, text=True, timeout=15)
                    if _r.returncode != 0:
                        _ex2 = st.session_state.get("_streak_extra_runs", [])
                        if _pend_run not in _ex2:
                            _ex2.append(_pend_run)
                        st.session_state["_streak_extra_runs"] = _ex2
                        st.session_state.pop("_streak_job_id",      None)
                        st.session_state.pop("_streak_pending_run", None)
                        st.session_state.pop("_streak_job_check_result", None)
                        st.session_state["_streak_prep_status"]      = [("success", f"Streaks are now available for **{_pend_run}**! Select it from the dropdown.")]
                        st.session_state["_streak_notif_batch"]      = 0
                        st.session_state["_streak_notif_batch_time"] = _t.time()
                        st.rerun()
                    else:
                        _state, _elapsed = "unknown", None
                        for _line in _r.stdout.split("\n"):
                            _line = _line.strip()
                            if _line.startswith("job_state"):
                                _state = _line.split("=")[-1].strip()
                            elif _line.startswith("resources_used.walltime"):
                                _elapsed = _line.split("=")[-1].strip()
                        if _state == "Q":
                            st.session_state["_streak_job_check_result"] = ("warning", "Job in queue")
                        elif _state == "R":
                            _rmsg = "Job running"
                            if _elapsed:
                                _rmsg += f" — elapsed: **{_elapsed}**"
                            st.session_state["_streak_job_check_result"] = ("info", _rmsg)
                        else:
                            st.session_state["_streak_job_check_result"] = ("info", f"Job state: {_state}")
                except Exception as _exc:
                    st.session_state["_streak_job_check_result"] = ("error", f"Status check failed: {_exc}")

            _res = st.session_state.get("_streak_job_check_result")
            if _res:
                _rk, _rt = _res
                getattr(st, _rk)(_rt)

    if selected_run is None:
        return

    # ---- Load data for selected run ----
    run_dir = SINGLE_RUN_DIR / selected_run

    # Extract numeric run index (e.g. "xy004400" → "004400")
    _m = re.match(r"xy(\d+)", selected_run)
    run_index = _m.group(1) if _m else selected_run

    ld = load_lagrangian_streaks(str(run_dir), run_index)

    if "_error" in ld:
        st.error(f"Failed to load Lagrangian streaks for **{selected_run}**:\n\n```\n{ld['_error']}\n```")
        return

    time_arr   = ld.get("Time")
    n_lagr     = ld.get("n_lagr_points", 250)
    lsd        = ld.get("lagr_streak_dict", {})
    avail_vars = list(lsd.keys())

    if time_arr is not None:
        st.caption(
            f"**{selected_run}** — {len(avail_vars)} variables  |  "
            f"{time_arr.min()*1e9:.3f} – {time_arr.max()*1e9:.3f} ns  |  "
            f"{len(time_arr)} time steps  |  {n_lagr} tracers"
        )

    # ---- Controls ----
    ctl1, ctl2, ctl3 = st.columns([2, 2, 4])
    with ctl1:
        priority = ["|dPdr|/P", "dPdr", "Rho", "rho_DT", "T_elec", "T_ion",
                    "n_elec", "adiabat", "Vel", "laser_intensity",
                    "laser_power_deposition", "P_total"]
        sorted_vars = [v for v in priority if v in avail_vars] + \
                      [v for v in avail_vars if v not in priority]
        sel_var = st.selectbox("Streak variable", sorted_vars)
    with ctl2:
        colorscale = st.selectbox("Colour map",
                                   ["Viridis", "Inferno", "Plasma", "Hot", "RdBu", "Jet"],
                                   index=0)
    with ctl3:
        if time_arr is not None:
            t_idx = st.slider("Time cursor (index)", 0, len(time_arr)-1,
                              len(time_arr)//2, help="Shown as vertical line on heatmap")
        else:
            t_idx = 0

    ov1, ov2, ov3 = st.columns([2, 2, 4])
    with ov1:
        use_log = st.checkbox("Log colour scale", value=False)
    with ov2:
        show_power = st.checkbox("Show laser power overlay", value=True)
    with ov3:
        show_adiabat = st.checkbox("Show adiabat overlay", value=True)

    # ---- Main Lagrangian heatmap ----
    arr = lsd.get(sel_var)
    if arr is None:
        st.warning(f"Variable '{sel_var}' not available.")
    elif arr.ndim != 2:
        st.warning(f"Variable {sel_var} is not 2D (shape: {arr.shape}).")
        st.line_chart(arr)
    else:
        Nt, Nl = arr.shape  # (time steps, Lagrangian tracers)
        t_axis = (time_arr * 1e9) if (time_arr is not None and len(time_arr) == Nt) else np.arange(Nt)
        l_axis = np.arange(Nl)  # Lagrangian tracer index 0 … n_lagr-1

        arr_plot = arr.copy()
        if use_log:
            arr_plot = np.abs(arr_plot)
            arr_plot = np.where(arr_plot > 0, arr_plot, np.nan)
            z_data = np.log10(arr_plot)
            _cb = dict(
                title=f"|{sel_var}|",
                len=0.85, x=1.08,
                tickvals=[0, 1, 2, 3, 4, 5, 6],
                ticktext=["1", "10", "100", "1k", "10k", "100k", "1M"],
            )
            _zmin, _zmax = 0, 6
        else:
            z_data = arr_plot
            _cb = dict(
                title=sel_var,
                len=0.85, x=1.08,
                tickvals=[0, 2e5, 4e5, 6e5, 8e5, 1e6],
                ticktext=["0", "0.2M", "0.4M", "0.6M", "0.8M", "1M"],
            )
            _zmin, _zmax = 0, 1e6

        # Heatmap: Time on X, Lagrangian tracer index on Y
        # z shape must be (ny, nx) = (Nl, Nt) → transpose from (Nt, Nl)
        fig = go.Figure()
        fig.add_trace(go.Heatmap(
            x=t_axis,
            y=l_axis,
            z=z_data.T,
            zmin=_zmin,
            zmax=_zmax,
            colorscale=colorscale,
            colorbar=_cb,
            hovertemplate="t: %{x:.4f} ns<br>Tracer: %{y}<br>z: %{z:.3f}<extra></extra>",
        ))

        # Time cursor — vertical line
        if time_arr is not None:
            fig.add_vline(
                x=time_arr[t_idx] * 1e9,
                line_dash="dash", line_color="white", line_width=1.5,
                annotation_text=f"t={time_arr[t_idx]*1e9:.3f} ns",
                annotation_font_color="white",
            )

        # Overlays: laser power (lime/cyan) and adiabat (red) from stored diagnostic data
        max_pow = 25.0
        t_diag_ns   = ld.get("diag_time")
        P_inc_TW    = ld.get("P_inc_TW")
        frac_abs    = ld.get("frac_abs")
        fuel_adiabat = ld.get("fuel_adiabat")

        if t_diag_ns is not None:
            t_diag_ns_plot = t_diag_ns * 1e9

            if show_power and P_inc_TW is not None:
                # Black outline layer (drawn first, thicker)
                fig.add_trace(go.Scatter(
                    x=t_diag_ns_plot, y=P_inc_TW,
                    mode="lines", showlegend=False,
                    line=dict(color="black", width=5),
                    yaxis="y2", hoverinfo="skip",
                ))
                # Green fill layer on top
                fig.add_trace(go.Scatter(
                    x=t_diag_ns_plot, y=P_inc_TW,
                    mode="lines", name="P_inc",
                    line=dict(color="#00AA00", width=3),
                    yaxis="y2",
                ))
                if frac_abs is not None:
                    P_dep = P_inc_TW * frac_abs
                    fig.add_trace(go.Scatter(
                        x=t_diag_ns_plot, y=P_dep,
                        mode="lines", name="P_dep",
                        line=dict(color="cyan", width=2, dash="dash"),
                        yaxis="y2",
                    ))

            if show_adiabat and fuel_adiabat is not None:
                fig.add_trace(go.Scatter(
                    x=t_diag_ns_plot, y=fuel_adiabat,
                    mode="lines", name="Adiabat",
                    line=dict(color="red", width=2),
                    yaxis="y3",
                ))

        t_max = float(t_axis.max()) if len(t_axis) > 0 else 3.0
        fig.update_layout(
            title=f"{sel_var} streak — {selected_run}",
            xaxis=dict(title="Time (ns)", range=[0, t_max], domain=[0, 0.90]),
            yaxis=dict(title="Lagrangian tracer index", range=[0, Nl]),
            yaxis2=dict(
                overlaying="y", side="right", anchor="x",
                title="Power (TW)",
                range=[0, max_pow],
                showgrid=False,
                tickfont=dict(color="#00AA00", size=12),
                title_font=dict(color="#00AA00", size=13),
            ),
            yaxis3=dict(
                overlaying="y", side="right", anchor="free", position=0.96,
                title="Adiabat",
                range=[0, 10],
                showgrid=False,
                tickfont=dict(color="#CC2200", size=12),
                title_font=dict(color="#CC2200", size=13),
            ),
            height=650,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            margin=dict(l=60, r=130, t=80, b=50),
        )
        st.plotly_chart(fig, use_container_width=True)

        # ---- Lagrangian profile at selected time ----
        st.subheader(
            f"Lagrangian Profile at t = {time_arr[t_idx]*1e9:.3f} ns"
            if time_arr is not None else "Lagrangian Profile at selected time"
        )
        profile = arr[t_idx, :]
        fig_prof = go.Figure()
        fig_prof.add_trace(go.Scatter(
            x=l_axis, y=profile,
            mode="lines",
            line=dict(color="#4472C4", width=2),
        ))
        if use_log:
            fig_prof.update_yaxes(type="log")
        fig_prof.update_layout(
            xaxis_title="Lagrangian tracer index",
            yaxis_title=sel_var,
            height=280,
            margin=dict(t=20, b=40),
        )
        st.plotly_chart(fig_prof, use_container_width=True)

    st.divider()

    # ---- Eulerian streak overview (dd_all_streaks_plot equivalent) ----
    st.subheader("Eulerian Streak Overview")
    esd = load_eulerian_streaks(str(run_dir), run_index)

    if "_error" in esd:
        st.error(
            f"Could not load Eulerian streaks:\n\n```\n{esd['_error']}\n```"
        )
    else:
        _tt = esd["tt_x_streak"]   # (Nt, Nr), seconds
        _xx = esd["xx_t_streak"]   # (Nt, Nr), metres
        _sd = esd["streak_dict"]   # {name: (Nt, Nr)}

        # Critical density for w_laser = 5.316e15 rad/s (same as dd_all_streaks_plot)
        _w_laser = 5.316e15
        _ncrit = (9.109383632e-31 * 8.8541878188e-12 / (1.60217662e-19)**2) * _w_laser**2

        import matplotlib.pyplot as _plt
        from matplotlib.colors import LogNorm as _LogNorm, Normalize as _Normalize
        from mpl_toolkits.axes_grid1 import make_axes_locatable as _mad

        fig_all, axs = _plt.subplots(3, 2, figsize=(14, 14))

        def _streak_panel(ax, key, xscal, yscal, zscal, cs, cmap,
                          vmin, vmax, xlabel, ylabel, cblabel):
            arr = _sd.get(key)
            if arr is None:
                ax.text(0.5, 0.5, f"'{key}' not available",
                        ha="center", va="center", transform=ax.transAxes)
                return
            norm = _LogNorm(vmin=vmin, vmax=vmax) if cs == "log" \
                else _Normalize(vmin=vmin, vmax=vmax)
            mesh = ax.pcolormesh(
                _tt * xscal, _xx * yscal, arr.T * zscal,
                norm=norm, cmap=cmap, shading="nearest",
            )
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            divider = _mad(ax)
            cax = divider.append_axes("right", size="5%", pad=0.02)
            cb = fig_all.colorbar(mesh, cax=cax)
            cb.set_label(cblabel)

        # [0,0] n_elec — binary, log, in units of n_crit
        _ne = _sd.get("n_elec")
        if _ne is not None:
            _lc = np.ceil(np.log10(float(np.max(_ne / _ncrit))))
            _streak_panel(axs[0][0], "n_elec",
                          xscal=1e9, yscal=1e6, zscal=1.0 / _ncrit,
                          cs="log", cmap="binary",
                          vmin=10**(_lc - 6), vmax=10**_lc,
                          xlabel=r"Time (ns)", ylabel=r"Radius ($\mu$m)",
                          cblabel=r"$n_e$ ($n_{crit}$)")
        else:
            _streak_panel(axs[0][0], "n_elec", 1e9, 1e6, 1.0, "log", "binary",
                          1e-1, 1e5, r"Time (ns)", r"Radius ($\mu$m)", r"$n_e$ ($n_{crit}$)")

        # [0,1] laser_power_deposition — jet, log, W/m³
        _pd = _sd.get("laser_power_deposition")
        if _pd is not None:
            _lc = np.ceil(np.log10(float(np.max(_pd))))
            _streak_panel(axs[0][1], "laser_power_deposition",
                          xscal=1e9, yscal=1e6, zscal=1.0,
                          cs="log", cmap="jet",
                          vmin=10**(_lc - 6), vmax=10**_lc,
                          xlabel=r"Time (ns)", ylabel=r"Radius ($\mu$m)",
                          cblabel=r"$P_{dep}$ ($Wm^{-3}$)")
        else:
            _streak_panel(axs[0][1], "laser_power_deposition", 1e9, 1e6, 1.0,
                          "log", "jet", 1e18, 1e24,
                          r"Time (ns)", r"Radius ($\mu$m)", r"$P_{dep}$ ($Wm^{-3}$)")

        # [1,0] T_elec — inferno, log, keV (fixed 1e-2 – 1e2 keV)
        _streak_panel(axs[1][0], "T_elec",
                      xscal=1e9, yscal=1e6, zscal=1e-3,
                      cs="log", cmap="inferno",
                      vmin=1e-2, vmax=1e2,
                      xlabel=r"Time (ns)", ylabel=r"Radius ($\mu$m)",
                      cblabel=r"$T_e$ (keV)")

        # [1,1] P_total — viridis, log, J/m³
        _pt = _sd.get("P_total")
        if _pt is not None:
            _lc = np.ceil(np.log10(float(np.max(_pt))))
            _streak_panel(axs[1][1], "P_total",
                          xscal=1e9, yscal=1e6, zscal=1.0,
                          cs="log", cmap="viridis",
                          vmin=10**(_lc - 7), vmax=10**_lc,
                          xlabel=r"Time (ns)", ylabel=r"Radius ($\mu$m)",
                          cblabel=r"Pressure ($Jm^{-3}$)")
        else:
            _streak_panel(axs[1][1], "P_total", 1e9, 1e6, 1.0,
                          "log", "viridis", 1e10, 1e17,
                          r"Time (ns)", r"Radius ($\mu$m)", r"Pressure ($Jm^{-3}$)")

        # [2,0] T_ion — inferno, log, keV (fixed 1e-2 – 1e2 keV)
        _streak_panel(axs[2][0], "T_ion",
                      xscal=1e9, yscal=1e6, zscal=1e-3,
                      cs="log", cmap="inferno",
                      vmin=1e-2, vmax=1e2,
                      xlabel=r"Time (ns)", ylabel=r"Radius ($\mu$m)",
                      cblabel=r"$T_i$ (keV)")

        # [2,1] Vel — seismic, linear, ×10⁶ m/s (symmetric about 0)
        _vel = _sd.get("Vel")
        if _vel is not None:
            _maxv = float(np.max(np.abs(_vel * 1e-6)))
            _streak_panel(axs[2][1], "Vel",
                          xscal=1e9, yscal=1e6, zscal=1e-6,
                          cs="linear", cmap="seismic",
                          vmin=-_maxv, vmax=_maxv,
                          xlabel=r"Time (ns)", ylabel=r"Radius ($\mu$m)",
                          cblabel=r"$V_r$ ($\times 10^6\ ms^{-1}$)")
        else:
            _streak_panel(axs[2][1], "Vel", 1e9, 1e6, 1e-6,
                          "linear", "seismic", -1.0, 1.0,
                          r"Time (ns)", r"Radius ($\mu$m)",
                          r"$V_r$ ($\times 10^6\ ms^{-1}$)")

        fig_all.suptitle(selected_run, fontsize=14)
        fig_all.tight_layout()
        st.pyplot(fig_all, use_container_width=True)
        _plt.close(fig_all)


# ============================================================
# TAB 5 — Surrogate Analysis (GP Cross-Validation)
# ============================================================

# Inverse unit conversions: dashboard display units -> SI (for GP State construction)
_DISPLAY_TO_SI = {
    "Picket Power (TW)":      1e12,
    "Foot Power (TW)":        1e12,
    "Pulse Delay (ps)":       1e-12,
    "Foot Time (ps)":         1e-12,
    "Rise Time (ps)":         1e-12,
    "Outer Radius (µm)":      1e-6,
    "Ablator Thickness (µm)": 1e-6,
    "Ice Thickness (m)":      1.0,
}

# SI column names matching what the notebook / domain expect
_SI_INPUT_NAMES = [
    "Picket Power (W)", "Foot Power (W)", "Pulse Delay (s)", "Foot Time (s)",
    "Rise Time(s)", "Outer Radius (m)", "Ablator Thickness (m)", "Ice Thickness (m)",
]

_DOMAIN_PATH = str(BASE_DIR / "domains" / "Domain_nozoom.json")


def _df_to_si_arrays(df_sub: pd.DataFrame):
    """Return (Xs_SI, Ys, Is) numpy arrays from a display-unit DataFrame."""
    cols = [c for c in INPUT_COLS if c in df_sub.columns]
    Xs = np.column_stack([df_sub[c].values * _DISPLAY_TO_SI[c] for c in cols])
    Ys = df_sub["Loss"].values.reshape(-1, 1)
    Is = df_sub["Run Index"].values.reshape(-1, 1)
    return Xs, Ys, Is, len(cols)


def _get_gpu_status() -> dict:
    """
    Check GPU availability at two levels:
      1. nvidia-smi  — is GPU hardware present on this node?
      2. PyTorch CUDA — can the Python process actually use it?
    """
    result: dict = {"smi_ok": False, "torch_ok": False}

    # Hardware check via nvidia-smi
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        result["smi_raw"] = proc.stdout.strip() if proc.returncode == 0 else proc.stderr.strip()
        if proc.returncode == 0 and proc.stdout.strip():
            rows = [r.strip() for r in proc.stdout.strip().splitlines() if r.strip()]
            result["smi_ok"] = True
            result["smi_names"] = [r.split(",")[0].strip() for r in rows]
            result["smi_mem_gb"] = [float(r.split(",")[1].strip()) / 1024 for r in rows]
    except FileNotFoundError:
        result["smi_raw"] = "nvidia-smi not found — no GPU driver on this node."
    except Exception as e:
        result["smi_raw"] = str(e)

    # Environment variables
    result["cuda_visible"] = os.environ.get("CUDA_VISIBLE_DEVICES", "(not set)")

    # Hostname
    try:
        result["hostname"] = subprocess.run(
            ["hostname"], capture_output=True, text=True, timeout=3
        ).stdout.strip()
    except Exception:
        result["hostname"] = "(unknown)"

    # Environment paths that affect CUDA visibility
    result["ld_library_path"] = os.environ.get("LD_LIBRARY_PATH", "(not set)")
    result["cuda_home"] = os.environ.get(
        "CUDA_HOME", os.environ.get("CUDA_ROOT", "(not set)")
    )

    # PyTorch CUDA check
    try:
        import torch
        result["torch_version"] = torch.__version__
        # torch.version.cuda is None when PyTorch was built without CUDA (CPU-only wheel)
        result["torch_cuda_build"] = getattr(torch.version, "cuda", None)
        result["torch_ok"] = torch.cuda.is_available()
        if result["torch_ok"]:
            n = torch.cuda.device_count()
            result["torch_names"] = [torch.cuda.get_device_name(i) for i in range(n)]
            result["torch_mem_gb"] = [
                torch.cuda.get_device_properties(i).total_memory / 1024**3
                for i in range(n)
            ]
    except Exception as e:
        result["torch_error"] = str(e)

    return result


# ============================================================
# Notebook-based GPU execution helpers
# ============================================================

def _submit_nb_gpu_job(notebook_filename: str, log_filename: str) -> "str | None":
    """Write a PBS batch script that executes *notebook_filename* on a GPU node
    via ``jupyter nbconvert --execute --inplace``, submit it with qsub, and
    return the job-id string on success (or None on failure)."""
    pbs_script = (
        "#!/bin/bash\n"
        "#PBS -l walltime=1:00:00\n"
        "#PBS -l select=1:ncpus=8:mem=32gb:ngpus=1:gpu_type=RTX6000\n"
        "#PBS -j oe\n"
        f"#PBS -o {BASE_DIR}/{log_filename}\n"
        f"cd {BASE_DIR}\n"
        'eval "$(~/miniforge3/bin/conda shell.bash hook)"\n'
        "conda activate gorgon_runner\n"
        "jupyter nbconvert --to notebook --execute --inplace "
        "--ExecutePreprocessor.timeout=3600 "
        f"{notebook_filename}\n"
    )
    pbs_path = BASE_DIR / f"_nb_{log_filename.replace('.log', '')}.pbs"
    pbs_path.write_text(pbs_script)
    try:
        r = subprocess.run(
            ["qsub", str(pbs_path)],
            capture_output=True, text=True, timeout=30, cwd=str(BASE_DIR),
        )
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return None


def _nb_job_state(job_id: str) -> "str | None":
    """Return PBS job state letter (Q/R/H/E/C) or None if job no longer in queue."""
    try:
        r = subprocess.run(
            ["qstat", "-f", job_id],
            capture_output=True, text=True, timeout=10,
        )
        for line in r.stdout.splitlines():
            if "job_state" in line:
                return line.split("=")[-1].strip()
    except Exception:
        pass
    return None


def _nb_gpu_section(
    *,
    notebook_filename: str,
    output_pngs: "list[str]",
    log_filename: str,
    session_key: str,
) -> None:
    """Shared UI for notebook-based GPU tabs.

    Displays existing PNG output(s) (if any), a submit button to launch a PBS
    GPU job, and live job-status feedback.
    """
    # ── Show existing outputs ──────────────────────────────────────────────
    existing = [p for p in (BASE_DIR / png for png in output_pngs) if p.exists()]
    if existing:
        st.success(
            f"**Last run output** — generated "
            f"{__import__('datetime').datetime.fromtimestamp(existing[0].stat().st_mtime).strftime('%Y-%m-%d %H:%M')}"
        )
        for img_path in existing:
            st.image(str(img_path), use_container_width=True)
        st.divider()

    # ── Job status / submit button ─────────────────────────────────────────
    job_id: "str | None" = st.session_state.get(session_key)

    if job_id is not None:
        state = _nb_job_state(job_id)
        if state in ("Q", "H"):
            st.info(f"Job **{job_id}** is queued (state: {state}).  Waiting for a GPU node…")
            if st.button("Cancel job", key=f"{session_key}_cancel"):
                try:
                    subprocess.run(["qdel", job_id], timeout=15)
                except Exception:
                    pass
                st.session_state.pop(session_key, None)
                st.rerun()
            st.stop()
        elif state == "R":
            st.info(f"Job **{job_id}** is **running** on a GPU node.  Outputs will appear here when complete.")
            col_r, col_c = st.columns([3, 1])
            with col_r:
                if st.button("Refresh", key=f"{session_key}_refresh"):
                    st.rerun()
            with col_c:
                if st.button("Cancel job", key=f"{session_key}_cancel"):
                    try:
                        subprocess.run(["qdel", job_id], timeout=15)
                    except Exception:
                        pass
                    st.session_state.pop(session_key, None)
                    st.rerun()
            st.stop()
        else:
            # Job finished or no longer in queue — clear state and re-render outputs
            st.session_state.pop(session_key, None)
            st.rerun()

    # No job running — show submit button
    st.markdown(
        f"Click **Run on GPU node** to submit a PBS batch job that executes "
        f"`{notebook_filename}` on an RTX6000 GPU node.  "
        f"Results will be saved as PNG and displayed here automatically."
    )
    if st.button(f"Run on GPU node", type="primary", key=f"{session_key}_submit"):
        jid = _submit_nb_gpu_job(notebook_filename, log_filename)
        if jid:
            st.session_state[session_key] = jid
            st.success(f"Job submitted: **{jid}**")
            st.rerun()
        else:
            st.error(
                "Failed to submit PBS job.  "
                "Check that `qsub` is available and the PBS scheduler is reachable."
            )

    # Log viewer (if log file exists)
    log_path = BASE_DIR / log_filename
    if log_path.exists():
        with st.expander("View job log"):
            lines = log_path.read_text().splitlines()
            st.code("\n".join(lines[-100:]), language="text")


# ============================================================
# TAB — Surrogate Analysis (notebook-based GPU execution)
# ============================================================

def render_surrogate(df: pd.DataFrame) -> None:
    st.header("Surrogate Analysis — GP Cross-Validation")
    st.caption(
        "Trains a single-fidelity GP surrogate on all run data and evaluates it "
        "via k-fold cross-validation.  Runs `mf_new_singlefid_surr.ipynb` on a "
        "GPU compute node via PBS."
    )
    st.divider()
    _nb_gpu_section(
        notebook_filename="mf_new_singlefid_surr.ipynb",
        output_pngs=["singlefid_all.png", "singlefid_kfold.png"],
        log_filename="nb_surr.log",
        session_key="_nb_surr_job_id",
    )


# ============================================================
# TAB — Parameter Space
# ============================================================
def render_parameter_space(df: pd.DataFrame) -> None:
    st.header("Parameter Space")
    st.caption(
        "Surrogate-predicted optimal χ as each input parameter is swept, "
        "maximising over all other inputs.  "
        "Runs `plot_vs_parameter.ipynb` on a GPU compute node via PBS."
    )
    st.divider()
    _nb_gpu_section(
        notebook_filename="plot_vs_parameter.ipynb",
        output_pngs=["optimise_vs_param.png"],
        log_filename="nb_ps.log",
        session_key="_nb_ps_job_id",
    )


# ============================================================
# TAB 6 — Run Browser
# ============================================================
def render_run_browser(df: pd.DataFrame) -> None:
    st.header("Run Browser")

    df = df.copy()
    df["_regime"] = df["Run Index"].apply(regime_name)
    df["Run Index"] = df["Run Index"].astype(int)

    avail_inputs = [c for c in INPUT_COLS if c in df.columns]
    avail_outputs = [c for c in OUTPUT_COLS if c in df.columns]

    # ---- Filters ----
    with st.expander("Filters", expanded=True):
        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1:
            loss_lo = st.number_input("Min Loss", value=0.0, step=0.01)
            loss_hi = st.number_input("Max Loss", value=float(df["Loss"].max()), step=0.1)
        with fc2:
            phases_sel = st.multiselect(
                "Models",
                ["Sobol", "Probabilistic Threshold", "BO-GP", "BO-RF"],
                default=["Sobol", "Probabilistic Threshold", "BO-GP", "BO-RF"],
            )
        with fc3:
            idx_range = st.slider(
                "Run Index range",
                0, int(df["Run Index"].max()),
                (0, int(df["Run Index"].max())),
            )
        with fc4:
            sort_col = st.selectbox("Sort by", ["Loss"] + [c for c in avail_outputs if c != "Loss"], index=0)
            sort_asc = st.checkbox("Ascending", value=False)

    mask = (
        df["Loss"].between(loss_lo, loss_hi)
        & df["_regime"].isin(phases_sel)
        & df["Run Index"].between(idx_range[0], idx_range[1])
    )
    df_filt = df[mask].sort_values(sort_col, ascending=sort_asc).reset_index(drop=True)
    st.caption(f"Showing **{len(df_filt)}** of {len(df)} runs")

    # ---- Column selector ----
    default_show = [
        "Run Index", "_regime", "Loss", "Chi no alpha",
        "Fuel Adiabat", "Shell IFAR",
        "Picket Power (TW)", "Foot Power (TW)", "Pulse Delay (ps)",
        "Rise Time (ps)", "Foot Time (ps)",
        "Outer Radius (µm)", "Ablator Thickness (µm)", "Ice Thickness (m)",
    ]
    default_show = [c for c in default_show if c in df_filt.columns]
    show_cols = st.multiselect("Columns to display", df_filt.columns.tolist(),
                                default=default_show)
    if show_cols:
        fmt = {c: "{:.5f}" for c in ["Loss", "Chi no alpha"] if c in show_cols}
        fmt.update({c: "{:.3f}" for c in ["Fuel Adiabat", "Shell IFAR"] if c in show_cols})
        fmt.update({c: "{:.3f}" for c in ["Picket Power (TW)", "Foot Power (TW)"] if c in show_cols})
        fmt.update({c: "{:.1f}" for c in ["Pulse Delay (ps)", "Rise Time (ps)", "Foot Time (ps)",
                                           "Outer Radius (µm)"] if c in show_cols})
        fmt.update({c: "{:.2f}" for c in ["Ablator Thickness (µm)"] if c in show_cols})
        fmt.update({c: "{:.3e}" for c in ["DT Yield", "Stagnated Mass (kg)", "Ice Thickness (m)"] if c in show_cols})
        _filt_num = [c for c in show_cols if df_filt[c].dtype.kind in "iufc"]
        st.dataframe(
            df_filt[show_cols].style.format(fmt)
                .background_gradient(subset=["Loss"] if "Loss" in show_cols else [], cmap="RdYlGn")
                .set_properties(subset=_filt_num, **{"text-align": "center"}),
            use_container_width=True,
            height=420,
        )

    st.divider()

    # ---- Detail view ----
    st.subheader("Run Detail View")
    d1, d2 = st.columns([1, 2])
    with d1:
        best_run = int(df.loc[df["Loss"].idxmax(), "Run Index"])
        run_sel = st.number_input(
            "Run Index",
            min_value=int(df["Run Index"].min()),
            max_value=999999,
            value=best_run,
        )

    row = df[df["Run Index"] == run_sel]
    if row.empty:
        st.warning(f"Run {run_sel} not in current state file.")
        return
    row = row.iloc[0]

    with d1:
        st.markdown(f"**Model:** {row['_regime']}")
        for label, key in [
            ("Loss", "Loss"), ("Chi no alpha", "Chi no alpha"),
            ("Fuel Adiabat", "Fuel Adiabat"), ("Shell IFAR", "Shell IFAR"),
            ("DT Yield", "DT Yield"), ("Abs. Fraction", "Absorption Fraction"),
            ("Bang Time", "Bang Time (s)"), ("Imp. Velocity", "Implosion Velocity (m/s)"),
        ]:
            if key in row.index:
                val = row[key]
                if abs(val) < 1e-3 or abs(val) > 1e5:
                    st.metric(label, f"{val:.4e}")
                else:
                    st.metric(label, f"{val:.5f}")

    with d2:
        # Normalised input bar chart
        norm_vals, labels = [], []
        for c in avail_inputs:
            if c in df.columns:
                mn, mx = df[c].min(), df[c].max()
                norm_vals.append((row[c] - mn) / (mx - mn + 1e-30))
                labels.append(c.split(" (")[0])

        # Percentile rank
        percentile = [(df[c] < row[c]).mean() * 100 for c in avail_inputs if c in df.columns]

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=labels, y=norm_vals,
            marker_color=["#4472C4"] * len(labels),
            text=[f"{p:.0f}th" for p in percentile],
            textposition="outside",
            hovertemplate="%{x}<br>Normalised: %{y:.3f}<br>Percentile: %{text}<extra></extra>",
        ))
        fig_bar.update_layout(
            title=f"Input Parameters — Run {run_sel}  (normalised, with percentile rank)",
            yaxis=dict(range=[0, 1.15], title="Normalised value"),
            height=320,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # All outputs as a table
        out_rows = [(k, row[k]) for k in avail_outputs if k in row.index]
        out_df = pd.DataFrame(out_rows, columns=["Parameter", "Value"])
        st.dataframe(
            out_df.style.format({"Value": "{:.6g}"})
                  .set_properties(subset=["Value"], **{"text-align": "center"}),
            use_container_width=True, height=280,
        )

    st.divider()

    # ---- Side-by-side comparison ----
    st.subheader("Compare Two Runs")
    cmp1, cmp2 = st.columns(2)
    with cmp1:
        run_a = st.number_input("Run A", value=best_run, key="cmp_a",
                                 min_value=int(df["Run Index"].min()),
                                 max_value=999999)
    with cmp2:
        run_b = st.number_input("Run B", value=int(df["Run Index"].iloc[0]), key="cmp_b",
                                 min_value=int(df["Run Index"].min()),
                                 max_value=999999)

    ra = df[df["Run Index"] == run_a]
    rb = df[df["Run Index"] == run_b]
    if ra.empty or rb.empty:
        st.warning("One or both run indices not found.")
    else:
        ra, rb = ra.iloc[0], rb.iloc[0]
        cmp_params = avail_inputs + [c for c in avail_outputs if c in df.columns]
        cmp_df = pd.DataFrame({
            "Parameter": [c.split(" (")[0] for c in cmp_params],
            f"Run {run_a}": [ra[c] for c in cmp_params],
            f"Run {run_b}": [rb[c] for c in cmp_params],
            "Δ (A−B)": [ra[c] - rb[c] for c in cmp_params],
        })
        _cmp_num = [c for c in cmp_df.columns if cmp_df[c].dtype.kind in "iufc"]
        st.dataframe(
            cmp_df.style.format({f"Run {run_a}": "{:.5g}",
                                  f"Run {run_b}": "{:.5g}",
                                  "Δ (A−B)": "{:.5g}"})
                  .set_properties(subset=_cmp_num, **{"text-align": "center"}),
            use_container_width=True,
        )


# ============================================================
# Main entry
# ============================================================
def main() -> None:
    df, domain_config = render_sidebar()

    if df is None:
        st.stop()

    tabs = st.tabs([
        "📊 Overview",
        "⚡ IFAR vs Adiabat",
        "🎛️ Parameter Sensitivity",
        "📁 Lagrangian Streaks",
        "📈 Parameter Space",
        "🛠️ Surrogate Analysis",
        "🔍 Run Browser",
    ])

    with tabs[0]:
        render_overview(df)
    with tabs[1]:
        render_ifar_adiabat(df)
    with tabs[2]:
        render_sensitivity(df)
    with tabs[3]:
        render_streaks(df)
    with tabs[4]:
        render_parameter_space(df)
    with tabs[5]:
        render_surrogate(df)
    with tabs[6]:
        render_run_browser(df)


if __name__ == "__main__":
    main()
