#!/bin/bash
# ============================================================
# Millefeuille Dashboard — launcher
#
# Usage:
#   ./launch_dashboard.sh           # uses default port 8501
#   ./launch_dashboard.sh 8502      # custom port
#
# On HPC (Imperial RCS) with GPU: run from inside a PBS
# interactive job or a JupyterHub GPU terminal, then
# port-forward from your local machine:
#
#   ssh -L 8501:<compute-node>:8501 <username>@login.hpc.ic.ac.uk
#
# Then open http://localhost:8501 in your browser.
# ============================================================

PORT="${1:-8501}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DASHBOARD="$SCRIPT_DIR/mf_dashboard.py"

# ---- Login-node guard ----
HOSTNAME_NOW="$(hostname)"
if echo "$HOSTNAME_NOW" | grep -qi "login"; then
    echo ""
    echo "============================================="
    echo "  WARNING  —  login node detected"
    echo "  Host: $HOSTNAME_NOW"
    echo "============================================="
    echo "  Login nodes have no GPU. The surrogate tab"
    echo "  will not see your GPU allocation."
    echo ""
    echo "  To request a GPU node, run:"
    echo ""
    echo "    qsub -I -l select=1:ncpus=8:mem=32gb:ngpus=1:gpu_type=RTX6000 -l walltime=8:00:00 -N dashboard"
    echo ""
    echo "  Then re-run this script from inside the job."
    echo ""
    echo "  To port-forward from your laptop:"
    echo "    ssh -L ${PORT}:<node>:${PORT} $(whoami)@login.hpc.ic.ac.uk"
    echo "============================================="
    echo ""
    read -r -p "  Continue in CPU-only mode? [y/n] " REPLY
    if [[ ! "$REPLY" =~ ^[Yy]$ ]]; then
        echo "  Aborted."
        exit 1
    fi
fi

# ---- Activate the gorgon_runner conda environment ----
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate gorgon_runner

# ---- GPU pre-flight check ----
# On HPC, CUDA_VISIBLE_DEVICES may be set by PBS but not inherited by a new
# bash session (e.g. a JupyterHub terminal). If it's an empty string we unset
# it so PyTorch can discover the GPU on its own.
if [ "${CUDA_VISIBLE_DEVICES+x}" = "x" ] && [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    echo "  [GPU] CUDA_VISIBLE_DEVICES was empty — unsetting so PyTorch can auto-detect."
    unset CUDA_VISIBLE_DEVICES
fi

# ---- libcuda.so.1 fix -------------------------------------------------------
# conda activation can strip the system lib path that contains libcuda.so.1
# (the NVIDIA driver stub).  PyTorch bundles the CUDA runtime itself but still
# needs libcuda.so.1 from the OS driver.  We search the most common locations
# and prepend the one that has it so the dynamic linker can find it.
_LIBCUDA_DIRS=(
    /usr/lib64
    /usr/lib/x86_64-linux-gnu
    /usr/local/cuda/lib64
    /usr/local/cuda/lib64/stubs
    /usr/local/cuda-13.0/lib64
    /usr/local/cuda-12.8/lib64
)
_FOUND_CUDA_DIR=""
for _d in "${_LIBCUDA_DIRS[@]}"; do
    if [ -f "$_d/libcuda.so.1" ] || [ -f "$_d/libcuda.so" ]; then
        _FOUND_CUDA_DIR="$_d"
        break
    fi
done
# Also try ldconfig as a fallback
if [ -z "$_FOUND_CUDA_DIR" ]; then
    _LC=$(ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1/{print $NF; exit}')
    if [ -n "$_LC" ]; then
        _FOUND_CUDA_DIR=$(dirname "$_LC")
    fi
fi

if [ -n "$_FOUND_CUDA_DIR" ]; then
    echo "  [GPU] libcuda.so found at $_FOUND_CUDA_DIR — prepending to LD_LIBRARY_PATH."
    export LD_LIBRARY_PATH="$_FOUND_CUDA_DIR:${LD_LIBRARY_PATH:-}"
else
    echo "  [GPU] libcuda.so.1 not found in standard locations (LD_LIBRARY_PATH may be incomplete)."
fi

# Quick torch CUDA sanity check — printed before Streamlit starts so you can
# see immediately whether GPU is available in this shell.
echo ""
echo "  [GPU pre-flight]"
python - <<'PYEOF'
import torch, os
avail = torch.cuda.is_available()
print(f"  torch            : {torch.__version__}")
print(f"  torch.version.cuda : {getattr(torch.version, 'cuda', 'None — CPU-only build')}")
print(f"  cuda available   : {avail}")
print(f"  CUDA_VISIBLE_DEVS: {os.environ.get('CUDA_VISIBLE_DEVICES', '(not set)')}")
if avail:
    n = torch.cuda.device_count()
    for i in range(n):
        mem = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"  GPU {i}            : {torch.cuda.get_device_name(i)} ({mem:.0f} GB)")
else:
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            print(f"  nvidia-smi sees  : {r.stdout.strip()} (but torch cannot access it)")
            print(f"  → Check CUDA driver compatibility with torch CUDA version above.")
        else:
            print("  nvidia-smi       : not found or failed")
    except Exception:
        print("  nvidia-smi       : not available")
PYEOF
echo ""

echo "============================================="
echo "  Millefeuille Dashboard"
echo "  Host    : $HOSTNAME_NOW"
echo "  Port    : $PORT"
echo "  Script  : $DASHBOARD"
echo "  Python  : $(python --version)"
echo "  Shared  : /rds/general/project/cifs/live/samahadi/Rewind/CodeOne"
echo "============================================="
echo ""
echo "  Open in browser:  http://localhost:$PORT"
echo ""
if echo "$HOSTNAME_NOW" | grep -qi "login"; then
    echo "  (Running on login node — GPU not available)"
else
    echo "  Port-forward from your laptop:"
    echo "    ssh -L ${PORT}:${HOSTNAME_NOW}:${PORT} $(whoami)@login.hpc.ic.ac.uk"
fi
echo "============================================="
echo ""

streamlit run "$DASHBOARD" \
    --server.port "$PORT" \
    --server.address localhost \
    --server.headless true \
    --browser.gatherUsageStats false
