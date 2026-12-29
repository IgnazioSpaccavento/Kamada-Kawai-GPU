#!/usr/bin/env bash
# =============================================================================
# profile_nsight.sh — Genera il file .ncu-rep per NVIDIA Nsight Compute
#
# USO (da Google Colab, in una cella di codice con il prefisso !):
#   !bash scripts/profile_nsight.sh [small|medium|large]
#
# Output:
#   /content/kk_profile.ncu-rep  →  scaricarlo e aprirlo in Nsight Compute
#
# Nsight Compute (GUI) è scaricabile gratis da developer.nvidia.com/nsight-compute
# Il roofline model si trova in:  Reports → Sections → Speed Of Light Roofline Chart
# =============================================================================
set -e

DATASET="${1:-small}"          # small=covid.gfa  medium=yeast.gfa  large=mhc.gfa
BINARY="./build/layout_proxy"
OUTDIR="/content"              # cambia in . se sei fuori Colab

case "$DATASET" in
  small)  GFA="data/covid.gfa"  ;;
  medium) GFA="data/yeast.gfa"  ;;
  large)  GFA="data/g10000.gfa"    ;;
  *)      GFA="$DATASET"        ;;   # path diretto
esac

echo "[profiler] dataset: $GFA"
echo "[profiler] binary:  $BINARY"

# Verifica che ncu sia disponibile
NCU=$(which ncu 2>/dev/null || echo "/usr/local/cuda/bin/ncu")
if [ ! -x "$NCU" ]; then
  echo "ERRORE: ncu non trovato. Prova: !apt-get install -y cuda-tools-12-x"
  exit 1
fi
echo "[profiler] ncu: $NCU  ($(${NCU} --version | head -1))"

# ---------------------------------------------------------------------------
# Profilo completo — include roofline, memory workload, compute workload.
# --launch-count 20: profila solo i primi 20 lanci di kernel (evita timeout
#   sulle GPU Colab che hanno molte iterazioni del loop KK).
# ---------------------------------------------------------------------------
echo ""
echo "=== Profilo completo (roofline + tutti i kernel) ==="
"$NCU" \
  --set full \
  --launch-count 20 \
  --export "${OUTDIR}/kk_profile" \
  --force-overwrite \
  "$BINARY" "$GFA" /dev/null --backend gpu

echo "→ scritto: ${OUTDIR}/kk_profile.ncu-rep"

# ---------------------------------------------------------------------------
# Profilo leggero — solo roofline, più veloce (utile su mhc.gfa).
# ---------------------------------------------------------------------------
echo ""
echo "=== Profilo roofline-only ==="
"$NCU" \
  --section SpeedOfLight_RooflineChart \
  --section SpeedOfLight \
  --launch-count 20 \
  --export "${OUTDIR}/kk_roofline" \
  --force-overwrite \
  "$BINARY" "$GFA" /dev/null --backend gpu

echo "→ scritto: ${OUTDIR}/kk_roofline.ncu-rep"

# ---------------------------------------------------------------------------
# Download automatico (solo se sei in Colab)
# ---------------------------------------------------------------------------
python3 - <<'EOF' 2>/dev/null && echo "→ download avviato dal browser" || true
try:
    from google.colab import files
    import os, glob
    for f in glob.glob("/content/*.ncu-rep"):
        print(f"Scarico {f} ...")
        files.download(f)
except Exception:
    pass
EOF

echo ""
echo "=== Come aprire il file ==="
echo "1. Scarica Nsight Compute da: https://developer.nvidia.com/nsight-compute"
echo "2. File → Open  → seleziona kk_profile.ncu-rep"
echo "3. Per il roofline: Sections → Speed Of Light Roofline Chart"
echo "4. Usa il dropdown 'Kernel' in alto per confrontare i tre kernel:"
echo "   - computeAllGradients_gpu"
echo "   - hessian_gpu"
echo "   - newMax_gpu"
