#!/usr/bin/env bash
# reorganize.sh
# ─────────────
# Reorganizes the Capstone repository into the production-ready
# gaze-monitoring-system layout.
#
# Run from the repository root:
#   chmod +x reorganize.sh && ./reorganize.sh
#
# Compatible with bash 4+ on Linux / macOS / WSL.

set -euo pipefail

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; GRAY='\033[0;37m'; NC='\033[0m'

echo -e "\n${CYAN}=== Gaze Monitoring System — Repository Reorganization ===${NC}"
echo "Working directory: $(pwd)"

# ── 1. Create target directories ──────────────────────────────────────────────
echo -e "\n${GRAY}--- Creating directories ---${NC}"
mkdir -p docs \
         prototypes/models \
         frontend/src/components \
         frontend/src/utils
echo -e "  ${GREEN}[OK]${NC} directory tree created"

# ── 2. docs/ — knowledge base, dataset references, research notes ─────────────
echo -e "\n${YELLOW}--- Moving docs ---${NC}"

move_if_exists() {
    local src="$1"; local dst="$2"
    if [ -e "$src" ]; then
        mv -f "$src" "$dst"
        echo -e "  ${GREEN}[MOVE]${NC} $src  →  $dst"
    else
        echo -e "  ${GRAY}[SKIP]${NC} $src (not found)"
    fi
}

move_if_exists "Table_1.docx"           docs/
move_if_exists "Table_2.docx"           docs/
move_if_exists "extracted_text.txt"     docs/
move_if_exists "parsed_html.txt"        docs/
move_if_exists "Students suspicious behaviors detection dataset fo.zip" docs/
move_if_exists "Students suspicious behaviors detection dataset for AI-powered online exam proctoring - Mendeley Data.html" docs/
move_if_exists "Students suspicious behaviors detection dataset for AI-powered online exam proctoring - Mendeley Data_files" docs/

# ── 3. prototypes/ — Python scripts & dataset CSV ─────────────────────────────
echo -e "\n${YELLOW}--- Moving Python scripts ---${NC}"

move_if_exists "realtime_proctoring.py"  prototypes/
move_if_exists "train_model.py"          prototypes/
move_if_exists "Students suspicious behaviors detection dataset_V1.csv" prototypes/

# ── 4. prototypes/models/ — ML artefacts & binary model files ─────────────────
echo -e "\n${YELLOW}--- Moving model artefacts ---${NC}"

for f in \
    rf_model.pkl model_columns.pkl \
    efficientdet.tflite face_detector.tflite \
    face_landmarker.task hand_landmarker.task \
    face_detector.caffemodel face_detector.prototxt \
    face_detection_yunet_2023mar.onnx yunet.onnx; do
    move_if_exists "$f" prototypes/models/
done

# ── 5. Patch model paths in Python scripts ────────────────────────────────────
echo -e "\n${YELLOW}--- Patching model paths in Python scripts ---${NC}"

MODELS=(
    rf_model.pkl model_columns.pkl
    efficientdet.tflite face_detector.tflite
    face_landmarker.task hand_landmarker.task
    face_detector.caffemodel face_detector.prototxt
    face_detection_yunet_2023mar.onnx yunet.onnx
)

for py in prototypes/*.py; do
    [ -f "$py" ] || continue
    for m in "${MODELS[@]}"; do
        # Replace bare "filename" strings with "models/filename"
        # Uses negative lookbehind to avoid double-patching already-prefixed strings
        sed -i "s|\"${m}\"|\"models/${m}\"|g" "$py"
    done
    echo -e "  ${GREEN}[PATCH]${NC} $py"
done

# ── 6. Cleanup ─────────────────────────────────────────────────────────────────
echo -e "\n${YELLOW}--- Cleaning up ---${NC}"

if [ -d "__pycache__" ]; then
    rm -rf __pycache__
    echo -e "  ${GRAY}[DEL]${NC}  __pycache__"
fi

# ── 7. Summary ─────────────────────────────────────────────────────────────────
echo -e "\n${CYAN}=== Done! Final structure ===${NC}"
find . -not -path './.git/*' -not -path './node_modules/*' \
       -not -path './frontend/node_modules/*' \
       | sort | sed 's|[^/]*/|  |g'

echo -e "\n${CYAN}Next steps:${NC}"
echo "  cd prototypes && python train_model.py"
echo "  cd frontend   && npm install && npm run dev"
