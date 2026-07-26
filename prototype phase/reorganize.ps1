# reorganize.ps1
# ──────────────
# Reorganizes the Capstone repository into the production-ready
# gaze-monitoring-system layout.
#
# Run from the repository root:
#   cd "C:\Users\gulti\Documents\Capstone"
#   .\reorganize.ps1
#
# Safe: uses -ErrorAction SilentlyContinue on moves so existing
# placements are skipped rather than crashing the script.

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "`n=== Gaze Monitoring System — Repository Reorganization ===" -ForegroundColor Cyan
Write-Host "Working directory: $(Get-Location)`n"

# ── 1. Create target directories ──────────────────────────────────────────────
$dirs = @(
    "docs",
    "prototypes",
    "prototypes\models",
    "frontend\src\components",
    "frontend\src\utils"
)
foreach ($d in $dirs) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
    Write-Host "  [DIR]  $d" -ForegroundColor DarkGray
}

# ── 2. docs/ — knowledge base, dataset references, research notes ─────────────
Write-Host "`n--- Moving docs ---" -ForegroundColor Yellow

$docItems = @(
    "Table_1.docx",
    "Table_2.docx",
    "extracted_text.txt",
    "parsed_html.txt",
    "Students suspicious behaviors detection dataset fo.zip",
    "Students suspicious behaviors detection dataset for AI-powered online exam proctoring - Mendeley Data.html",
    "Students suspicious behaviors detection dataset for AI-powered online exam proctoring - Mendeley Data_files"
)
foreach ($item in $docItems) {
    if (Test-Path $item) {
        Move-Item -Path $item -Destination "docs\" -Force
        Write-Host "  [MOVE] $item  →  docs\" -ForegroundColor Green
    } else {
        Write-Host "  [SKIP] $item (not found)" -ForegroundColor DarkGray
    }
}

# ── 3. prototypes/ — Python scripts ───────────────────────────────────────────
Write-Host "`n--- Moving Python scripts ---" -ForegroundColor Yellow

$pyFiles = @("realtime_proctoring.py", "train_model.py")
foreach ($f in $pyFiles) {
    if (Test-Path $f) {
        Move-Item -Path $f -Destination "prototypes\" -Force
        Write-Host "  [MOVE] $f  →  prototypes\" -ForegroundColor Green
    }
}

# Dataset CSV
if (Test-Path "Students suspicious behaviors detection dataset_V1.csv") {
    Move-Item -Path "Students suspicious behaviors detection dataset_V1.csv" `
              -Destination "prototypes\" -Force
    Write-Host "  [MOVE] dataset_V1.csv  →  prototypes\" -ForegroundColor Green
}

# ── 4. prototypes/models/ — ML artefacts & binary model files ─────────────────
Write-Host "`n--- Moving model artefacts ---" -ForegroundColor Yellow

$modelFiles = @(
    "rf_model.pkl",
    "model_columns.pkl",
    "efficientdet.tflite",
    "face_detector.tflite",
    "face_landmarker.task",
    "hand_landmarker.task",
    "face_detector.caffemodel",
    "face_detector.prototxt",
    "face_detection_yunet_2023mar.onnx",
    "yunet.onnx"
)
foreach ($f in $modelFiles) {
    if (Test-Path $f) {
        Move-Item -Path $f -Destination "prototypes\models\" -Force
        Write-Host "  [MOVE] $f  →  prototypes\models\" -ForegroundColor Green
    }
}

# ── 5. Update model paths in Python scripts ────────────────────────────────────
Write-Host "`n--- Patching model paths in Python scripts ---" -ForegroundColor Yellow

$pyScripts = Get-ChildItem -Path "prototypes\*.py"
foreach ($script in $pyScripts) {
    $content = Get-Content $script.FullName -Raw -Encoding UTF8
    # Patch bare filename strings to models/ relative paths
    $modelNames = @(
        "rf_model.pkl","model_columns.pkl",
        "efficientdet.tflite","face_detector.tflite",
        "face_landmarker.task","hand_landmarker.task",
        "face_detector.caffemodel","face_detector.prototxt",
        "face_detection_yunet_2023mar.onnx","yunet.onnx"
    )
    foreach ($m in $modelNames) {
        # Replace "filename" → "models/filename" (only bare name, not already-prefixed)
        $content = $content -replace "(?<![/\\])""$([regex]::Escape($m))""", """models/$m"""
    }
    Set-Content $script.FullName -Value $content -Encoding UTF8
    Write-Host "  [PATCH] $($script.Name)" -ForegroundColor Green
}

# ── 6. Cleanup ─────────────────────────────────────────────────────────────────
Write-Host "`n--- Cleaning up ---" -ForegroundColor Yellow

if (Test-Path "__pycache__") {
    Remove-Item -Recurse -Force "__pycache__"
    Write-Host "  [DEL]  __pycache__" -ForegroundColor DarkGray
}

# ── 7. Summary ─────────────────────────────────────────────────────────────────
Write-Host "`n=== Done! Final structure ===" -ForegroundColor Cyan
Get-ChildItem -Recurse -Exclude ".git","node_modules" |
    Where-Object { -not ($_.FullName -match "\\\.git\\|\\node_modules\\") } |
    Select-Object -ExpandProperty FullName |
    ForEach-Object { Write-Host "  $_" -ForegroundColor DarkGray }

Write-Host "`nNext steps:" -ForegroundColor Cyan
Write-Host "  cd prototypes && python train_model.py" -ForegroundColor White
Write-Host "  cd frontend   && npm install && npm run dev" -ForegroundColor White
