# reorganize.ps1
# Run from the repository root:
#   cd "C:\Users\gulti\Documents\Capstone"
#   .\reorganize.ps1

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "=== Gaze Monitoring System - Repository Reorganization ===" -ForegroundColor Cyan
Write-Host "Working directory: $(Get-Location)"
Write-Host ""

# ── 1. Create target directories ──────────────────────────────────────────────
Write-Host "--- Creating directories ---" -ForegroundColor Yellow

New-Item -ItemType Directory -Force -Path "docs"                        | Out-Null
New-Item -ItemType Directory -Force -Path "prototypes"                  | Out-Null
New-Item -ItemType Directory -Force -Path "prototypes\models"           | Out-Null
New-Item -ItemType Directory -Force -Path "frontend\src\components"     | Out-Null
New-Item -ItemType Directory -Force -Path "frontend\src\utils"          | Out-Null

Write-Host "  [OK] Directory tree ready" -ForegroundColor Green

# ── 2. Helper function ────────────────────────────────────────────────────────
function Move-IfExists {
    param([string]$Source, [string]$Destination)
    if (Test-Path $Source) {
        Move-Item -Path $Source -Destination $Destination -Force
        Write-Host "  [MOVE] $Source -> $Destination" -ForegroundColor Green
    } else {
        Write-Host "  [SKIP] $Source (not found)" -ForegroundColor DarkGray
    }
}

# ── 3. docs/ ──────────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "--- Moving docs ---" -ForegroundColor Yellow

Move-IfExists "Table_1.docx"        "docs\"
Move-IfExists "Table_2.docx"        "docs\"
Move-IfExists "extracted_text.txt"  "docs\"
Move-IfExists "parsed_html.txt"     "docs\"
Move-IfExists "Students suspicious behaviors detection dataset fo.zip"  "docs\"
Move-IfExists "Students suspicious behaviors detection dataset for AI-powered online exam proctoring - Mendeley Data.html" "docs\"
Move-IfExists "Students suspicious behaviors detection dataset for AI-powered online exam proctoring - Mendeley Data_files" "docs\"

# ── 4. prototypes/ - Python scripts & dataset ─────────────────────────────────
Write-Host ""
Write-Host "--- Moving Python scripts ---" -ForegroundColor Yellow

Move-IfExists "realtime_proctoring.py" "prototypes\"
Move-IfExists "train_model.py"         "prototypes\"
Move-IfExists "Students suspicious behaviors detection dataset_V1.csv" "prototypes\"

# ── 5. prototypes/models/ - ML artefacts ─────────────────────────────────────
Write-Host ""
Write-Host "--- Moving model artefacts ---" -ForegroundColor Yellow

Move-IfExists "rf_model.pkl"                    "prototypes\models\"
Move-IfExists "model_columns.pkl"               "prototypes\models\"
Move-IfExists "efficientdet.tflite"             "prototypes\models\"
Move-IfExists "face_detector.tflite"            "prototypes\models\"
Move-IfExists "face_landmarker.task"            "prototypes\models\"
Move-IfExists "hand_landmarker.task"            "prototypes\models\"
Move-IfExists "face_detector.caffemodel"        "prototypes\models\"
Move-IfExists "face_detector.prototxt"          "prototypes\models\"
Move-IfExists "face_detection_yunet_2023mar.onnx" "prototypes\models\"
Move-IfExists "yunet.onnx"                      "prototypes\models\"

# ── 6. Patch model paths in Python scripts ────────────────────────────────────
Write-Host ""
Write-Host "--- Patching model paths in Python scripts ---" -ForegroundColor Yellow

$modelNames = @(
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

$pyScripts = Get-ChildItem -Path "prototypes" -Filter "*.py" -ErrorAction SilentlyContinue
foreach ($script in $pyScripts) {
    $content = Get-Content $script.FullName -Raw -Encoding UTF8
    foreach ($modelName in $modelNames) {
        $escaped = [regex]::Escape($modelName)
        # Replace bare "filename" with "models/filename" - skip already-prefixed ones
        $content = $content -replace "(?<!models/)""$escaped""", """models/$modelName"""
    }
    Set-Content -Path $script.FullName -Value $content -Encoding UTF8 -NoNewline
    Write-Host "  [PATCH] $($script.Name)" -ForegroundColor Green
}

# ── 7. Cleanup ────────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "--- Cleanup ---" -ForegroundColor Yellow

if (Test-Path "__pycache__") {
    Remove-Item -Recurse -Force "__pycache__"
    Write-Host "  [DEL] __pycache__" -ForegroundColor DarkGray
}

# Move the reorganize scripts themselves into the root (they are already there)
# Move the npm files if they exist at root (they belong at frontend root)
Move-IfExists "package.json"      "frontend\"
Move-IfExists "package-lock.json" "frontend\"

# ── 8. Print final tree ───────────────────────────────────────────────────────
Write-Host ""
Write-Host "=== Done! Final structure ===" -ForegroundColor Cyan

$excludeDirs = @(".git", "node_modules", "__pycache__")
Get-ChildItem -Recurse | Where-Object {
    $path = $_.FullName
    $skip = $false
    foreach ($ex in $excludeDirs) {
        if ($path -like "*\$ex\*" -or $path -like "*\$ex") { $skip = $true; break }
    }
    -not $skip
} | ForEach-Object {
    $rel = $_.FullName.Replace((Get-Location).Path + "\", "")
    $depth = ($rel.Split("\").Count - 1)
    $indent = "  " * $depth
    if ($_.PSIsContainer) {
        Write-Host "$indent$($_.Name)/" -ForegroundColor Cyan
    } else {
        Write-Host "$indent$($_.Name)" -ForegroundColor DarkGray
    }
}

Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  cd prototypes  &&  python train_model.py"
Write-Host "  cd frontend    &&  npm install  &&  npm run dev"
Write-Host ""
