# Script tai lap toan bo quy trinh kiem chung ky thuat GE4141 (inference-only, KHONG re-train)
$ErrorActionPreference = "Stop"
Set-Location -Path (Split-Path -Parent $PSScriptRoot)

if (-not (Test-Path "verification")) {
    New-Item -ItemType Directory -Force -Path "verification" | Out-Null
}

Write-Host "[1/6] Kiem toan du lieu 10.000 gieng (audit_dataset.py)..."
python scripts/audit_dataset.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[2/6] Chia tap Group Split chong ro ri (split_dataset.py)..."
python scripts/split_dataset.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[3/6] Chay toan bo bo kiem thu pytest (luu verification/pytest_full.log)..."
python -m pytest tests/ -v 2>&1 | Tee-Object -FilePath verification/pytest_full.log
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[4/6] Hieu chuan hau kiem val-only (khong cham test set)..."
python scripts/recalibrate_val_only.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[5/6] Danh gia mu locked_blind_test, ablation, ONNX parity va sai so k*h..."
python scripts/run_ablation_and_blind_test.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[6/7] Sinh docs/TECH_VERIFICATION_LOG.md va ban sao verification/..."
python scripts/generate_tech_verification_log.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[7/7] Tu dong dong bo & xac thuc chu ky so ban quyen BabyLeeSiniuchi..."
python scripts/sign_and_verify_copyright.py --auto-sync --strict-extra
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[HOAN TAT] Da cap nhat toan bo artifact kiem chung, docs/TECH_VERIFICATION_LOG.md va chu ky so BabyLeeSiniuchi"
