"""
Clean-Room Smoke Test cho `PTA_FlowRegime_Studio_Core_Portable_v4.2.zip` (Step C.3 - GE4141)
va xac minh SHA-256 cho ca 2 goi di dong (Core Portable + Full Offline Installer).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CORE_ZIP = os.path.join(PROJECT_ROOT, "PTA_FlowRegime_Studio_Core_Portable_v4.2.zip")
FULL_ZIP = os.path.join(PROJECT_ROOT, "PTA_FlowRegime_Studio_Offline_Installer.zip")
REPORT_OUT = os.path.join(PROJECT_ROOT, "artifacts", "smoke_test_core_portable.json")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _verify_sha_sidecar(zip_path: str) -> dict:
    sidecar = f"{zip_path}.sha256.txt"
    if not os.path.isfile(zip_path):
        return {"exists": False, "path": zip_path}
    actual = _sha256_file(zip_path)
    recorded = ""
    if os.path.isfile(sidecar):
        with open(sidecar, "r", encoding="utf-8") as f:
            recorded = f.read().strip().split()[0]
    return {
        "exists": True,
        "path": zip_path,
        "size_bytes": os.path.getsize(zip_path),
        "actual_sha256": actual,
        "recorded_sha256": recorded,
        "match": bool(actual and recorded and actual.lower() == recorded.lower()),
    }


def main() -> None:
    assert os.path.isfile(CORE_ZIP), f"Missing {CORE_ZIP}"
    temp_dir = tempfile.mkdtemp(prefix="pta_core_cleanroom_")
    report = {
        "tested_at": datetime.now().isoformat(),
        "temp_dir": temp_dir,
        "sha256_checks": {},
        "forbidden_entries_found": [],
        "smoke_checks": {},
        "passed": False,
    }
    try:
        print(f"[1/4] Giai nen {CORE_ZIP} -> {temp_dir} ...", flush=True)
        with zipfile.ZipFile(CORE_ZIP, "r") as zf:
            names = zf.namelist()
            zf.extractall(temp_dir)
        report["core_zip_entries"] = len(names)

        # Kiểm tra không sót tệp cấm / llm_engine / dev override
        forbidden = []
        for nm in names:
            low = nm.lower().replace("\\", "/")
            parts = set(low.split("/"))
            if "llm_engine" in parts:
                forbidden.append(nm)
            if parts & {"__pycache__", ".git", ".venv", "venv", "backups"}:
                forbidden.append(nm)
            if os.path.basename(low) in (
                "active_learning_feedback.json",
                "continual_learning_history.json",
                "adapted_periodic_weights.pth",
                ".env",
            ):
                forbidden.append(nm)
        report["forbidden_entries_found"] = forbidden
        assert len(forbidden) == 0, f"Forbidden entries in Core ZIP: {forbidden[:10]}"

        root_name = "PTA_FlowRegime_Studio_Core_Portable_v4.2"
        app_root = os.path.join(temp_dir, root_name)
        assert os.path.isdir(app_root), f"Missing extracted root {app_root}"

        print("[2/4] Chay clean-room CPU offscreen smoke test trong tien trinh cach ly...", flush=True)
        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONIOENCODING"] = "utf-8"
        vendor_p = os.path.join(app_root, "vendor_pkgs")
        env["PYTHONPATH"] = os.pathsep.join([app_root, vendor_p])

        probe_code = r"""
import json, os, sys
import numpy as np
import openpyxl
import src.ui.desktop_app as _da_mod
assert _da_mod.__file__ and os.path.abspath(_da_mod.__file__).startswith(os.path.abspath(os.getcwd())), f"Leaked src path: {_da_mod.__file__}"

from PyQt6.QtWidgets import QApplication
app = QApplication.instance() or QApplication(sys.argv)

from src.ui.desktop_app import PTAFlowRegimeStudio, AnalysisWorker
from src.utils.excel_exporter import export_engineer_verification_workbook

win = PTAFlowRegimeStudio()
assert win.gemma_server_manager.is_installed() is False
gemma_status = win.gemma_chat_dock.lbl_status.text()
assert gemma_status == "Trợ lý Gemma 4 (Gói mở rộng tùy chọn ~18 GB) chưa được cài đặt", f"Unexpected gemma status: {gemma_status}"

# 1. Analytical IARF + WBS + Skin
res1_box = {}
err1_box = []
f1 = os.path.join("demo_samples", "ANALYTICAL_DEMO_iarf_wbs_skin.csv")
w1 = AnalysisWorker(f1, L_factor=0.20, device="cpu", coordinator=win.coordinator)
w1.finished_signal.connect(lambda r: res1_box.update(r))
w1.error_signal.connect(lambda e: err1_box.append(e))
w1.run()
assert not err1_box, f"Worker 1 error: {err1_box}"
assert res1_box["device_used"] == "cpu", f"Expected cpu, got {res1_box['device_used']}"
for k in ("resnet_probs", "trans_probs", "mamba_probs", "kan_probs"):
    assert k in res1_box and len(res1_box[k]) == 8
wi = res1_box["weight_info"]
w_sum = wi["resnet"] + wi["transformer"] + wi["mamba"] + wi["kan"]
assert abs(w_sum - 1.0) < 1e-6

# 2. Fair 1981 phase redistribution (negative raw derivative)
res2_box = {}
err2_box = []
f2 = os.path.join("demo_samples", "ANALYTICAL_DEMO_phase_redistribution_neg_deriv.csv")
w2 = AnalysisWorker(f2, L_factor=0.20, device="cpu", coordinator=win.coordinator)
w2.finished_signal.connect(lambda r: res2_box.update(r))
w2.error_signal.connect(lambda e: err2_box.append(e))
w2.run()
assert not err2_box, f"Worker 2 error: {err2_box}"
assert res2_box["curve_info"]["nonpositive_count"] > 0, "Expected negative raw derivative points"
assert np.any(np.asarray(res2_box["curve_info"]["bourdet_raw"]) <= 0.0)

# 3. Export Excel 4-sheet & verify Sheet 3 parity < 1e-6
out_xlsx = os.path.join(os.getcwd(), "_cleanroom_export.xlsx")
export_engineer_verification_workbook(res1_box, out_xlsx)
wb = openpyxl.load_workbook(out_xlsx)
ws3 = wb["Xac_Suat_Dong_Chay"]
h_vals = [float(ws3.cell(14, c).value) for c in (2, 3, 4, 5)]
priors = [0.30, 0.35, 0.20, 0.15]
unnorm = [p * float(np.exp(-1.5 * h)) for p, h in zip(priors, h_vals)]
w_excel = [u / sum(unnorm) for u in unnorm]
max_fin_diff = 0.0
for ri in range(2, 10):
    reg = ws3.cell(ri, 1).value
    probs = [float(ws3.cell(ri, c).value) for c in (2, 3, 4, 5)]
    fin_excel = sum(w * p for w, p in zip(w_excel, probs)) + float(ws3.cell(ri, 7).value)
    fin_app = float(res1_box["consensus_probs"][reg])
    max_fin_diff = max(max_fin_diff, abs(fin_excel - fin_app))
assert max_fin_diff < 1e-6, f"Excel parity diff too high: {max_fin_diff}"

win.close()
print("CLEANROOM_RESULT=" + json.dumps({
    "src_origin": _da_mod.__file__,
    "gemma_status": gemma_status,
    "device_used": res1_box["device_used"],
    "weight_sum": round(w_sum, 8),
    "detected_regimes_demo1": res1_box["detected_regimes"],
    "neg_deriv_count_demo2": int(res2_box["curve_info"]["nonpositive_count"]),
    "excel_parity_max_abs_diff": max_fin_diff,
    "exe_present": os.path.isfile("PTA_FlowRegime_Studio.exe") and os.path.isfile("Setup.exe"),
}, ensure_ascii=False))
"""
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=app_root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Clean-room probe failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        parsed = {}
        for ln in proc.stdout.splitlines():
            if ln.startswith("CLEANROOM_RESULT="):
                parsed = json.loads(ln[len("CLEANROOM_RESULT="):])
        assert parsed, f"No CLEANROOM_RESULT line in stdout:\n{proc.stdout}"
        report["smoke_checks"] = parsed

        print("[3/4] Xac minh SHA-256 cho ca 2 goi di dong...", flush=True)
        report["sha256_checks"]["core"] = _verify_sha_sidecar(CORE_ZIP)
        report["sha256_checks"]["full"] = _verify_sha_sidecar(FULL_ZIP)
        assert report["sha256_checks"]["core"]["match"], "Core ZIP SHA-256 mismatch!"
        if report["sha256_checks"]["full"]["exists"]:
            assert report["sha256_checks"]["full"]["match"], "Full ZIP SHA-256 mismatch!"

        report["passed"] = True
        os.makedirs(os.path.dirname(REPORT_OUT), exist_ok=True)
        with open(REPORT_OUT, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("[4/4] CLEAN-ROOM SMOKE TEST PASSED!", flush=True)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
