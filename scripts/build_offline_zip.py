"""
Build Script for Dual Portable Distributions (ZIP64 + SHA-256) - PTA FlowRegime Studio v4.2 (GE4141).
Hỗ trợ 2 gói di động sạch, loại bỏ hoàn toàn .git, __pycache__, .venv, backups/, khóa API và file dev override tạm
(data/active_learning_feedback.json, data/continual_learning_history.json, data/adapted_periodic_weights.pth):

1. Core Portable (~gọn nhẹ, gửi nhanh & demo máy thường, KHÔNG gồm llm_engine/ hay data/raw/):
   - E:/project/PTA_FlowRegime_Studio_Core_Portable_v4.2.zip (+ .sha256.txt)
   - mirror hardlink tại E:/project/reports/
2. Full Offline Installer (đầy đủ kèm llm_engine/ Gemma 4 26B A4B + CUDA DLLs + data/raw/):
   - E:/project/PTA_FlowRegime_Studio_Offline_Installer.zip (+ .sha256.txt)
   - mirror hardlink tại E:/project/reports/
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
import zipfile

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPORTS_DIR = os.path.join(PROJECT_DIR, "reports")

CORE_NAME = "PTA_FlowRegime_Studio_Core_Portable_v4.2"
FULL_NAME = "PTA_FlowRegime_Studio_Offline_Installer"

STORED_EXTS = {".gguf", ".pth", ".exe", ".pdf", ".png", ".jpg", ".jpeg"}
FORBIDDEN_DIR_NAMES = {"__pycache__", ".git", ".venv", "venv", "backups", ".pytest_cache", ".private_keys"}
FORBIDDEN_BASENAMES = {
    "active_learning_feedback.json",
    "continual_learning_history.json",
    "adapted_periodic_weights.pth",
    ".env",
}


def _pick_compress_type(filepath: str) -> int:
    ext = os.path.splitext(filepath)[1].lower()
    return zipfile.ZIP_STORED if ext in STORED_EXTS else zipfile.ZIP_DEFLATED


def _is_forbidden(path_or_name: str) -> bool:
    low_base = os.path.basename(path_or_name).lower()
    if low_base in FORBIDDEN_BASENAMES or low_base.endswith((".pyc", ".pyo", ".key", ".pem")):
        return True
    if low_base.startswith(".env"):
        return True
    parts = {p.lower() for p in path_or_name.replace("\\", "/").split("/")}
    return bool(parts & FORBIDDEN_DIR_NAMES)


def _add_file(zf: zipfile.ZipFile, archive_root: str, src_path: str, rel_arc_path: str, seen_arcs: set) -> int:
    if not os.path.isfile(src_path) or _is_forbidden(src_path) or _is_forbidden(rel_arc_path):
        return 0
    arc_norm = os.path.join(archive_root, rel_arc_path).replace("\\", "/")
    if arc_norm in seen_arcs:
        return 0
    seen_arcs.add(arc_norm)
    zf.write(src_path, arcname=arc_norm, compress_type=_pick_compress_type(src_path))
    return 1


def _add_tree(
    zf: zipfile.ZipFile,
    archive_root: str,
    src_dir: str,
    rel_prefix: str,
    seen_arcs: set,
    skip_exts=(),
    log_large_mb: float = 0.0,
) -> int:
    if not os.path.isdir(src_dir):
        return 0
    added = 0
    skip_low = tuple(e.lower() for e in skip_exts)
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = sorted(d for d in dirs if d.lower() not in FORBIDDEN_DIR_NAMES)
        for fname in sorted(files):
            low = fname.lower()
            if skip_low and low.endswith(skip_low):
                continue
            full_p = os.path.join(root, fname)
            rel_sub = os.path.relpath(full_p, src_dir)
            arc_rel = os.path.join(rel_prefix, rel_sub) if rel_prefix else rel_sub
            if log_large_mb > 0:
                sz_mb = os.path.getsize(full_p) / (1024**2)
                if sz_mb >= log_large_mb:
                    print(f"    -> Đang ghi {arc_rel} ({sz_mb:,.1f} MB)...", flush=True)
            added += _add_file(zf, archive_root, full_p, arc_rel, seen_arcs)
    return added


def _compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _link_or_copy(src: str, dst: str) -> None:
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _sync_dist_exes() -> None:
    for exe_name in ("Setup.exe", "PTA_FlowRegime_Studio.exe"):
        dist_p = os.path.join(PROJECT_DIR, "dist", exe_name)
        if os.path.isfile(dist_p):
            shutil.copy2(dist_p, os.path.join(PROJECT_DIR, exe_name))
            print(f" -> Đã đồng bộ {exe_name} từ dist/{exe_name}", flush=True)


def _build_single_archive(archive_name: str, include_llm_engine: bool, include_raw_data: bool) -> dict:
    # Pre-package copyright hook: ensure BabyLeeSiniuchi Ed25519 signature is up to date & valid
    if PROJECT_DIR not in sys.path:
        sys.path.insert(0, PROJECT_DIR)
    from src.utils.digital_signature import (
        DEFAULT_PRIVATE_KEY_REL,
        audit_zip_copyright_compliance,
        ensure_project_signature_updated,
        sign_single_file,
        verify_single_file,
    )

    sig_sync = ensure_project_signature_updated(PROJECT_DIR, strict_extra=True)
    print(
        f" [COPYRIGHT PRE-CHECK] action={sig_sync.get('action')} | status={sig_sync.get('status')} "
        f"| files={sig_sync.get('verified_files', 0)}/{sig_sync.get('file_count', 0)}",
        flush=True,
    )
    if not sig_sync.get("valid"):
        raise RuntimeError(f"Chặn đóng gói do chữ ký số không hợp lệ: {sig_sync.get('message')}")

    os.makedirs(REPORTS_DIR, exist_ok=True)
    zip_root_path = os.path.join(PROJECT_DIR, f"{archive_name}.zip")
    zip_reports_path = os.path.join(REPORTS_DIR, f"{archive_name}.zip")
    sha_root_path = f"{zip_root_path}.sha256.txt"
    sha_reports_path = f"{zip_reports_path}.sha256.txt"

    # Xóa bản cũ trước khi ghi để tiết kiệm dung lượng ổ E:
    for p in (zip_root_path, zip_reports_path, sha_root_path, sha_reports_path):
        if os.path.exists(p):
            os.remove(p)

    print("\n" + "=" * 78)
    label = "FULL OFFLINE INSTALLER (+llm_engine)" if include_llm_engine else "CORE PORTABLE (NO llm_engine)"
    print(f" 📦 ĐÓNG GÓI {label}: {archive_name}.zip")
    print("=" * 78, flush=True)

    t0 = time.time()
    file_count = 0
    seen_arcs: set = set()

    with zipfile.ZipFile(
        zip_reports_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=4,
        allowZip64=True,
    ) as zf:
        # 1. Mã nguồn lõi, core/, app web & vendor_pkgs
        file_count += _add_tree(zf, archive_name, os.path.join(PROJECT_DIR, "src"), "src", seen_arcs)
        file_count += _add_tree(zf, archive_name, os.path.join(PROJECT_DIR, "core"), "core", seen_arcs)
        file_count += _add_tree(zf, archive_name, os.path.join(PROJECT_DIR, "app"), "app", seen_arcs)
        for v_pkg in ("openpyxl", "et_xmlfile"):
            v_src = os.path.join(PROJECT_DIR, "vendor_pkgs", v_pkg)
            if os.path.isdir(v_src):
                file_count += _add_tree(zf, archive_name, v_src, os.path.join("vendor_pkgs", v_pkg), seen_arcs)

        # 2. Trọng số 4 mô hình, calibration JSON & ONNX đồng bộ
        for w in (
            "best_resnet1d.pth",
            "best_transformer.pth",
            "best_mamba1d.pth",
            "best_wavelet_kan1d.pth",
            "best_hierarchical_pta_v5.pth",
            "hierarchical_meta_v5.json",
            "v4_calibration.json",
        ):
            file_count += _add_file(zf, archive_name, os.path.join(PROJECT_DIR, "data", w), os.path.join("data", w), seen_arcs)
        file_count += _add_tree(zf, archive_name, os.path.join(PROJECT_DIR, "data", "onnx"), "data/onnx", seen_arcs)

        # 3. Bộ dữ liệu mẫu demo, kết quả Excel mẫu & bằng chứng kiểm chứng
        file_count += _add_tree(zf, archive_name, os.path.join(PROJECT_DIR, "demo_samples"), "demo_samples", seen_arcs)
        file_count += _add_tree(zf, archive_name, os.path.join(PROJECT_DIR, "sample_outputs"), "sample_outputs", seen_arcs)
        file_count += _add_tree(zf, archive_name, os.path.join(PROJECT_DIR, "verification"), "verification", seen_arcs)
        file_count += _add_file(
            zf,
            archive_name,
            os.path.join(PROJECT_DIR, "docs", "TECH_VERIFICATION_LOG.md"),
            "docs/TECH_VERIFICATION_LOG.md",
            seen_arcs,
        )

        # 4. Thực thi & launchers
        for f_root in (
            "Setup.exe",
            "PTA_FlowRegime_Studio.exe",
            "run_app.py",
            "requirements.txt",
            "setup.py",
            "Setup.spec",
            "PTA_FlowRegime_Studio.spec",
            "LICENSE",
            "NOTICE",
            "SIGNATURE.json",
            "SIGNATURE.pub",
            "Run_Portable.bat",
            "Install_Dependencies.bat",
            "Setup.bat",
            "HUONG_DAN_CHAY_NHANH.txt",
            "README_HUONG_DAN_CAI_DAT.txt",
        ):
            file_count += _add_file(zf, archive_name, os.path.join(PROJECT_DIR, f_root), f_root, seen_arcs)

        # 5. Toàn bộ scripts/ (bảo đảm khớp 100% manifest chữ ký số SIGNATURE.json)
        file_count += _add_tree(zf, archive_name, os.path.join(PROJECT_DIR, "scripts"), "scripts", seen_arcs)

        # 6. Chỉ bản FULL mới kèm data/raw/, llm_engine/ và các báo cáo cũ tham khảo
        if include_raw_data:
            file_count += _add_tree(zf, archive_name, os.path.join(PROJECT_DIR, "data", "raw"), "data/raw", seen_arcs)

        if include_llm_engine:
            llm_dir = os.path.join(PROJECT_DIR, "llm_engine")
            if os.path.isdir(llm_dir):
                print(" -> Đang đóng gói llm_engine/ (Gemma 4 26B A4B + CUDA DLLs)...", flush=True)
                file_count += _add_tree(
                    zf,
                    archive_name,
                    llm_dir,
                    "llm_engine",
                    seen_arcs,
                    skip_exts=(".zip",),
                    log_large_mb=100.0,
                )
            for doc in (
                "PTAv4.md",
                "BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.md",
                "BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.pdf",
                "TUTORIAL_HUONG_DAN_SU_DUNG.md",
                "De_Cuong_Nghien_Cuu_De_Tai_VSP_Volve.pdf",
                "De_Cuong_Nghien_Cuu_De_Tai_VSP_Volve.md",
            ):
                file_count += _add_file(zf, archive_name, os.path.join(PROJECT_DIR, doc), doc, seen_arcs)

    elapsed = time.time() - t0
    size_bytes = os.path.getsize(zip_reports_path)
    sha256_hex = _compute_sha256(zip_reports_path)
    _link_or_copy(zip_reports_path, zip_root_path)

    sha_line = f"{sha256_hex}  {os.path.basename(zip_root_path)}\n"
    for sp in (sha_root_path, sha_reports_path):
        with open(sp, "w", encoding="utf-8") as f:
            f.write(sha_line)

    # Post-package copyright audit: verify LICENSE/NOTICE/SIGNATURE.* present & zero leaked private keys
    compliance = audit_zip_copyright_compliance(zip_reports_path)
    if not compliance.get("valid"):
        for bad_p in (zip_reports_path, zip_root_path, sha_root_path, sha_reports_path):
            if os.path.exists(bad_p):
                os.remove(bad_p)
        raise RuntimeError(f"Vi phạm an toàn bản quyền gói ZIP: {compliance.get('message')}")

    detached_sig_root = None
    priv_key_path = os.path.join(PROJECT_DIR, DEFAULT_PRIVATE_KEY_REL)
    if os.path.isfile(priv_key_path):
        sig_reports_path = f"{zip_reports_path}.babyleesiniuchi.sig.json"
        sig_root_path = f"{zip_root_path}.babyleesiniuchi.sig.json"
        sign_single_file(zip_reports_path, priv_key_path)
        _link_or_copy(sig_reports_path, sig_root_path)
        det_chk = verify_single_file(zip_root_path, sig_path=sig_root_path)
        if not det_chk.get("valid"):
            raise RuntimeError(f"Xác thực chữ ký rời ZIP thất bại: {det_chk.get('message')}")
        detached_sig_root = sig_root_path

    info = {
        "name": archive_name,
        "root_zip": zip_root_path,
        "reports_zip": zip_reports_path,
        "sha256_file": sha_root_path,
        "sha256": sha256_hex,
        "file_count": file_count,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024**2), 2),
        "size_gb": round(size_bytes / (1024**3), 3),
        "elapsed_sec": round(elapsed, 2),
        "copyright_signature": {
            "signer": compliance.get("signer"),
            "key_fingerprint": compliance.get("key_fingerprint"),
            "manifest_sha256": sig_sync.get("manifest_sha256"),
            "sync_action": sig_sync.get("action"),
            "zip_compliance_verified": True,
            "detached_sig_file": detached_sig_root,
        },
    }
    print(f" [OK] {zip_root_path}")
    print(f"      Files={file_count} | Size={info['size_mb']:.2f} MB ({info['size_gb']:.3f} GB) | Elapsed={elapsed:.1f}s")
    print(f"      SHA-256={sha256_hex}", flush=True)
    return info


def build_offline_zip(mode: str = "both") -> dict:
    _sync_dist_exes()
    results = {}
    if mode in ("both", "core"):
        results["core"] = _build_single_archive(CORE_NAME, include_llm_engine=False, include_raw_data=False)
    if mode in ("both", "full"):
        results["full"] = _build_single_archive(FULL_NAME, include_llm_engine=True, include_raw_data=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("both", "core", "full"), default="both")
    ap.add_argument("--skip-sync", action="store_true")
    args = ap.parse_args()
    if not args.skip_sync:
        _sync_dist_exes()
    res = {}
    if args.mode in ("both", "core"):
        res["core"] = _build_single_archive(CORE_NAME, include_llm_engine=False, include_raw_data=False)
    if args.mode in ("both", "full"):
        res["full"] = _build_single_archive(FULL_NAME, include_llm_engine=True, include_raw_data=True)
    out_meta = os.path.join(PROJECT_DIR, "artifacts", "package_manifest.json")
    os.makedirs(os.path.dirname(out_meta), exist_ok=True)
    import json
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"[SAVED] {out_meta}")
