"""
CLI Quản lý & Xác thực Chữ ký Số Bản quyền — BabyLeeSiniuchi (Ed25519 RFC 8032 + SHA-256).

Các lệnh chính:
  1. Khởi tạo cặp khóa Ed25519 (chỉ chạy 1 lần, lưu khóa bí mật vào .private_keys/):
     python scripts/sign_and_verify_copyright.py --init-key
  2. Ký số toàn bộ mã nguồn dự án (tạo SIGNATURE.json & SIGNATURE.pub):
     python scripts/sign_and_verify_copyright.py --sign
  3. Xác thực toàn vẹn bản quyền & chữ ký số (mã thoát 0 nếu hợp lệ, 1 nếu bị sửa/giả mạo):
     python scripts/sign_and_verify_copyright.py --verify
  4. Ký hoặc xác thực một tệp phát hành đơn lẻ (.zip, .exe, .pdf):
     python scripts/sign_and_verify_copyright.py --sign-file PTA_FlowRegime_Studio_Core_Portable_v4.2.zip
     python scripts/sign_and_verify_copyright.py --verify-file PTA_FlowRegime_Studio_Core_Portable_v4.2.zip
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.digital_signature import (
    COPYRIGHT_NOTICE,
    COPYRIGHT_SIGNATURE,
    DEFAULT_PRIVATE_KEY_REL,
    PUBLIC_KEY_FILENAME,
    SIGNATURE_FILENAME,
    audit_zip_copyright_compliance,
    compute_key_fingerprint,
    ed25519_generate_keypair,
    ensure_project_signature_updated,
    load_private_key,
    save_private_key,
    sign_project,
    sign_single_file,
    verify_project_signature,
    verify_single_file,
    write_public_key_file,
)


def _embed_public_key_in_module(pub_hex: str) -> None:
    """Update TRUSTED_PUBLIC_KEY_HEX inside src/utils/digital_signature.py."""
    mod_path = PROJECT_ROOT / "src" / "utils" / "digital_signature.py"
    text = mod_path.read_text(encoding="utf-8")
    updated, count = re.subn(
        r'^TRUSTED_PUBLIC_KEY_HEX\s*=\s*"[0-9a-fA-F]*"',
        f'TRUSTED_PUBLIC_KEY_HEX = "{pub_hex}"',
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise RuntimeError("Không tìm thấy hằng số TRUSTED_PUBLIC_KEY_HEX trong src/utils/digital_signature.py")
    mod_path.write_text(updated, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=f"Quản lý Chữ ký Số Bản quyền Ed25519 ({COPYRIGHT_SIGNATURE})"
    )
    parser.add_argument("--init-key", action="store_true", help="Tạo cặp khóa Ed25519 mới trong .private_keys/ và nhúng Public Key.")
    parser.add_argument("--force-init", action="store_true", help="Ghi đè khóa bí mật hiện có khi dùng cùng --init-key.")
    parser.add_argument("--sign", action="store_true", help="Ký số toàn bộ mã nguồn dự án -> SIGNATURE.json & SIGNATURE.pub.")
    parser.add_argument("--verify", action="store_true", help="Xác thực chữ ký số Ed25519 và toàn vẹn SHA-256 của dự án.")
    parser.add_argument("--auto-sync", action="store_true", help="Tự động kiểm tra và ký lại dự án nếu phát hiện thay đổi mã nguồn hợp lệ (có private key).")
    parser.add_argument("--sign-releases", action="store_true", help="Ký chữ ký rời cho các tệp phát hành (.exe và Core .zip <= 2 GB).")
    parser.add_argument("--include-large-zips", action="store_true", help="Cho phép ký cả các tệp ZIP lớn > 2 GB khi dùng cùng --sign-releases.")
    parser.add_argument("--audit-zip", type=str, default=None, help="Kiểm toán tuân thủ bản quyền & chống rò rỉ private key trong tệp ZIP.")
    parser.add_argument("--strict-extra", action="store_true", help="Báo lỗi cả khi phát hiện tệp mã nguồn mới chưa được ký.")
    parser.add_argument("--sign-file", type=str, default=None, help="Ký số tệp đơn lẻ (.zip / .exe / .pdf).")
    parser.add_argument("--verify-file", type=str, default=None, help="Xác thực chữ ký số của tệp đơn lẻ.")
    parser.add_argument(
        "--private-key",
        type=str,
        default=str(PROJECT_ROOT / DEFAULT_PRIVATE_KEY_REL),
        help="Đường dẫn tới khóa bí mật Ed25519 (.key).",
    )
    args = parser.parse_args()
    key_path = Path(args.private_key)

    if args.init_key:
        if key_path.is_file() and not args.force_init:
            _, pub_hex = load_private_key(key_path)
            print(f"[INFO] Khóa bí mật đã tồn tại: {key_path}")
        else:
            seed, _ = ed25519_generate_keypair()
            pub_hex = save_private_key(key_path, seed, signer=COPYRIGHT_SIGNATURE)
            print(f"[OK] Đã tạo cặp khóa Ed25519 mới cho '{COPYRIGHT_SIGNATURE}': {key_path}")
            print("     [BẢO MẬT] Tuyệt đối KHÔNG chia sẻ hoặc tải thư mục .private_keys/ lên mạng!")

        _embed_public_key_in_module(pub_hex)
        write_public_key_file(PROJECT_ROOT / PUBLIC_KEY_FILENAME, pub_hex, signer=COPYRIGHT_SIGNATURE)
        print(f"[OK] Đã nhúng Public Key vào src/utils/digital_signature.py & {PUBLIC_KEY_FILENAME}")
        print(f"     Key Fingerprint : {compute_key_fingerprint(pub_hex)}")
        print(f"     Public Key (hex): {pub_hex}")

    if args.sign:
        if not key_path.is_file():
            print(f"[LỖI] Không tìm thấy khóa bí mật: {key_path}. Hãy chạy --init-key trước.")
            return 1
        env = sign_project(PROJECT_ROOT, key_path, signer=COPYRIGHT_SIGNATURE)
        print("=" * 76)
        print(f"✅ ĐÃ KÝ SỐ BẢN QUYỀN DỰ ÁN THÀNH CÔNG — {COPYRIGHT_SIGNATURE}")
        print(f" • Tệp chữ ký      : {PROJECT_ROOT / SIGNATURE_FILENAME}")
        print(f" • Khóa công khai  : {PROJECT_ROOT / PUBLIC_KEY_FILENAME}")
        print(f" • Số tệp được bảo vệ: {env['file_count']} tệp")
        print(f" • Key Fingerprint : {env['key_fingerprint']}")
        print(f" • Manifest SHA-256: {env['manifest_sha256']}")
        print(f" • Ed25519 Sig     : {env['ed25519_signature_hex'][:32]}...{env['ed25519_signature_hex'][-16:]}")
        print("=" * 76)

    if args.sign_file:
        if not key_path.is_file():
            print(f"[LỖI] Không tìm thấy khóa bí mật: {key_path}.")
            return 1
        env = sign_single_file(args.sign_file, key_path, signer=COPYRIGHT_SIGNATURE)
        print(f"[OK] Đã ký tệp: {args.sign_file} -> {args.sign_file}.babyleesiniuchi.sig.json")
        print(f"     Signer={env['signer']} | KeyFP={env['key_fingerprint']} | SHA256={env['manifest_sha256']}")

    if args.verify_file:
        res = verify_single_file(args.verify_file)
        icon = "✅" if res["valid"] else "❌"
        print(f"{icon} [{res['status']}] {res['message']}")
        return 0 if res["valid"] else 1

    if args.audit_zip:
        aud = audit_zip_copyright_compliance(args.audit_zip)
        icon = "✅" if aud["valid"] else "❌"
        print(f"{icon} [ZIP AUDIT] {aud['message']}")
        return 0 if aud["valid"] else 1

    if args.auto_sync:
        res = ensure_project_signature_updated(
            PROJECT_ROOT,
            private_key_path=key_path,
            strict_extra=True if args.strict_extra or True else False,
        )
        icon = "✅" if res["valid"] else "❌"
        print("=" * 76)
        print(f"{icon} AUTO-SYNC CHỮ KÝ SỐ BẢN QUYỀN — {COPYRIGHT_NOTICE}")
        print(f" • Hành động       : {res.get('action')}")
        print(f" • Trạng thái      : {res.get('status')}")
        print(f" • Chủ sở hữu      : {res.get('signer')}")
        print(f" • Key Fingerprint : {res.get('key_fingerprint')}")
        print(f" • Tệp nguyên vẹn  : {res.get('verified_files', 0)} / {res.get('file_count', 0)}")
        print(f" • Manifest SHA-256: {res.get('manifest_sha256', 'N/A')}")
        print(f" • Thông báo       : {res.get('message')}")
        print("=" * 76)
        if not res["valid"]:
            return 1

    if args.sign_releases:
        if not key_path.is_file():
            print(f"[LỖI] Không tìm thấy khóa bí mật để ký tệp phát hành: {key_path}")
            return 1
        candidates = [
            "Setup.exe",
            "PTA_FlowRegime_Studio.exe",
            "PTA_FlowRegime_Studio_Core_Portable_v4.2.zip",
            "PTA_FlowRegime_Studio_Offline_Installer.zip",
        ]
        max_bytes = None if args.include_large_zips else int(2 * 1024**3)
        for rel in candidates:
            fp = PROJECT_ROOT / rel
            if not fp.is_file():
                continue
            sz = fp.stat().st_size
            if max_bytes is not None and sz > max_bytes:
                print(f"[SKIP] {rel} ({sz / (1024**3):.2f} GB > 2 GB; thêm --include-large-zips để ký).")
                continue
            env = sign_single_file(fp, key_path, signer=COPYRIGHT_SIGNATURE)
            chk = verify_single_file(fp)
            if not chk["valid"]:
                print(f"[LỖI] Kiểm tra chữ ký rời thất bại cho {rel}: {chk['message']}")
                return 1
            print(f"[OK] Đã ký & xác thực {rel} ({sz / (1024**2):.2f} MB) | KeyFP={env['key_fingerprint']}")

    if args.verify or (
        not args.init_key
        and not args.sign
        and not args.sign_file
        and not args.verify_file
        and not args.auto_sync
        and not args.sign_releases
        and not args.audit_zip
    ):
        res = verify_project_signature(PROJECT_ROOT, check_extra_files=args.strict_extra)
        icon = "✅" if res["valid"] else "❌"
        print("=" * 76)
        print(f"{icon} KẾT QUẢ XÁC THỰC CHỮ KÝ SỐ BẢN QUYỀN — {COPYRIGHT_NOTICE}")
        print(f" • Trạng thái      : {res['status']}")
        print(f" • Chủ sở hữu      : {res.get('signer')}")
        print(f" • Key Fingerprint : {res.get('key_fingerprint')}")
        print(f" • Thời điểm ký    : {res.get('signed_at_utc', 'N/A')}")
        print(f" • Tệp nguyên vẹn  : {res.get('verified_files', 0)} / {res.get('file_count', 0)}")
        print(f" • Thông báo       : {res['message']}")
        if res.get("tampered_files"):
            print(" • [CẢNH BÁO] Tệp bị sửa đổi:", ", ".join(res["tampered_files"][:10]))
        if res.get("missing_files"):
            print(" • [CẢNH BÁO] Tệp bị thiếu:", ", ".join(res["missing_files"][:10]))
        if res.get("extra_files"):
            print(" • [LƯU Ý] Tệp mới chưa ký:", ", ".join(res["extra_files"][:10]))
        print("=" * 76)
        return 0 if res["valid"] else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
