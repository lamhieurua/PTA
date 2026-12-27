"""
Unit & Security Tests for BabyLeeSiniuchi Ed25519 (RFC 8032) Digital Signature & Copyright System.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from src.utils.digital_signature import (
    COPYRIGHT_SIGNATURE,
    TRUSTED_PUBLIC_KEY_HEX,
    compute_artifact_watermark,
    ed25519_generate_keypair,
    ed25519_public_key,
    ed25519_sign,
    ed25519_verify,
    save_private_key,
    sign_project,
    sign_single_file,
    verify_project_signature,
    verify_single_file,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "seed_hex,expected_pub_hex,msg_hex,expected_sig_hex",
    [
        # RFC 8032 Section 7.1 — TEST 1 (empty message)
        (
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            "",
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        ),
        # RFC 8032 Section 7.1 — TEST 2 (1-byte message 0x72)
        (
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            "72",
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        ),
        # RFC 8032 Section 7.1 — TEST 3 (2-byte message 0xaf82)
        (
            "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
            "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
            "af82",
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
            "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
        ),
    ],
)
def test_rfc8032_ed25519_official_vectors(seed_hex, expected_pub_hex, msg_hex, expected_sig_hex):
    seed = bytes.fromhex(seed_hex)
    msg = bytes.fromhex(msg_hex)
    pub = ed25519_public_key(seed)
    assert pub.hex() == expected_pub_hex

    sig = ed25519_sign(seed, msg)
    assert sig.hex() == expected_sig_hex
    assert ed25519_verify(pub, msg, sig) is True
    # Flip 1 bit in signature -> must reject
    bad_sig = bytearray(sig)
    bad_sig[0] ^= 0x01
    assert ed25519_verify(pub, msg, bytes(bad_sig)) is False


def test_project_signing_tamper_and_forgery_detection(tmp_path):
    proj = tmp_path / "mini_proj"
    (proj / "src").mkdir(parents=True)
    (proj / "core").mkdir(parents=True)
    (proj / "src" / "engine.py").write_text("VALUE = 42\n", encoding="utf-8")
    (proj / "core" / "model.py").write_text("NAME = 'BabyLeeSiniuchi'\n", encoding="utf-8")
    (proj / "LICENSE").write_text("Copyright BabyLeeSiniuchi\n", encoding="utf-8")

    seed, pub = ed25519_generate_keypair()
    key_file = tmp_path / "secret.key"
    pub_hex = save_private_key(key_file, seed, signer=COPYRIGHT_SIGNATURE)
    assert pub_hex == pub.hex()

    sign_project(proj, key_file, signer=COPYRIGHT_SIGNATURE)
    ok = verify_project_signature(proj, expected_public_key_hex=pub_hex, check_extra_files=True)
    assert ok["valid"] is True
    assert ok["signer"] == COPYRIGHT_SIGNATURE
    assert ok["verified_files"] == 3

    # 1. Tamper 1 byte in a protected source file
    (proj / "src" / "engine.py").write_text("VALUE = 43\n", encoding="utf-8")
    tampered = verify_project_signature(proj, expected_public_key_hex=pub_hex)
    assert tampered["valid"] is False
    assert tampered["status"] == "TAMPERED_FILES"
    assert "src/engine.py" in tampered["tampered_files"]

    # Restore file, then forge signer name inside SIGNATURE.json
    (proj / "src" / "engine.py").write_text("VALUE = 42\n", encoding="utf-8")
    sig_p = proj / "SIGNATURE.json"
    env = json.loads(sig_p.read_text(encoding="utf-8"))
    env["signer"] = "ThiefName"
    sig_p.write_text(json.dumps(env), encoding="utf-8")
    forged = verify_project_signature(proj, expected_public_key_hex=pub_hex)
    assert forged["valid"] is False
    assert forged["status"] == "SIGNER_TAMPERED"


def test_single_file_detached_signature(tmp_path):
    target = tmp_path / "release_bundle.zip"
    target.write_bytes(b"PK\x03\x04dummy-release-bytes")
    seed, pub = ed25519_generate_keypair()
    key_file = tmp_path / "secret.key"
    pub_hex = save_private_key(key_file, seed)

    sign_single_file(target, key_file)
    res_ok = verify_single_file(target, expected_public_key_hex=pub_hex)
    assert res_ok["valid"] is True and res_ok["signer"] == COPYRIGHT_SIGNATURE

    target.write_bytes(b"PK\x03\x04TAMPERED-bytes")
    res_bad = verify_single_file(target, expected_public_key_hex=pub_hex)
    assert res_bad["valid"] is False and res_bad["status"] == "TAMPERED_FILE"


def test_private_key_excluded_from_portable_zip():
    from scripts.build_offline_zip import _is_forbidden

    assert _is_forbidden(".private_keys/BabyLeeSiniuchi_ed25519.key") is True
    assert _is_forbidden("E:/project/.private_keys/BabyLeeSiniuchi_ed25519.key") is True
    assert _is_forbidden("SIGNATURE.json") is False
    assert _is_forbidden("SIGNATURE.pub") is False


def test_live_project_signature_and_about_dialog():
    assert len(TRUSTED_PUBLIC_KEY_HEX) == 64
    res = verify_project_signature(PROJECT_ROOT, check_extra_files=True)
    assert res["valid"] is True, f"Live project signature failed: {res}"
    assert res["signer"] == "BabyLeeSiniuchi"
    assert res["verified_files"] == res["file_count"]
    assert res["file_count"] >= 50
    assert "BabyLeeSiniuchi" in compute_artifact_watermark("test.csv")

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt6.QtWidgets import QApplication
    from src.ui.about_dialog import AboutDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None
    dlg = AboutDialog()
    assert dlg.tabs.count() == 3
    live = dlg.run_signature_verification()
    assert live["valid"] is True
    assert "BabyLeeSiniuchi" in dlg.lbl_sig_status.text()
    dlg.close()


def test_auto_sync_signature_and_zip_compliance(tmp_path):
    import zipfile
    from src.utils.digital_signature import (
        audit_zip_copyright_compliance,
        ensure_project_signature_updated,
        write_public_key_file,
    )

    proj = tmp_path / "auto_proj"
    (proj / "src").mkdir(parents=True)
    (proj / "src" / "alpha.py").write_text("X = 1\n", encoding="utf-8")
    (proj / "LICENSE").write_text("Copyright (c) 2026 BabyLeeSiniuchi.\n", encoding="utf-8")
    (proj / "NOTICE").write_text("BabyLeeSiniuchi\n", encoding="utf-8")

    seed, _ = ed25519_generate_keypair()
    key_dir = proj / ".private_keys"
    key_path = key_dir / "BabyLeeSiniuchi_ed25519.key"
    pub_hex = save_private_key(key_path, seed, signer=COPYRIGHT_SIGNATURE)
    write_public_key_file(proj / "SIGNATURE.pub", pub_hex, signer=COPYRIGHT_SIGNATURE)
    sign_project(proj, key_path, signer=COPYRIGHT_SIGNATURE)

    # 1. Modify file + add a new file -> auto-sync re-signs and verifies cleanly
    (proj / "src" / "alpha.py").write_text("X = 2\n", encoding="utf-8")
    (proj / "src" / "beta.py").write_text("Y = 3\n", encoding="utf-8")
    res_sync = ensure_project_signature_updated(
        proj,
        private_key_path=key_path,
        strict_extra=True,
        expected_public_key_hex=pub_hex,
    )
    assert res_sync["valid"] is True
    assert res_sync["action"] == "AUTO_RESIGNED_AND_VERIFIED"
    assert res_sync["verified_files"] == 4

    # 2. Second run without changes reports ALREADY_VERIFIED
    res_noop = ensure_project_signature_updated(
        proj,
        private_key_path=key_path,
        strict_extra=True,
        expected_public_key_hex=pub_hex,
    )
    assert res_noop["valid"] is True
    assert res_noop["action"] == "ALREADY_VERIFIED"

    # 3. Without private key, tampered file is BLOCKED
    key_path.unlink()
    (proj / "src" / "alpha.py").write_text("X = 999\n", encoding="utf-8")
    res_blk = ensure_project_signature_updated(
        proj,
        private_key_path=key_path,
        strict_extra=True,
        expected_public_key_hex=pub_hex,
    )
    assert res_blk["valid"] is False
    assert res_blk["action"] == "BLOCKED_NO_PRIVATE_KEY"

    # 4. ZIP compliance audit: valid zip passes, leaked key zip fails
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        for req in ("LICENSE", "NOTICE", "SIGNATURE.json", "SIGNATURE.pub"):
            zf.write(proj / req, arcname=f"pkg/{req}")
    aud_ok = audit_zip_copyright_compliance(good_zip, expected_public_key_hex=pub_hex)
    assert aud_ok["valid"] is True and aud_ok["signer"] == COPYRIGHT_SIGNATURE

    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        for req in ("LICENSE", "NOTICE", "SIGNATURE.json", "SIGNATURE.pub"):
            zf.write(proj / req, arcname=f"pkg/{req}")
        zf.writestr("pkg/.private_keys/BabyLeeSiniuchi_ed25519.key", "SECRET")
    aud_bad = audit_zip_copyright_compliance(bad_zip, expected_public_key_hex=pub_hex)
    assert aud_bad["valid"] is False and len(aud_bad["leaked_secrets"]) == 1
