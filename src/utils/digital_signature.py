"""
Copyright & Cryptographic Digital Signature Engine for PTA FlowRegime Studio.
Copyright (c) 2026 BabyLeeSiniuchi. All Rights Reserved.

Implements zero-dependency RFC 8032 Ed25519 asymmetric digital signatures combined with
a deterministic SHA-256 source-tree manifest so ownership attribution (`BabyLeeSiniuchi`)
and code/release integrity can be cryptographically verified offline on any machine.

Security note:
- ONLY the public key (`TRUSTED_PUBLIC_KEY_HEX`) is embedded here and distributed in `SIGNATURE.pub`.
- The private key MUST remain in local `.private_keys/BabyLeeSiniuchi_ed25519.key` and MUST NEVER
  be committed to Git or bundled into portable installers.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ==================== CANONICAL COPYRIGHT IDENTITY ====================
COPYRIGHT_SIGNATURE = "BabyLeeSiniuchi"
COPYRIGHT_HOLDER = "BabyLeeSiniuchi"
COPYRIGHT_YEAR = "2026"
PROJECT_NAME = "PTA FlowRegime Studio"
COPYRIGHT_NOTICE = f"Copyright (c) {COPYRIGHT_YEAR} {COPYRIGHT_HOLDER}. All Rights Reserved."
SIGNATURE_ALGORITHM = "Ed25519 (RFC 8032) + SHA-256 Canonical Manifest"
SIGNATURE_FILENAME = "SIGNATURE.json"
PUBLIC_KEY_FILENAME = "SIGNATURE.pub"
DEFAULT_PRIVATE_KEY_REL = os.path.join(".private_keys", "BabyLeeSiniuchi_ed25519.key")

# Trusted Ed25519 public key (32 bytes = 64 hex chars) belonging to BabyLeeSiniuchi.
# Populated upon keypair initialization and cross-checked against SIGNATURE.pub.
TRUSTED_PUBLIC_KEY_HEX = "bf8450cc685d2da28d4582b199f15a9bc8cc68313b962ad1951d0341cf0a76cf"

# ==================== RFC 8032 ED25519 IMPLEMENTATION ====================
_P = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)  # sqrt(-1) mod p


def _inv(x: int) -> int:
    return pow(x, _P - 2, _P)


def _recover_x(y: int, sign: int) -> Optional[int]:
    if y >= _P:
        return None
    x2 = ((y * y - 1) * _inv(_D * y * y + 1)) % _P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = (x * _I) % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_BY = (4 * _inv(5)) % _P
_BX = _recover_x(_BY, 0)
assert _BX is not None
_BASE_POINT = (_BX, _BY, 1, (_BX * _BY) % _P)
_NEUTRAL_POINT = (0, 1, 1, 0)


def _point_add(
    p1: Tuple[int, int, int, int],
    p2: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (2 * _D * t1 * t2) % _P
    d = (2 * z1 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return (
        (e * f) % _P,
        (g * h) % _P,
        (f * g) % _P,
        (e * h) % _P,
    )


def _point_double(p: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    return _point_add(p, p)


def _scalar_mult(s: int, p: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    res = _NEUTRAL_POINT
    addend = p
    k = s
    while k > 0:
        if k & 1:
            res = _point_add(res, addend)
        addend = _point_double(addend)
        k >>= 1
    return res


def _point_equal(
    p1: Tuple[int, int, int, int],
    p2: Tuple[int, int, int, int],
) -> bool:
    if (p1[0] * p2[2] - p2[0] * p1[2]) % _P != 0:
        return False
    if (p1[1] * p2[2] - p2[1] * p1[2]) % _P != 0:
        return False
    return True


def _encode_point(p: Tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = p
    zi = _inv(z)
    xp = (x * zi) % _P
    yp = (y * zi) % _P
    enc = bytearray(yp.to_bytes(32, "little"))
    if xp & 1:
        enc[31] |= 0x80
    return bytes(enc)


def _decode_point(data: bytes) -> Optional[Tuple[int, int, int, int]]:
    if len(data) != 32:
        return None
    y_int = int.from_bytes(data, "little")
    sign = (y_int >> 255) & 1
    y = y_int & ((1 << 255) - 1)
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _P)


def _sha512(data: bytes) -> bytes:
    return hashlib.sha512(data).digest()


def _clamp_scalar(digest_32: bytes) -> int:
    a = bytearray(digest_32)
    a[0] &= 248
    a[31] &= 127
    a[31] |= 64
    return int.from_bytes(a, "little")


def ed25519_public_key(seed_32: bytes) -> bytes:
    """Derive 32-byte RFC 8032 Ed25519 public key from a 32-byte private seed."""
    if len(seed_32) != 32:
        raise ValueError("Ed25519 private seed must be exactly 32 bytes.")
    h = _sha512(seed_32)
    a = _clamp_scalar(h[:32])
    return _encode_point(_scalar_mult(a, _BASE_POINT))


def ed25519_generate_keypair() -> Tuple[bytes, bytes]:
    """Generate a cryptographically secure (private_seed_32, public_key_32) pair."""
    seed = os.urandom(32)
    return seed, ed25519_public_key(seed)


def ed25519_sign(seed_32: bytes, message: bytes) -> bytes:
    """Sign arbitrary bytes with a 32-byte Ed25519 private seed (returns 64-byte signature)."""
    if len(seed_32) != 32:
        raise ValueError("Ed25519 private seed must be exactly 32 bytes.")
    h = _sha512(seed_32)
    a = _clamp_scalar(h[:32])
    prefix = h[32:]
    pub = _encode_point(_scalar_mult(a, _BASE_POINT))

    r = int.from_bytes(_sha512(prefix + message), "little") % _L
    r_point = _scalar_mult(r, _BASE_POINT)
    r_enc = _encode_point(r_point)

    k = int.from_bytes(_sha512(r_enc + pub + message), "little") % _L
    s = (r + k * a) % _L
    return r_enc + s.to_bytes(32, "little")


def ed25519_verify(public_key_32: bytes, message: bytes, signature_64: bytes) -> bool:
    """Verify a 64-byte RFC 8032 Ed25519 signature against a 32-byte public key."""
    if len(public_key_32) != 32 or len(signature_64) != 64:
        return False
    a_pt = _decode_point(public_key_32)
    r_pt = _decode_point(signature_64[:32])
    if a_pt is None or r_pt is None:
        return False
    s = int.from_bytes(signature_64[32:], "little")
    if s >= _L:
        return False
    k = int.from_bytes(_sha512(signature_64[:32] + public_key_32 + message), "little") % _L
    lhs = _scalar_mult(s, _BASE_POINT)
    rhs = _point_add(r_pt, _scalar_mult(k, a_pt))
    return _point_equal(lhs, rhs)


def compute_key_fingerprint(public_key_hex: str) -> str:
    """Short human-readable SHA-256 fingerprint of an Ed25519 public key."""
    raw = bytes.fromhex(public_key_hex.strip())
    h = hashlib.sha256(raw).hexdigest().upper()
    return f"BLS-{h[:4]}-{h[4:8]}-{h[8:12]}-{h[12:16]}"


# ==================== PROJECT MANIFEST & INTEGRITY SIGNING ====================
_SIGNED_TREES = ("src", "core", "app", "scripts")
_SIGNED_ROOT_FILES = (
    "run_app.py",
    "setup.py",
    "Setup.spec",
    "PTA_FlowRegime_Studio.spec",
    "requirements.txt",
    "LICENSE",
    "NOTICE",
)
_SIGNED_EXTS = {
    ".py", ".cpp", ".hpp", ".h", ".c", ".html", ".js", ".css",
    ".ps1", ".bat", ".spec", ".txt", ".json", ".md",
}
_SKIP_DIRS = {
    "__pycache__", ".git", ".venv", "venv", ".pytest_cache",
    ".private_keys", "node_modules", "build", "dist", "data",
    "llm_engine", "llm_engine-trained", "backups", "reports",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_signed_files(root_dir: str | Path) -> Dict[str, str]:
    """Deterministically hash all protected source & config files relative to `root_dir`."""
    root = Path(root_dir).resolve()
    file_hashes: Dict[str, str] = {}

    for root_file in _SIGNED_ROOT_FILES:
        p = root / root_file
        if p.is_file():
            file_hashes[root_file] = _sha256_file(p)

    for tree_name in _SIGNED_TREES:
        base = root / tree_name
        if not base.is_dir():
            continue
        for cur_root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for fname in sorted(files):
                low = fname.lower()
                if low.endswith((".pyc", ".pyo", ".key", ".pem", ".pfx")):
                    continue
                fp = Path(cur_root) / fname
                if fp.suffix.lower() not in _SIGNED_EXTS:
                    continue
                rel = fp.relative_to(root).as_posix()
                file_hashes[rel] = _sha256_file(fp)

    return dict(sorted(file_hashes.items(), key=lambda kv: kv[0]))


def _canonical_signing_payload(envelope: Dict[str, Any]) -> bytes:
    """Serialize the exact canonical signing payload (excluding the signature field itself)."""
    payload = {
        "schema_version": envelope["schema_version"],
        "project_name": envelope["project_name"],
        "signer": envelope["signer"],
        "copyright_notice": envelope["copyright_notice"],
        "algorithm": envelope["algorithm"],
        "public_key_hex": envelope["public_key_hex"],
        "key_fingerprint": envelope["key_fingerprint"],
        "signed_at_utc": envelope["signed_at_utc"],
        "file_count": envelope["file_count"],
        "manifest_sha256": envelope["manifest_sha256"],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _compute_manifest_root_hash(files_map: Dict[str, str]) -> str:
    h = hashlib.sha256()
    for rel_path, digest in sorted(files_map.items(), key=lambda kv: kv[0]):
        h.update(f"{rel_path}:{digest}\n".encode("utf-8"))
    return h.hexdigest()


def save_private_key(private_key_path: str | Path, seed_32: bytes, signer: str = COPYRIGHT_SIGNATURE) -> str:
    """Save Ed25519 private seed locally in JSON vault format (NEVER distribute)."""
    pub = ed25519_public_key(seed_32)
    pub_hex = pub.hex()
    p = Path(private_key_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "warning": "PRIVATE KEY — DO NOT COMMIT TO GIT OR DISTRIBUTE IN INSTALLERS",
        "signer": signer,
        "algorithm": "Ed25519 (RFC 8032)",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "key_fingerprint": compute_key_fingerprint(pub_hex),
        "public_key_hex": pub_hex,
        "private_seed_hex": seed_32.hex(),
    }
    p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return pub_hex


def load_private_key(private_key_path: str | Path) -> Tuple[bytes, str]:
    doc = json.loads(Path(private_key_path).read_text(encoding="utf-8"))
    seed = bytes.fromhex(doc["private_seed_hex"].strip())
    pub_hex = ed25519_public_key(seed).hex()
    return seed, pub_hex


def write_public_key_file(public_key_path: str | Path, pub_hex: str, signer: str = COPYRIGHT_SIGNATURE) -> Path:
    p = Path(public_key_path)
    fp = compute_key_fingerprint(pub_hex)
    content = (
        f"# {PROJECT_NAME} — Official Digital Signature Public Key\n"
        f"# Signer: {signer}\n"
        f"# Notice: {COPYRIGHT_NOTICE}\n"
        f"# Algorithm: Ed25519 (RFC 8032)\n"
        f"# Fingerprint: {fp}\n"
        f"signer={signer}\n"
        f"fingerprint={fp}\n"
        f"ed25519_public_key={pub_hex}\n"
    )
    p.write_text(content, encoding="utf-8")
    return p


def read_public_key_file(public_key_path: str | Path) -> Optional[str]:
    p = Path(public_key_path)
    if not p.is_file():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("ed25519_public_key="):
            return line.split("=", 1)[1].strip()
    return None


def sign_project(
    root_dir: str | Path,
    private_key_path: str | Path,
    output_sig_path: Optional[str | Path] = None,
    output_pub_path: Optional[str | Path] = None,
    signer: str = COPYRIGHT_SIGNATURE,
) -> Dict[str, Any]:
    """Hash all protected project files and emit cryptographically signed SIGNATURE.json + SIGNATURE.pub."""
    root = Path(root_dir).resolve()
    seed, pub_hex = load_private_key(private_key_path)
    files_map = collect_signed_files(root)
    manifest_root = _compute_manifest_root_hash(files_map)
    fp = compute_key_fingerprint(pub_hex)

    envelope: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "project_name": PROJECT_NAME,
        "signer": signer,
        "copyright_notice": f"Copyright (c) {COPYRIGHT_YEAR} {signer}. All Rights Reserved.",
        "algorithm": SIGNATURE_ALGORITHM,
        "public_key_hex": pub_hex,
        "key_fingerprint": fp,
        "signed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(files_map),
        "manifest_sha256": manifest_root,
    }
    payload_bytes = _canonical_signing_payload(envelope)
    sig_hex = ed25519_sign(seed, payload_bytes).hex()
    envelope["ed25519_signature_hex"] = sig_hex
    envelope["files"] = files_map

    sig_out = Path(output_sig_path) if output_sig_path else (root / SIGNATURE_FILENAME)
    sig_out.write_text(json.dumps(envelope, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    pub_out = Path(output_pub_path) if output_pub_path else (root / PUBLIC_KEY_FILENAME)
    write_public_key_file(pub_out, pub_hex, signer=signer)
    return envelope


def sign_single_file(
    target_file: str | Path,
    private_key_path: str | Path,
    output_sig_path: Optional[str | Path] = None,
    signer: str = COPYRIGHT_SIGNATURE,
) -> Dict[str, Any]:
    """Create a detached Ed25519 + SHA-256 signature file for any release archive (.zip / .exe / .pdf)."""
    target = Path(target_file).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"File not found: {target}")
    seed, pub_hex = load_private_key(private_key_path)
    file_hash = _sha256_file(target)
    fp = compute_key_fingerprint(pub_hex)
    envelope: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "project_name": PROJECT_NAME,
        "signer": signer,
        "copyright_notice": f"Copyright (c) {COPYRIGHT_YEAR} {signer}. All Rights Reserved.",
        "algorithm": "Ed25519 (RFC 8032) + SHA-256 Detached File Signature",
        "public_key_hex": pub_hex,
        "key_fingerprint": fp,
        "signed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": 1,
        "manifest_sha256": file_hash,
        "target_filename": target.name,
        "target_size_bytes": target.stat().st_size,
    }
    sig_hex = ed25519_sign(seed, _canonical_signing_payload(envelope)).hex()
    envelope["ed25519_signature_hex"] = sig_hex

    out_path = Path(output_sig_path) if output_sig_path else Path(f"{target}.babyleesiniuchi.sig.json")
    out_path.write_text(json.dumps(envelope, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return envelope


def verify_single_file(
    target_file: str | Path,
    sig_path: Optional[str | Path] = None,
    expected_public_key_hex: Optional[str] = None,
) -> Dict[str, Any]:
    target = Path(target_file).resolve()
    sp = Path(sig_path) if sig_path else Path(f"{target}.babyleesiniuchi.sig.json")
    if not target.is_file() or not sp.is_file():
        return {"valid": False, "status": "MISSING_FILE_OR_SIGNATURE", "message": "Thiếu tệp mục tiêu hoặc tệp chữ ký."}

    env = json.loads(sp.read_text(encoding="utf-8"))
    expected_pk = (expected_public_key_hex or TRUSTED_PUBLIC_KEY_HEX or env.get("public_key_hex", "")).strip().lower()
    env_pk = str(env.get("public_key_hex", "")).strip().lower()
    if expected_pk and env_pk != expected_pk:
        return {"valid": False, "status": "UNTRUSTED_KEY", "message": "Public key không khớp khóa gốc của BabyLeeSiniuchi."}

    actual_hash = _sha256_file(target)
    if actual_hash != env.get("manifest_sha256"):
        return {"valid": False, "status": "TAMPERED_FILE", "message": "SHA-256 tệp không khớp (tệp đã bị sửa đổi)."}

    sig_ok = ed25519_verify(
        bytes.fromhex(env_pk),
        _canonical_signing_payload(env),
        bytes.fromhex(str(env.get("ed25519_signature_hex", ""))),
    )
    if not sig_ok:
        return {"valid": False, "status": "INVALID_SIGNATURE", "message": "Chữ ký Ed25519 không hợp lệ."}

    return {
        "valid": True,
        "status": "VERIFIED",
        "signer": env.get("signer"),
        "key_fingerprint": env.get("key_fingerprint"),
        "sha256": actual_hash,
        "signed_at_utc": env.get("signed_at_utc"),
        "message": f"Chữ ký số hợp lệ — Bản quyền thuộc {env.get('signer')}.",
    }


def verify_project_signature(
    root_dir: str | Path,
    sig_path: Optional[str | Path] = None,
    expected_public_key_hex: Optional[str] = None,
    check_extra_files: bool = False,
) -> Dict[str, Any]:
    """
    Verify both cryptographic Ed25519 signature and per-file SHA-256 integrity of the project.
    """
    root = Path(root_dir).resolve()
    sp = Path(sig_path) if sig_path else (root / SIGNATURE_FILENAME)
    if not sp.is_file():
        return {
            "valid": False,
            "status": "MISSING_SIGNATURE",
            "signer": COPYRIGHT_SIGNATURE,
            "key_fingerprint": compute_key_fingerprint(TRUSTED_PUBLIC_KEY_HEX) if TRUSTED_PUBLIC_KEY_HEX else "UNSET",
            "verified_files": 0,
            "tampered_files": [],
            "missing_files": [],
            "extra_files": [],
            "message": f"Không tìm thấy tệp chữ ký {SIGNATURE_FILENAME}.",
        }

    try:
        env = json.loads(sp.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "valid": False,
            "status": "CORRUPT_SIGNATURE",
            "signer": COPYRIGHT_SIGNATURE,
            "verified_files": 0,
            "tampered_files": [],
            "missing_files": [],
            "extra_files": [],
            "message": f"Tệp chữ ký bị hỏng JSON: {exc}",
        }

    env_pk = str(env.get("public_key_hex", "")).strip().lower()
    trusted_pk = (expected_public_key_hex or TRUSTED_PUBLIC_KEY_HEX or "").strip().lower()
    pub_file_pk = (read_public_key_file(root / PUBLIC_KEY_FILENAME) or "").strip().lower()

    if trusted_pk and env_pk != trusted_pk:
        return {
            "valid": False,
            "status": "UNTRUSTED_KEY",
            "signer": env.get("signer", "UNKNOWN"),
            "key_fingerprint": env.get("key_fingerprint", "UNKNOWN"),
            "verified_files": 0,
            "tampered_files": [],
            "missing_files": [],
            "extra_files": [],
            "message": "Khóa công khai trong SIGNATURE.json không khớp khóa bản quyền gốc của BabyLeeSiniuchi.",
        }

    if pub_file_pk and env_pk != pub_file_pk:
        return {
            "valid": False,
            "status": "PUBLIC_KEY_MISMATCH",
            "signer": env.get("signer", "UNKNOWN"),
            "key_fingerprint": env.get("key_fingerprint", "UNKNOWN"),
            "verified_files": 0,
            "tampered_files": [],
            "missing_files": [],
            "extra_files": [],
            "message": "SIGNATURE.pub và SIGNATURE.json không đồng nhất khóa công khai.",
        }

    if env.get("signer") != COPYRIGHT_SIGNATURE:
        return {
            "valid": False,
            "status": "SIGNER_TAMPERED",
            "signer": str(env.get("signer", "")),
            "key_fingerprint": env.get("key_fingerprint", ""),
            "verified_files": 0,
            "tampered_files": [],
            "missing_files": [],
            "extra_files": [],
            "message": f"Tên chủ sở hữu bị thay đổi (kỳ vọng '{COPYRIGHT_SIGNATURE}').",
        }

    # 1. Verify manifest root hash matches declared file map
    declared_files: Dict[str, str] = env.get("files") or {}
    recomputed_root = _compute_manifest_root_hash(declared_files)
    if recomputed_root != env.get("manifest_sha256"):
        return {
            "valid": False,
            "status": "MANIFEST_MISMATCH",
            "signer": env.get("signer"),
            "key_fingerprint": env.get("key_fingerprint"),
            "verified_files": 0,
            "tampered_files": [],
            "missing_files": [],
            "extra_files": [],
            "message": "Manifest root SHA-256 không khớp danh sách tệp.",
        }

    # 2. Verify Ed25519 signature over canonical payload
    try:
        sig_ok = ed25519_verify(
            bytes.fromhex(env_pk),
            _canonical_signing_payload(env),
            bytes.fromhex(str(env.get("ed25519_signature_hex", ""))),
        )
    except ValueError:
        sig_ok = False

    if not sig_ok:
        return {
            "valid": False,
            "status": "INVALID_SIGNATURE",
            "signer": env.get("signer"),
            "key_fingerprint": env.get("key_fingerprint"),
            "verified_files": 0,
            "tampered_files": [],
            "missing_files": [],
            "extra_files": [],
            "message": "Chữ ký mật mã Ed25519 KHÔNG HỢP LỆ (có dấu hiệu giả mạo).",
        }

    # 3. Verify every declared file on disk
    tampered: List[str] = []
    missing: List[str] = []
    verified_count = 0
    for rel_path, expected_sha in declared_files.items():
        fp = root / rel_path
        if not fp.is_file():
            missing.append(rel_path)
            continue
        if _sha256_file(fp) != expected_sha:
            tampered.append(rel_path)
        else:
            verified_count += 1

    extra: List[str] = []
    if check_extra_files:
        actual_files = collect_signed_files(root)
        extra = sorted(set(actual_files.keys()) - set(declared_files.keys()))

    is_valid = (len(tampered) == 0) and (len(missing) == 0) and (not check_extra_files or len(extra) == 0)
    status = "VERIFIED" if is_valid else "TAMPERED_FILES"
    if is_valid:
        msg = (
            f"Hợp lệ — Đã xác thực mật mã Ed25519 ({verified_count}/{len(declared_files)} tệp nguyên vẹn) "
            f"| Bản quyền: {COPYRIGHT_SIGNATURE}."
        )
    else:
        msg = (
            f"Phát hiện thay đổi trái phép: {len(tampered)} tệp bị sửa, "
            f"{len(missing)} tệp bị thiếu, {len(extra)} tệp lạ."
        )

    return {
        "valid": is_valid,
        "status": status,
        "signer": env.get("signer"),
        "copyright_notice": env.get("copyright_notice"),
        "algorithm": env.get("algorithm"),
        "key_fingerprint": env.get("key_fingerprint"),
        "public_key_hex": env_pk,
        "manifest_sha256": env.get("manifest_sha256"),
        "signed_at_utc": env.get("signed_at_utc"),
        "file_count": len(declared_files),
        "verified_files": verified_count,
        "tampered_files": tampered,
        "missing_files": missing,
        "extra_files": extra,
        "message": msg,
    }


def compute_artifact_watermark(identifier: str) -> str:
    """Compact traceable copyright watermark for exported PDF reports and UI headers."""
    fp = compute_key_fingerprint(TRUSTED_PUBLIC_KEY_HEX) if TRUSTED_PUBLIC_KEY_HEX else "BLS-UNINITIALIZED"
    tag = hashlib.sha256(f"{COPYRIGHT_SIGNATURE}|{fp}|{identifier}".encode("utf-8")).hexdigest()[:12].upper()
    return f"© {COPYRIGHT_YEAR} {COPYRIGHT_SIGNATURE} | KeyID: {fp} | Seal: {tag}"


def ensure_project_signature_updated(
    root_dir: str | Path,
    private_key_path: Optional[str | Path] = None,
    auto_sign_if_key_present: bool = True,
    strict_extra: bool = True,
    expected_public_key_hex: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Automatically verify project copyright signature and, when files legitimately changed
    on the owner's workstation holding the matching Ed25519 private key, re-sign and re-verify.
    """
    root = Path(root_dir).resolve()
    key_path = Path(private_key_path) if private_key_path else (root / DEFAULT_PRIVATE_KEY_REL)
    trusted_pk = (expected_public_key_hex or TRUSTED_PUBLIC_KEY_HEX or "").strip().lower()

    res = verify_project_signature(
        root,
        expected_public_key_hex=trusted_pk or None,
        check_extra_files=strict_extra,
    )
    if res["valid"]:
        return {**res, "action": "ALREADY_VERIFIED"}

    resignable_statuses = {"TAMPERED_FILES", "MISSING_SIGNATURE", "MANIFEST_MISMATCH"}
    if not auto_sign_if_key_present or not key_path.is_file():
        return {**res, "action": "BLOCKED_NO_PRIVATE_KEY"}

    if res.get("status") not in resignable_statuses:
        return {**res, "action": "BLOCKED_SECURITY_MISMATCH"}

    _, key_pub_hex = load_private_key(key_path)
    if trusted_pk and key_pub_hex.strip().lower() != trusted_pk:
        return {
            **res,
            "valid": False,
            "status": "UNTRUSTED_KEY",
            "action": "BLOCKED_PRIVATE_KEY_MISMATCH",
            "message": "Khóa bí mật cục bộ không khớp khóa công khai gốc của BabyLeeSiniuchi.",
        }

    sign_project(root, key_path, signer=COPYRIGHT_SIGNATURE)
    post = verify_project_signature(
        root,
        expected_public_key_hex=trusted_pk or key_pub_hex,
        check_extra_files=strict_extra,
    )
    if not post["valid"]:
        raise RuntimeError(f"Auto-resign verification failed: {post['message']}")
    return {
        **post,
        "action": "AUTO_RESIGNED_AND_VERIFIED",
        "previous_status": res.get("status"),
    }


def audit_zip_copyright_compliance(
    zip_path: str | Path,
    expected_public_key_hex: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Inspect a release ZIP archive without extracting to verify:
    1. Required copyright files (LICENSE, NOTICE, SIGNATURE.json, SIGNATURE.pub) are present.
    2. Zero private keys (.private_keys/, *.key, *.pem, *.pfx, *.p12) were leaked.
    3. Archived SIGNATURE.json passes Ed25519 verification against TRUSTED_PUBLIC_KEY_HEX.
    """
    import zipfile

    zp = Path(zip_path).resolve()
    if not zp.is_file():
        return {
            "valid": False,
            "has_required_files": False,
            "leaked_secrets": [],
            "signer": "UNKNOWN",
            "key_fingerprint": "UNKNOWN",
            "message": f"Không tìm thấy gói ZIP: {zp}",
        }

    required = ("LICENSE", "NOTICE", SIGNATURE_FILENAME, PUBLIC_KEY_FILENAME)
    secret_exts = (".key", ".pem", ".pfx", ".p12")
    trusted_pk = (expected_public_key_hex or TRUSTED_PUBLIC_KEY_HEX or "").strip().lower()

    with zipfile.ZipFile(zp, "r") as zf:
        names = [n.replace("\\", "/") for n in zf.namelist()]
        found_req = {}
        leaked: List[str] = []

        for name in names:
            low = name.lower()
            base = os.path.basename(name)
            if ".private_keys/" in low or low.startswith(".private_keys") or low.endswith(secret_exts):
                leaked.append(name)
            for req in required:
                if base == req and req not in found_req:
                    found_req[req] = name

        missing_req = [r for r in required if r not in found_req]
        has_required = len(missing_req) == 0

        if leaked:
            return {
                "valid": False,
                "has_required_files": has_required,
                "leaked_secrets": leaked,
                "signer": "UNKNOWN",
                "key_fingerprint": "UNKNOWN",
                "message": f"PHÁT HIỆN RÒ RỈ KHÓA BÍ MẬT trong gói ZIP: {', '.join(leaked[:5])}",
            }

        if not has_required:
            return {
                "valid": False,
                "has_required_files": False,
                "leaked_secrets": [],
                "signer": "UNKNOWN",
                "key_fingerprint": "UNKNOWN",
                "message": f"Thiếu hồ sơ bản quyền bắt buộc trong ZIP: {', '.join(missing_req)}",
            }

        try:
            env = json.loads(zf.read(found_req[SIGNATURE_FILENAME]).decode("utf-8"))
        except Exception as exc:
            return {
                "valid": False,
                "has_required_files": True,
                "leaked_secrets": [],
                "signer": "UNKNOWN",
                "key_fingerprint": "UNKNOWN",
                "message": f"SIGNATURE.json trong ZIP bị lỗi định dạng: {exc}",
            }

    env_pk = str(env.get("public_key_hex", "")).strip().lower()
    signer = str(env.get("signer", ""))
    fp = str(env.get("key_fingerprint", ""))

    if signer != COPYRIGHT_SIGNATURE:
        return {
            "valid": False,
            "has_required_files": True,
            "leaked_secrets": [],
            "signer": signer,
            "key_fingerprint": fp,
            "message": f"Tên bản quyền trong ZIP không hợp lệ: {signer}",
        }
    if trusted_pk and env_pk != trusted_pk:
        return {
            "valid": False,
            "has_required_files": True,
            "leaked_secrets": [],
            "signer": signer,
            "key_fingerprint": fp,
            "message": "Public key trong ZIP không khớp khóa bản quyền gốc BabyLeeSiniuchi.",
        }

    try:
        sig_ok = ed25519_verify(
            bytes.fromhex(env_pk),
            _canonical_signing_payload(env),
            bytes.fromhex(str(env.get("ed25519_signature_hex", ""))),
        )
    except ValueError:
        sig_ok = False

    if not sig_ok:
        return {
            "valid": False,
            "has_required_files": True,
            "leaked_secrets": [],
            "signer": signer,
            "key_fingerprint": fp,
            "message": "Chữ ký mật mã Ed25519 bên trong gói ZIP không hợp lệ.",
        }

    return {
        "valid": True,
        "has_required_files": True,
        "leaked_secrets": [],
        "signer": signer,
        "key_fingerprint": fp,
        "manifest_sha256": env.get("manifest_sha256"),
        "message": f"Gói ZIP tuân thủ bản quyền {signer} (KeyFP={fp}, không rò rỉ khóa bí mật).",
    }
