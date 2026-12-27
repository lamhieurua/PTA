"""
Hằng số vật lý & Quy đổi đơn vị chuẩn tập trung cho Phân tích Áp suất Chuyển tiếp (PTA).
Hỗ trợ 3 hệ đơn vị:
- Field (US Oilfield): psi, STB/d, ft, mD, cP, RB/STB, psi^-1, hr
- SI (Metric/Bar): bar, m^3/d, m, mD, cP, rm^3/sm^3, bar^-1, hr
- Petrobras_Metric (kgf/cm^2): kgf/cm^2, m^3/d, m, mD, cP, rm^3/sm^3, (kgf/cm^2)^-1, hr

Quy chuẩn Bourdet vs Semilog trong hệ US Oilfield:
- Đạo hàm Bourdet theo ln(t_e): dp'_IARF = d(dp)/d(ln t_e) = 70.6 * q * B * mu / (k * h)
  => k * h = 70.6 * q * B * mu / dp'_IARF   (70.6 = 141.2 / 2)
- Độ dốc bán logarit MDH/Horner theo log10(t_e): m = d(dp)/d(log10 t_e) = 162.6 * q * B * mu / (k * h)
  => k * h = 162.6 * q * B * mu / m        (m = ln(10) * dp'_IARF ≈ 2.302585 * dp'_IARF)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple
import numpy as np

# Hằng số toán học
LN10 = math.log(10.0)  # 2.302585092994046

# Hằng số giải tích PTA — Hệ US Oilfield (Field Units)
FIELD_DARCY_RADIAL = 141.2               # psi * mD * ft / (STB/d * RB/STB * cP)
FIELD_BOURDET_CONST = 70.6               # = 141.2 / 2.0 (cho đạo hàm Bourdet theo ln t_e)
FIELD_SEMILOG_CONST_EXACT = FIELD_BOURDET_CONST * LN10  # 162.5625...
FIELD_SEMILOG_CONST_SPE = 162.6          # Quy ước giáo trình SPE cho độ dốc log10 t_e
FIELD_DIFFUSIVITY_CONST = 0.0002637      # t_D = 0.0002637 * k * t / (phi * mu * ct * rw^2)
FIELD_SKIN_FACTOR = 0.5 * LN10           # 1.1512925...
FIELD_SKIN_OFFSET = 3.2275               # Hằng số quy đổi 1-giờ trong phương trình Skin
FIELD_WBS_HOURS_PER_DAY = 24.0
FIELD_BBL_TO_FT3 = 5.614583333
FIELD_CD_CONST = FIELD_BBL_TO_FT3 / (2.0 * math.pi)     # 0.893588...
FIELD_RINV_CONST = 0.029                 # r_inv (ft) = 0.029 * sqrt(k * dt / (phi * mu * ct))
FIELD_FAULT_LF_CONST = 0.01217           # L_f (ft) = 0.01217 * sqrt(k * dt_fault / (phi * mu * ct))
FIELD_PEACEMAN_FACTOR = 0.28
FIELD_PROD_INDEX_CONST = 0.00708

# Hệ số quy đổi đơn vị về US Oilfield
FT_PER_M = 3.280839895013123
M_PER_FT = 0.3048
BBL_PER_M3 = 6.289810770432105
PSI_PER_BAR = 14.503773773020923
PSI_PER_KGF_CM2 = 14.22334330711956

# Hằng số đối chiếu trực tiếp Petrobras Metric (kgf/cm^2, m^3/d, m, mD, cP)
# Tham chiếu: 141.2 * (BBL_PER_M3) / (PSI_PER_KGF_CM2 * FT_PER_M) ≈ 19.035; chia 2 => 9.517
PETROBRAS_DARCY_RADIAL = FIELD_DARCY_RADIAL * BBL_PER_M3 / (PSI_PER_KGF_CM2 * FT_PER_M)
PETROBRAS_BOURDET_CONST = PETROBRAS_DARCY_RADIAL / 2.0

SUPPORTED_UNIT_SYSTEMS = ("Field", "SI", "Petrobras_Metric")


def canonical_unit_system(unit_system: str) -> str:
    """Chuẩn hóa tên hệ đơn vị về 'Field', 'SI' hoặc 'Petrobras_Metric'."""
    u = str(unit_system or "Field").strip().lower()
    if u in ("si", "metric", "bar", "metric_bar"):
        return "SI"
    if u in ("petrobras", "petrobras_metric", "kgf", "kgf/cm2", "anp"):
        return "Petrobras_Metric"
    return "Field"


def normalize_inputs_to_field(
    dp: np.ndarray,
    derv: np.ndarray,
    deck: Dict[str, Any],
    unit_system: str = "Field",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float], str]:
    """
    Quy đổi chuỗi áp suất (dp, derv) và thông số giếng (q, B, mu, h, phi, ct, rw) về hệ US Oilfield.
    Trả về: (dp_psi, derv_psi, field_deck, canonical_unit_system).
    """
    u_canon = canonical_unit_system(unit_system)
    dp_arr = np.asarray(dp, dtype=np.float64)
    derv_arr = np.asarray(derv, dtype=np.float64)

    q = float(deck.get("q_bpd", 1000.0))
    b_fvf = float(deck.get("B_rb_stb", 1.25))
    mu = float(deck.get("mu_cp", 1.5))
    h = float(deck.get("h_ft", 50.0))
    phi = float(deck.get("phi", 0.18))
    ct = float(deck.get("ct_psi_inv", 1.2e-5))
    rw = float(deck.get("rw_ft", 0.354))
    tp = float(deck.get("t_producing_hr", 120.0))

    if u_canon == "SI":
        p_scale = PSI_PER_BAR
        q_scale = BBL_PER_M3
        len_scale = FT_PER_M
        ct_scale = 1.0 / PSI_PER_BAR
    elif u_canon == "Petrobras_Metric":
        p_scale = PSI_PER_KGF_CM2
        q_scale = BBL_PER_M3
        len_scale = FT_PER_M
        ct_scale = 1.0 / PSI_PER_KGF_CM2
    else:
        p_scale = 1.0
        q_scale = 1.0
        len_scale = 1.0
        ct_scale = 1.0

    field_deck = {
        "q_bpd": q * q_scale,
        "B_rb_stb": b_fvf,
        "mu_cp": mu,
        "h_ft": h * len_scale,
        "phi": phi,
        "ct_psi_inv": ct * ct_scale,
        "rw_ft": rw * len_scale,
        "t_producing_hr": tp,
    }
    return dp_arr * p_scale, derv_arr * p_scale, field_deck, u_canon


def detect_unit_system_from_df(columns_lower: Dict[str, Any], rw_value: float = 0.354, filepath: str = "") -> str:
    """
    Tự động phát hiện hệ đơn vị dữ liệu đầu vào một cách minh bạch.
    """
    if "unit_system" in columns_lower:
        return "Field"  # giá trị trong cột sẽ được đọc riêng ở caller
    fp_low = str(filepath or "").lower()
    col_keys = " ".join(columns_lower.keys())
    if "kgf" in col_keys or (
        ("petrobras_cenpes" in fp_low or "petrobras_ext_" in fp_low) and 0.0 < rw_value <= 0.20
    ):
        return "Petrobras_Metric"
    if "pressure_bar" in col_keys or "(bar)" in col_keys or "_bar" in col_keys:
        return "SI"
    return "Field"
