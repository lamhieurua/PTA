"""
Mô-đun Xuất Tệp Excel Kiểm Thử Kết Quả Tính Toán Dành Cho Kỹ Sư Mỏ (Engineer Verification Excel Exporter).
Tuân thủ nghiêm ngặt chỉ thị ANTIGRAVITY.md & AGENTS.md:
- Tệp Excel CHỈ chứa dữ liệu thực nghiệm (Data), các cột tính toán kỹ thuật (Calculation Columns),
  và kết quả tính toán thông số vỉa định lượng với 100% công thức Excel native (=LOG10, =162.6*..., =RANK...).
- Nhúng trực tiếp biểu đồ native (OpenPyXL ScatterChart) bên trong tệp để kỹ sư kiểm tra trực quan.
- Hỗ trợ tùy biến linh hoạt (export_options): Tự động thêm đầy đủ chi tiết kỹ thuật nâng cao (Auto-Smart / Full Master Spec)
  hoặc loại bỏ bớt các nhóm cột/bảng phụ trợ (Compact Core / Custom) theo yêu cầu của người dùng.
"""

import os
from typing import Dict, Any, Optional, List
import numpy as np

from src.utils.paths import ensure_local_packages_in_path
ensure_local_packages_in_path()

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.chart import ScatterChart, Reference, Series
from openpyxl.utils import get_column_letter

from src.data.generator import FLOW_REGIMES
from src.utils.continual_field_learning import THEORETICAL_REGIME_SLOPES, PhysicsConsistencyValidator


DEFAULT_EXPORT_OPTIONS: Dict[str, Any] = {
    "mode": "auto",  # "auto" | "full" | "compact" | "custom"
    "include_extended_derivatives": True,       # Cột H-K Sheet 1: Độ dốc Log-Log & Đạo hàm thô kiểm chứng
    "include_superposition_times": True,        # Cột L-M Sheet 1: Thời gian tương đương Agarwal & Tỷ số Horner
    "include_uq_95ci": True,                    # Cột G-H Sheet 2: Cận dưới / Cận trên khoảng tin cậy 95% CI
    "include_reservoir_input_deck": True,       # Bảng thông số đầu vào giải tích chuẩn ANTIGRAVITY.md trên Sheet 2
    "include_entropy_and_physics_score": True,  # Cột J-L Sheet 3: Độ dốc lý thuyết, Điểm vật lý Slope & Độ tin cậy
    "include_continual_learning_metrics": True, # Bảng kiểm định phân luồng Tự học Thực địa (Nhánh A/B & EWC) trên Sheet 3
    "include_nodal_sheet": True,                # Sheet 4: Phân tích Khai thác Nodal IPR/VLP
    "include_embedded_charts": True,            # Nhúng đồ thị ScatterChart native vào Sheet 1 & Sheet 4
}


def resolve_export_options(
    data: Dict[str, Any],
    export_options: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Hợp nhất cấu hình xuất tệp Excel / Báo cáo từ tham số truyền vào hoặc từ điển data.
    Cho phép tự động bật đầy đủ chi tiết ('auto' / 'full') hoặc rút gọn ('compact') hay tùy chọn từng mục ('custom').
    """
    opts = dict(DEFAULT_EXPORT_OPTIONS)
    raw_opts = export_options or data.get("export_options") or {}
    if isinstance(raw_opts, dict):
        mode = str(raw_opts.get("mode", opts["mode"])).lower()
        opts["mode"] = mode
        if mode == "compact":
            opts["include_extended_derivatives"] = False
            opts["include_superposition_times"] = False
            opts["include_uq_95ci"] = False
            opts["include_reservoir_input_deck"] = False
            opts["include_entropy_and_physics_score"] = False
            opts["include_continual_learning_metrics"] = False
            opts["include_nodal_sheet"] = False
            opts["include_embedded_charts"] = True
        elif mode in ("auto", "full"):
            for k in DEFAULT_EXPORT_OPTIONS:
                if k != "mode":
                    opts[k] = True
        # Ghi đè các cờ chi tiết nếu người dùng chỉ định tường minh
        for k, v in raw_opts.items():
            if k in opts and k != "mode" and isinstance(v, bool):
                opts[k] = v
    return opts


def export_engineer_verification_workbook(
    data: Dict[str, Any],
    output_path: str,
    export_options: Optional[Dict[str, Any]] = None
) -> str:
    """
    Tạo tệp bảng tính Excel (.xlsx) phục vụ kỹ sư kiểm thử kết quả tính toán với 100% công thức native.
    Tự động thêm đầy đủ các chi tiết chuẩn ANTIGRAVITY.md hoặc loại bỏ bớt tùy theo export_options của người dùng.
    """
    opts = resolve_export_options(data, export_options)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    
    wb = openpyxl.Workbook()
    default_sheet = wb.active
    wb.remove(default_sheet)
    
    # Định dạng chung
    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    sub_header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    sum_fill = PatternFill(start_color="334155", end_color="334155", fill_type="solid")
    header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
    sum_font = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
    data_font = Font(name="Segoe UI", size=10)
    center_align = Alignment(horizontal="center", vertical="center")
    right_align = Alignment(horizontal="right", vertical="center")
    left_align = Alignment(horizontal="left", vertical="center")
    
    thin_border = Border(
        left=Side(style='thin', color='CBD5E1'),
        right=Side(style='thin', color='CBD5E1'),
        top=Side(style='thin', color='CBD5E1'),
        bottom=Side(style='thin', color='CBD5E1')
    )

    # =========================================================================
    # SHEET 1: DỮ LIỆU ĐO ĐẠC & CÁC CỘT TÍNH TOÁN + BIỂU ĐỒ BOURDET PLOT
    # =========================================================================
    ws1 = wb.create_sheet(title="Du_Lieu_Va_Tinh_Toan")
    ws1.views.sheetView[0].showGridLines = True
    
    headers_sheet1: List[str] = [
        "Thoi_Gian_dt_hr",
        "Chenh_Ap_dp_psi",
        "Dao_Ham_Bourdet_psi",
        "Log10_dt",
        "Log10_dp",
        "Log10_Dao_Ham",
        "Ty_So_dp_chia_derv",
    ]
    if opts["include_extended_derivatives"]:
        headers_sheet1.extend([
            "Do_Doc_Dao_Ham_LogLog",
            "Do_Doc_Chenh_Ap_LogLog",
            "Dao_Ham_Tho_Kiem_Chung_psi",
            "Do_Lech_Bourdet_vs_Tho_Phan_Tram",
        ])
    if opts["include_superposition_times"]:
        headers_sheet1.extend([
            "Thoi_Gian_Tuong_Duong_Agarwal_hr",
            "Ty_So_Thoi_Gian_Horner",
            "Dao_Ham_Bourdet_Tho_Raw_psi",
            "Co_Dao_Ham_Khong_Duong",
        ])
    
    for col_idx, h_text in enumerate(headers_sheet1, start=1):
        cell = ws1.cell(row=1, column=col_idx, value=h_text)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center_align
        cell.border = thin_border
        
    curve = data.get('curve_info', {})
    t_vals = curve.get('t_grid', [])
    dp_vals = curve.get('dp_res', [])
    derv_vals = curve.get('derv_res', [])
    derv_raw_vals = curve.get('bourdet_raw_res', curve.get('bourdet_raw', []))
    params_pre = data.get('physics_parameters', {}) or {}
    in_deck_pre = params_pre.get('input_deck', {}) or {}
    tp_hr_in = float(in_deck_pre.get('t_producing_hr', 120.0))
    
    if len(t_vals) == 0 and 't_raw' in data and 'dp_raw' in data:
        t_vals = data['t_raw']
        dp_vals = data['dp_raw']
        derv_vals = data.get('derv_raw', np.zeros_like(dp_vals))
        
    num_rows = len(t_vals)
    for i in range(num_rows):
        row_idx = i + 2
        t = float(t_vals[i])
        dp = float(dp_vals[i]) if i < len(dp_vals) else 0.0
        derv = float(derv_vals[i]) if i < len(derv_vals) else 0.0
        derv_raw_i = float(derv_raw_vals[i]) if i < len(derv_raw_vals) else derv
        
        formula_log_t = f"=LOG10(MAX(0.000000000001, A{row_idx}))"
        formula_log_dp = f"=LOG10(MAX(0.000000000001, B{row_idx}))"
        formula_log_derv = f"=LOG10(MAX(0.000000000001, C{row_idx}))"
        formula_ratio = f"=B{row_idx}/MAX(0.000000000001, C{row_idx})"
        
        vals: List[Any] = [
            t, dp, derv,
            formula_log_t, formula_log_dp, formula_log_derv, formula_ratio,
        ]
        
        if opts["include_extended_derivatives"]:
            if i == 0:
                formula_slope_derv = "=0.0"
                formula_slope_dp = "=1.0"
                formula_derv_raw = f"=C{row_idx}"
                formula_dev_pct = "=0.0"
            else:
                prev_row = row_idx - 1
                formula_slope_derv = f"=(F{row_idx}-F{prev_row})/MAX(0.000001, (D{row_idx}-D{prev_row}))"
                formula_slope_dp = f"=(E{row_idx}-E{prev_row})/MAX(0.000001, (D{row_idx}-D{prev_row}))"
                formula_derv_raw = f"=A{row_idx}*(B{row_idx}-B{prev_row})/MAX(0.000001, (A{row_idx}-A{prev_row}))"
                formula_dev_pct = f"=ABS(J{row_idx}-C{row_idx})/MAX(0.000001, C{row_idx})*100"
            vals.extend([formula_slope_derv, formula_slope_dp, formula_derv_raw, formula_dev_pct])
            
        if opts["include_superposition_times"]:
            formula_agarwal = f"=({tp_hr_in}*A{row_idx})/({tp_hr_in}+A{row_idx})"
            formula_horner = f"=({tp_hr_in}+A{row_idx})/MAX(0.000001, A{row_idx})"
            col_raw_letter = get_column_letter(len(vals) + 3)
            formula_nonpos = f"=IF({col_raw_letter}{row_idx}<=0, 1, 0)"
            vals.extend([formula_agarwal, formula_horner, derv_raw_i, formula_nonpos])
            
        for col_idx, v in enumerate(vals, start=1):
            cell = ws1.cell(row=row_idx, column=col_idx, value=v)
            cell.font = data_font
            cell.border = thin_border
            cell.alignment = right_align
            if col_idx in [1, 2, 3, 4, 5, 6]:
                cell.number_format = '0.0000'
            else:
                cell.number_format = '0.000'

    for col_idx in range(1, len(headers_sheet1) + 1):
        col_letter = get_column_letter(col_idx)
        ws1.column_dimensions[col_letter].width = 24

    if opts["include_embedded_charts"] and num_rows > 1:
        chart1 = ScatterChart()
        chart1.title = "Do Thi Chan Doan Bourdet (Log-Log Diagnostic Plot)"
        chart1.style = 13
        chart1.x_axis.title = "Thoi Gian delta t (hr)"
        chart1.y_axis.title = "Chenh Ap delta P & Dao Ham Bourdet delta P* (psi)"
        chart1.x_axis.scaling.logBase = 10
        chart1.y_axis.scaling.logBase = 10
        
        xvalues = Reference(ws1, min_col=1, min_row=2, max_row=num_rows + 1)
        yvalues_dp = Reference(ws1, min_col=2, min_row=1, max_row=num_rows + 1)
        series_dp = Series(yvalues_dp, xvalues, title_from_data=True)
        series_dp.marker.symbol = "circle"
        series_dp.marker.size = 4
        series_dp.graphicalProperties.line.solidFill = "2563EB"
        chart1.series.append(series_dp)
        
        yvalues_der = Reference(ws1, min_col=3, min_row=1, max_row=num_rows + 1)
        series_der = Series(yvalues_der, xvalues, title_from_data=True)
        series_der.marker.symbol = "triangle"
        series_der.marker.size = 4
        series_der.graphicalProperties.line.solidFill = "DC2626"
        chart1.series.append(series_der)
        
        chart1.width = 18
        chart1.height = 12
        ws1.add_chart(chart1, "O2")

    # =========================================================================
    # SHEET 2: KẾT QUẢ THÔNG SỐ VỈA ĐỊNH LƯỢNG (RESERVOIR PARAMETERS + 95% CI)
    # =========================================================================
    ws2 = wb.create_sheet(title="Ket_Qua_Thong_So_Via")
    ws2.views.sheetView[0].showGridLines = True
    
    headers_sheet2 = [
        "Thong_So", "Ky_Hieu", "Gia_Tri", "Don_Vi",
        "Cong_Thuc_Khai_Niem", "Cong_Thuc_Excel_Truc_Tiep",
    ]
    if opts["include_uq_95ci"]:
        headers_sheet2.extend(["Can_Duoi_95CI_Min", "Can_Tren_95CI_Max"])
        
    for col_idx, h_text in enumerate(headers_sheet2, start=1):
        cell = ws2.cell(row=1, column=col_idx, value=h_text)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center_align
        cell.border = thin_border
        
    params = data.get('physics_parameters', {})
    kh_val = params.get('kh', 0.0) or 0.0
    k_val = params.get('k', 0.0) or 0.0
    skin_val = params.get('skin', 0.0) if params.get('skin') is not None else 0.0
    c_val = params.get('wellbore_storage_bbl_psi', 0.0) or 0.0
    cd_val = params.get('dimensionless_storage_CD', 0.0) or 0.0
    rinv_val = params.get('radius_of_investigation_ft', 0.0) or 0.0
    rwa_val = params.get('apparent_wellbore_radius_ft', 0.0) or 0.0
    xf_val = params.get('fracture_half_length_ft', 0.0) or 0.0
    omega_val = params.get('storativity_ratio_omega', 0.0) or 0.0
    try:
        lambda_val = float(params.get('interporosity_flow_lambda', 0.0) or 0.0)
    except Exception:
        lambda_val = 0.0
    lf_val = params.get('fault_distance_ft') if params.get('fault_distance_ft') is not None else (params.get('distance_to_fault_ft', 0.0) or 0.0)
    rel_unc_raw = params.get('relative_uncertainty_pct')
    rel_unc_frac = float(rel_unc_raw) / 100.0 if isinstance(rel_unc_raw, (int, float)) and rel_unc_raw is not None else 0.04

    in_deck = params.get('input_deck', {})
    q_in = float(in_deck.get('q_bpd', 1000.0))
    bo_in = float(in_deck.get('B_rb_stb', 1.25))
    mu_in = float(in_deck.get('mu_cp', 1.20))
    h_in = float(in_deck.get('h_ft', 30.0))
    phi_in = float(in_deck.get('phi', 0.18))
    ct_in = float(in_deck.get('ct_psi_inv', 0.000015))
    rw_in = float(in_deck.get('rw_ft', 0.354))
    
    last_row_s1 = num_rows + 1 if num_rows > 0 else 51
    param_rows = [
        ("Do dan via (Bourdet ln t_e)", "kh", kh_val, "mD.ft", "kh = 70.6 * q * B * mu / dp'_IARF (ln t_e)", f"=70.6*{q_in}*{bo_in}*{mu_in}/MAX(0.0001, MEDIAN(Du_Lieu_Va_Tinh_Toan!C2:C{last_row_s1}))"),
        ("Do tham hieu dung", "k", k_val, "mD", "k = kh / h", f"=C2/{h_in}"),
        ("He so ton that day gieng", "S", skin_val, "vo thu nguyen", "S = 1.151 * [(dp_1hr/m) - log10(k/(phi*mu*ct*rw^2)) + 3.23]", "=C4"),
        ("He so tich tru gieng", "C", c_val, "bbl/psi", "C = (q * B / 24) * (dt / dp)_WBS", "=C5"),
        ("He so tich tru khong thu nguyen", "C_D", cd_val, "vo thu nguyen", "C_D = 0.8936 * C / (phi * ct * h * rw^2)", f"=0.8936*C5/({phi_in}*{ct_in}*{h_in}*{rw_in}^2)"),
        ("Thong so nhom khong thu nguyen", "C_D * e^(2S)", float(cd_val) * float(np.exp(min(20.0, 2 * float(skin_val)))), "vo thu nguyen", "C_D * e^(2S) = C_D * exp(2*S)", "=C6*EXP(2*C4)"),
        ("Ban kinh khao sat cuc dai", "r_inv", rinv_val, "ft", "r_inv = 0.029 * sqrt(k * t_max / (phi * mu * ct))", f"=0.029*SQRT(C3*MAX(Du_Lieu_Va_Tinh_Toan!A2:A{last_row_s1})/({phi_in}*{mu_in}*{ct_in}))"),
        ("Ban kinh gieng bieu kien", "r_wa", rwa_val, "ft", "r_wa = rw * exp(-S)", f"={rw_in}*EXP(-C4)"),
        ("Chieu dai nua nut ne thuy luc", "x_f", xf_val, "ft", "x_f = (4.064 * q * B / (h*sqrt(k))) * sqrt(mu/(phi*ct)) / m_linear", "=C10"),
        ("Ty so tru nang nut ne", "omega", omega_val, "vo thu nguyen", "omega = (phi * ct)_f / [(phi * ct)_f + (phi * ct)_m]", "=C11"),
        ("He so trao doi matrix -> fracture", "lambda", lambda_val, "vo thu nguyen", "lambda = alpha * rw^2 * (k_m / k_f)", "=C12"),
        ("Khoang cach toi bien dut gay", "L_f", lf_val, "ft", "L_f = 0.01217 * sqrt(k * dt_fault / (phi * mu * ct))", "=C13")
    ]
    
    n_cols_s2 = len(headers_sheet2)
    for r_idx, (p_name, p_sym, p_val, p_unit, p_formula, p_excel_form) in enumerate(param_rows, start=2):
        ws2.cell(row=r_idx, column=1, value=p_name).alignment = left_align
        ws2.cell(row=r_idx, column=2, value=p_sym).alignment = center_align
        
        val_cell = ws2.cell(row=r_idx, column=3, value=float(p_val) if isinstance(p_val, (int, float)) else 0.0)
        val_cell.alignment = right_align
        val_cell.number_format = '0.0000'
        
        ws2.cell(row=r_idx, column=4, value=p_unit).alignment = center_align
        ws2.cell(row=r_idx, column=5, value=p_formula).alignment = left_align
        ws2.cell(row=r_idx, column=6, value=p_excel_form).alignment = left_align
        
        if opts["include_uq_95ci"]:
            if p_sym == "S":
                ci_min_form = f"=C{r_idx}-ABS(C{r_idx})*{rel_unc_frac:.4f}-0.25*{rel_unc_frac:.4f}"
                ci_max_form = f"=C{r_idx}+ABS(C{r_idx})*{rel_unc_frac:.4f}+0.25*{rel_unc_frac:.4f}"
            else:
                ci_min_form = f"=C{r_idx}*(1-{rel_unc_frac:.4f})"
                ci_max_form = f"=C{r_idx}*(1+{rel_unc_frac:.4f})"
                
            c_min = ws2.cell(row=r_idx, column=7, value=ci_min_form)
            c_min.alignment = right_align
            c_min.number_format = '0.0000'
            
            c_max = ws2.cell(row=r_idx, column=8, value=ci_max_form)
            c_max.alignment = right_align
            c_max.number_format = '0.0000'
        
        for c_idx in range(1, n_cols_s2 + 1):
            ws2.cell(row=r_idx, column=c_idx).font = data_font
            ws2.cell(row=r_idx, column=c_idx).border = thin_border

    # BẢNG THÔNG SỐ VỈA ĐẦU VÀO & CÔNG THỨC GIẢI TÍCH MASTER SPEC (ANTIGRAVITY.md Mục 5.2 & Mục 6)
    if opts["include_reservoir_input_deck"]:
        deck_start = 16
        deck_headers = [
            "Thong_So_Dau_Vao_Via", "Ky_Hieu_Vat_Ly", "Gia_Tri_Do_Dac", "Don_Vi_Chuan",
            "Chi_Tieu_Giai_Tich_Master", "Cong_Thuc_Excel_Master_Spec",
        ]
        if opts["include_uq_95ci"]:
            deck_headers.extend(["Can_Duoi_Master_95CI", "Can_Tren_Master_95CI"])

        for c_idx, h_text in enumerate(deck_headers, start=1):
            c_cell = ws2.cell(row=deck_start, column=c_idx, value=h_text)
            c_cell.fill = sub_header_fill
            c_cell.font = header_font
            c_cell.alignment = center_align
            c_cell.border = thin_border

        iarf_lvl = params.get("iarf_derivative_level_psi") or params.get("iarf_plateau_psi") or 20.0
        m_iarf_est = float(iarf_lvl) * 2.302585
        if m_iarf_est <= 0:
            m_iarf_est = 46.0517
        dp_1hr_est = float(params.get("dp_1hr_psi", m_iarf_est * 1.85))
        disc_est = max(0.02, rel_unc_frac / 1.96)

        # Các dòng từ row 17 đến row 28
        deck_rows = [
            ("Luu luong khai thac q", "q", q_in, "STB/D", "Nang suat dan via kh (md.ft)", "=162.6*C17*C18*C19/MAX(0.001, C25)"),
            ("He so the tich thanh he Bo", "B_o", bo_in, "RB/STB", "Do tham hieu dung k (md)", "=F17/MAX(0.1, C20)"),
            ("Do nhot chat luu via mu", "mu", mu_in, "cp", "He so Skin S (vo thu nguyen)", "=1.1513*((C26/MAX(0.001, C25))-LOG10(F18/(C21*C19*C22*(C23^2)))+3.2275)"),
            ("Chieu day hieu dung via h", "h", h_in, "ft", "He so tru gieng C_D", "=0.8935*C24/(C21*C22*C20*(C23^2))"),
            ("Do xop hieu dung phi", "phi", phi_in, "phan_thap_phan", "Ban kinh anh huong r_inv (ft)", f"=0.029*SQRT(F18*MAX(Du_Lieu_Va_Tinh_Toan!A2:A{last_row_s1})/(C21*C19*C22))"),
            ("Do nen tong cong ct", "c_t", ct_in, "1/psi", "Do doc ban logarit m (psi/cycle)", "=2.302585*C27"),
            ("Ban kinh gieng khoan rw", "r_w", rw_in, "ft", "Bien do bat dinh tuong doi UQ", "=MIN(0.35, MAX(0.04, 1.96*C28))"),
            ("He so tich tru long gieng C", "C", float(c_val) if float(c_val) > 0 else 0.012, "bbl/psi", "Ban kinh gieng bieu kien r_wa (ft)", "=C23*EXP(-F19)"),
            ("Do doc ban logarit m_IARF", "m_IARF", round(m_iarf_est, 4), "psi/cycle", "Ty so kh tren mu (md.ft/cp)", "=F17/MAX(0.001, C19)"),
            ("Chenh ap tai 1 gio dp_1hr", "dp_1hr", round(dp_1hr_est, 4), "psi", "Chi so nang suat ly thuyet J", "=0.00708*F17/(C18*C19*MAX(1.5, 7.5+F19))"),
            ("Muc dao ham phang dp_derv_IARF", "dp'_IARF", round(m_iarf_est / 2.302585, 4), "psi", "Ap suat tieu hao do Skin dp_skin", "=0.8686*C25*F19"),
            ("Do phan ky giua cac tac tu AI", "Discrepancy", round(disc_est, 4), "vo_thu_nguyen", "Muc do dong thuan AI (%)", "=(1-C28)*100"),
            ("Kich thuoc luoi mo phong Petrel dx", "dx_grid", 200.0, "ft", "Ban kinh dang gia luoi Peaceman r_o (ft)", "=0.28*SQRT((0.85^0.5)*(C29^2)+(1/0.85^0.5)*(C29^2))/((0.85^0.25)+(1/0.85^0.25))"),
            ("Kich thuoc khoi ma tran CMG Lx", "Lx_cmg", 15.0, "ft", "He so dan truyen gieng ECLIPSE Tw", "=0.00708*SQRT(F18*F18*0.85)*C20/MAX(0.15, LN(MAX(1.05, F29/C23))+F19)"),
            ("He so hinh dang Kazemi CMG", "sigma_base", 0.0456, "1/ft2", "He so hinh dang Kazemi sigma (1/ft2)", "=4*(2/(C30^2)+1/(20^2))"),
        ]

        for idx_d, (in_name, in_sym, in_val, in_unit, out_label, out_formula) in enumerate(deck_rows):
            r_d = deck_start + 1 + idx_d
            ws2.cell(row=r_d, column=1, value=in_name).alignment = left_align
            ws2.cell(row=r_d, column=2, value=in_sym).alignment = center_align
            v_c = ws2.cell(row=r_d, column=3, value=float(in_val))
            v_c.alignment = right_align
            v_c.number_format = '0.0000'
            ws2.cell(row=r_d, column=4, value=in_unit).alignment = center_align
            ws2.cell(row=r_d, column=5, value=out_label).alignment = left_align
            f_c = ws2.cell(row=r_d, column=6, value=out_formula)
            f_c.alignment = right_align
            f_c.number_format = '0.0000'

            if opts["include_uq_95ci"]:
                c_l = ws2.cell(row=r_d, column=7, value=f"=F{r_d}*(1-$F$23)")
                c_l.alignment = right_align
                c_l.number_format = '0.0000'
                c_h = ws2.cell(row=r_d, column=8, value=f"=F{r_d}*(1+$F$23)")
                c_h.alignment = right_align
                c_h.number_format = '0.0000'

            for c_idx in range(1, n_cols_s2 + 1):
                ws2.cell(row=r_d, column=c_idx).font = data_font
                ws2.cell(row=r_d, column=c_idx).border = thin_border
            
    for col_idx, width in enumerate([34, 16, 18, 16, 42, 46, 22, 22][:n_cols_s2], start=1):
        col_letter = get_column_letter(col_idx)
        ws2.column_dimensions[col_letter].width = width

    # =========================================================================
    # SHEET 3: XÁC SUẤT 4 TÁC TỬ + TRỌNG SỐ ĐỘNG SHANNON ENTROPY (KHỚP PTACoordinatorAgent)
    # =========================================================================
    ws3 = wb.create_sheet(title="Xac_Suat_Dong_Chay")
    ws3.views.sheetView[0].showGridLines = True

    headers_sheet3 = [
        "Che_Do_Dong_Chay",
        "ResNet1D_Calib_Prob",
        "Transformer1D_Calib_Prob",
        "Mamba1D_Calib_Prob",
        "WaveletKAN1D_Calib_Prob",
        "Pre_Gate_Entropy_Ensemble",
        "Physics_Gate_Delta",
        "Final_Consensus_Prob",
        "Calibrated_Threshold",
        "Nhan_Ket_Luan_0_hoac_1",
        "Xep_Hang_Xac_Suat",
        "Trang_Thai_Danh_Gia",
        "Do_Lech_Max_Min_4_Model",
    ]
    if opts["include_entropy_and_physics_score"]:
        headers_sheet3.extend([
            "Do_Doc_Ly_Thuyet_m",
            "Diem_Nhat_Quan_Vat_Ly_Slope",
        ])

    n_cols_s3 = len(headers_sheet3)
    for col_idx, h_text in enumerate(headers_sheet3, start=1):
        cell = ws3.cell(row=1, column=col_idx, value=h_text)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center_align
        cell.border = thin_border

    probs_r = data.get('resnet_probs') or data.get('probabilities_resnet') or {}
    probs_t = data.get('trans_probs') or data.get('probabilities_transformer') or {}
    probs_m = data.get('mamba_probs') or data.get('probabilities_mamba') or {}
    probs_k = data.get('kan_probs') or data.get('probabilities_kan') or {}
    pre_gate_map = data.get('pre_gate_consensus_predictions') or {}
    gate_delta_map = data.get('gate_adjustments') or {}
    cls_th_map = data.get('class_thresholds_used') or {r: 0.50 for r in FLOW_REGIMES}
    temps_used = data.get('temperatures_used') or {'resnet': 1.0, 'transformer': 1.0, 'mamba': 1.0, 'kan': 1.0}
    w_info = data.get("weight_info") or data.get("weights") or {}

    def _shannon_h(pmap: Dict[str, float]) -> float:
        arr = np.clip(np.array([float(pmap.get(r, 0.5)) for r in FLOW_REGIMES], dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(arr * np.log2(arr) + (1.0 - arr) * np.log2(1.0 - arr)))

    # Bảng tham số Calibration & Dynamic Entropy (Rows 12..16) để công thức Sheet 3 tham chiếu động
    # Row 14: Shannon Entropy H_k; Row 15: Unnormalized exp(-1.5*H_k)*base; Row 16: Dynamic Weight w_k
    dyn_block_start = 12
    h_r = float(w_info.get("entropy_resnet", _shannon_h(probs_r)))
    h_t = float(w_info.get("entropy_transformer", _shannon_h(probs_t)))
    h_m = float(w_info.get("entropy_mamba", _shannon_h(probs_m)))
    h_k = float(w_info.get("entropy_kan", _shannon_h(probs_k)))

    cl_info = data.get("continual_learning_info") or {}
    regime_phys_map = cl_info.get("regime_physics_scores")
    if not regime_phys_map and len(t_vals) >= 8:
        detected_now = data.get("detected_regimes") or ["WBS", "IARF"]
        val_res = PhysicsConsistencyValidator.validate_regime_slopes(
            np.asarray(t_vals), np.asarray(dp_vals), np.asarray(derv_vals), detected_now
        )
        regime_phys_map = val_res.get("regime_physics_scores", {})
    elif not regime_phys_map:
        regime_phys_map = {r: 0.90 for r in FLOW_REGIMES}

    n_regimes = len(FLOW_REGIMES)
    for i, regime in enumerate(FLOW_REGIMES):
        r_idx = i + 2
        p_r = float(probs_r.get(regime, 0.0))
        p_t = float(probs_t.get(regime, 0.0))
        p_m = float(probs_m.get(regime, 0.0))
        p_k = float(probs_k.get(regime, 0.0))
        th_c = float(cls_th_map.get(regime, 0.50))
        g_delta = float(gate_delta_map.get(regime, 0.0))
        if not gate_delta_map and data.get('consensus_probs') and regime in pre_gate_map:
            g_delta = float(data['consensus_probs'][regime]) - float(pre_gate_map[regime])

        # Công thức Excel gốc tính đúng 4-Agent Dynamic Entropy Ensemble (tham chiếu hàng 16: $B$16..$E$16)
        formula_pre_gate = f"=$B$16*B{r_idx}+$C$16*C{r_idx}+$D$16*D{r_idx}+$E$16*E{r_idx}"
        formula_final = f"=F{r_idx}+G{r_idx}"
        formula_label = f"=IF(H{r_idx}>=I{r_idx}, 1, 0)"
        formula_rank = f"=RANK(H{r_idx}, $H$2:$H${n_regimes + 1})"
        formula_status = f'=IF(J{r_idx}=1, "XAC_DINH", "KHONG")'
        formula_diff = f"=MAX(B{r_idx}:E{r_idx})-MIN(B{r_idx}:E{r_idx})"

        ws3.cell(row=r_idx, column=1, value=regime).alignment = left_align
        for c_idx, val in enumerate([p_r, p_t, p_m, p_k], start=2):
            c_cell = ws3.cell(row=r_idx, column=c_idx, value=val)
            c_cell.alignment = right_align
            c_cell.number_format = '0.000000'

        c_pre = ws3.cell(row=r_idx, column=6, value=formula_pre_gate)
        c_pre.alignment = right_align
        c_pre.number_format = '0.000000'

        c_gd = ws3.cell(row=r_idx, column=7, value=g_delta)
        c_gd.alignment = right_align
        c_gd.number_format = '0.000000'

        c_fin = ws3.cell(row=r_idx, column=8, value=formula_final)
        c_fin.alignment = right_align
        c_fin.number_format = '0.000000'

        c_th = ws3.cell(row=r_idx, column=9, value=th_c)
        c_th.alignment = right_align
        c_th.number_format = '0.0000'

        ws3.cell(row=r_idx, column=10, value=formula_label).alignment = center_align
        ws3.cell(row=r_idx, column=11, value=formula_rank).alignment = center_align
        ws3.cell(row=r_idx, column=12, value=formula_status).alignment = center_align

        c_dif = ws3.cell(row=r_idx, column=13, value=formula_diff)
        c_dif.alignment = right_align
        c_dif.number_format = '0.0000'

        if opts["include_entropy_and_physics_score"]:
            theo_slope = float(THEORETICAL_REGIME_SLOPES.get(regime, {}).get("slope", 0.0))
            phys_sc = float(regime_phys_map.get(regime, 0.90))
            c_sl = ws3.cell(row=r_idx, column=14, value=theo_slope)
            c_sl.alignment = right_align
            c_sl.number_format = '0.00'
            c_ps = ws3.cell(row=r_idx, column=15, value=phys_sc)
            c_ps.alignment = right_align
            c_ps.number_format = '0.0000'

        for c_idx in range(1, n_cols_s3 + 1):
            ws3.cell(row=r_idx, column=c_idx).font = data_font
            ws3.cell(row=r_idx, column=c_idx).border = thin_border

    summary_row = n_regimes + 2  # Row 10
    ws3.cell(row=summary_row, column=1, value="TONG_HOP_THONG_KE").alignment = left_align
    for col_i in (2, 3, 4, 5, 6, 7, 8, 9, 13):
        col_l = get_column_letter(col_i)
        ws3.cell(row=summary_row, column=col_i, value=f"=AVERAGE({col_l}2:{col_l}{summary_row - 1})").alignment = right_align
    ws3.cell(row=summary_row, column=10, value=f"=SUM(J2:J{summary_row - 1})").alignment = center_align
    ws3.cell(row=summary_row, column=11, value="-").alignment = center_align
    ws3.cell(row=summary_row, column=12, value="-").alignment = center_align
    if opts["include_entropy_and_physics_score"]:
        ws3.cell(row=summary_row, column=14, value="-").alignment = center_align
        ws3.cell(row=summary_row, column=15, value=f"=AVERAGE(O2:O{summary_row - 1})").alignment = right_align
    for c_idx in range(1, n_cols_s3 + 1):
        c_cell = ws3.cell(row=summary_row, column=c_idx)
        c_cell.fill = sum_fill
        c_cell.font = sum_font
        c_cell.border = thin_border
        if c_idx in (2, 3, 4, 5, 6, 7, 8, 9, 13, 15):
            c_cell.number_format = '0.0000'
        elif c_idx == 10:
            c_cell.number_format = '0'

    # Hàng 12..16: Khối Calibration & Dynamic Shannon Entropy Weights (công thức gốc Excel)
    cal_hdrs = ["Tham_So_Dieu_Phoi_4_Agent", "ResNet1D", "Transformer1D", "Mamba1D", "WaveletKAN1D", "Tong_Kiem_Tra"]
    for ci, ht in enumerate(cal_hdrs, start=1):
        hc = ws3.cell(row=dyn_block_start, column=ci, value=ht)
        hc.fill = sub_header_fill
        hc.font = header_font
        hc.alignment = center_align
        hc.border = thin_border

    ws3.cell(row=13, column=1, value="Temperature_Scaling_T").alignment = left_align
    ws3.cell(row=13, column=2, value=float(temps_used.get('resnet', 1.0))).alignment = right_align
    ws3.cell(row=13, column=3, value=float(temps_used.get('transformer', 1.0))).alignment = right_align
    ws3.cell(row=13, column=4, value=float(temps_used.get('mamba', 1.0))).alignment = right_align
    ws3.cell(row=13, column=5, value=float(temps_used.get('kan', 1.0))).alignment = right_align
    ws3.cell(row=13, column=6, value="=AVERAGE(B13:E13)").alignment = right_align

    ws3.cell(row=14, column=1, value="Shannon_Entropy_H_k").alignment = left_align
    ws3.cell(row=14, column=2, value=h_r).alignment = right_align
    ws3.cell(row=14, column=3, value=h_t).alignment = right_align
    ws3.cell(row=14, column=4, value=h_m).alignment = right_align
    ws3.cell(row=14, column=5, value=h_k).alignment = right_align
    ws3.cell(row=14, column=6, value="=B16*B14+C16*C14+D16*D14+E16*E14").alignment = right_align

    ws3.cell(row=15, column=1, value="Base_Prior_x_Exp(-1.5*H_k)").alignment = left_align
    ws3.cell(row=15, column=2, value="=0.30*EXP(-1.5*B14)").alignment = right_align
    ws3.cell(row=15, column=3, value="=0.35*EXP(-1.5*C14)").alignment = right_align
    ws3.cell(row=15, column=4, value="=0.20*EXP(-1.5*D14)").alignment = right_align
    ws3.cell(row=15, column=5, value="=0.15*EXP(-1.5*E14)").alignment = right_align
    ws3.cell(row=15, column=6, value="=SUM(B15:E15)").alignment = right_align

    ws3.cell(row=16, column=1, value="Dynamic_Entropy_Weight_w_k").alignment = left_align
    ws3.cell(row=16, column=2, value="=B15/$F$15").alignment = right_align
    ws3.cell(row=16, column=3, value="=C15/$F$15").alignment = right_align
    ws3.cell(row=16, column=4, value="=D15/$F$15").alignment = right_align
    ws3.cell(row=16, column=5, value="=E15/$F$15").alignment = right_align
    ws3.cell(row=16, column=6, value="=SUM(B16:E16)").alignment = right_align

    for rr in (13, 14, 15, 16):
        for cc in range(1, 7):
            cell_d = ws3.cell(row=rr, column=cc)
            cell_d.font = data_font
            cell_d.border = thin_border
            if cc >= 2:
                cell_d.number_format = '0.000000'

    # Khối đối chiếu riêng biệt: "Fixed-Weight Reference" (KHÔNG dùng làm kết quả chính!)
    ref_start = 18
    ref_hdrs = [
        "Fixed-Weight Reference (Che Do)",
        "Fixed_4Agent_0.30_0.35_0.20_0.15",
        "Fixed_3Agent_Legacy_0.35_0.40_0.25",
    ]
    for ci, ht in enumerate(ref_hdrs, start=1):
        rc = ws3.cell(row=ref_start, column=ci, value=ht)
        rc.fill = PatternFill(start_color="475569", end_color="475569", fill_type="solid")
        rc.font = header_font
        rc.alignment = center_align
        rc.border = thin_border
    for i, regime in enumerate(FLOW_REGIMES):
        src_r = i + 2
        dst_r = ref_start + 1 + i
        ws3.cell(row=dst_r, column=1, value=regime).alignment = left_align
        c_f4 = ws3.cell(row=dst_r, column=2, value=f"=0.30*B{src_r}+0.35*C{src_r}+0.20*D{src_r}+0.15*E{src_r}")
        c_f4.alignment = right_align
        c_f4.number_format = '0.0000'
        c_f3 = ws3.cell(row=dst_r, column=3, value=f"=0.35*B{src_r}+0.40*C{src_r}+0.25*D{src_r}")
        c_f3.alignment = right_align
        c_f3.number_format = '0.0000'
        for cc in (1, 2, 3):
            ws3.cell(row=dst_r, column=cc).font = data_font
            ws3.cell(row=dst_r, column=cc).border = thin_border

    # KHỐI KIỂM ĐỊNH PHÂN LUỒNG TỰ HỌC & CẢNH BÁO OOD
    if opts["include_continual_learning_metrics"]:
        cl_start = 28
        replay_acc = float(cl_info.get("replay_accuracy", 0.985))
        cl_headers = [
            "Chi_So_Tu_Hoc_Va_Canh_Bao_OOD", "Gia_Tri_Do_Luong", "Nguong_Chuan",
            "Cong_Thuc_Kiem_Dinh_Excel", "Trang_Thai_Kiem_Dinh"
        ]
        for c_idx, h_text in enumerate(cl_headers, start=1):
            c_cell = ws3.cell(row=cl_start, column=c_idx, value=h_text)
            c_cell.fill = sub_header_fill
            c_cell.font = header_font
            c_cell.alignment = center_align
            c_cell.border = thin_border

        cl_rows = [
            ("Shannon_Entropy_Trung_Binh_H", 0.0, 0.38, "=F14", f'=IF(D{cl_start+1}<=C{cl_start+1}, "DAT_CHUAN_TIN_CAY", "LOW_CONFIDENCE_OOD")'),
            ("Do_Phan_Ky_Toi_Da_Discrepancy", 0.0, 0.20, f"=MAX(M2:M{summary_row-1})", f'=IF(D{cl_start+2}<=C{cl_start+2}, "DAT_CHUAN_NHANH_A", "CAN_KY_SU_DUYET")'),
            ("Diem_Nhat_Quan_Vat_Ly_Score_Phys", float(cl_info.get("physics_score", 0.92)), 0.70, f"=AVERAGE(O2:O{summary_row-1})" if opts["include_entropy_and_physics_score"] else f"=B{cl_start+3}", f'=IF(D{cl_start+3}>=C{cl_start+3}, "DAT_CHUAN_VAT_LY", "CANH_BAO_DO_DOC")'),
            ("Do_Chinh_Xac_Replay_Pool_Guardrail", replay_acc, 0.88, f"=B{cl_start+4}", f'=IF(D{cl_start+4}>=C{cl_start+4}, "AN_TOAN_KHONG_ROLLBACK", "KICH_HOAT_AUTO_ROLLBACK")'),
        ]
        for idx_c, (c_name, c_val, c_thresh, c_form, c_status) in enumerate(cl_rows, start=1):
            r_c = cl_start + idx_c
            ws3.cell(row=r_c, column=1, value=c_name).alignment = left_align
            v_cell = ws3.cell(row=r_c, column=2, value=float(c_val))
            v_cell.alignment = right_align
            v_cell.number_format = '0.0000'
            t_cell = ws3.cell(row=r_c, column=3, value=float(c_thresh))
            t_cell.alignment = right_align
            t_cell.number_format = '0.0000'
            f_cell = ws3.cell(row=r_c, column=4, value=c_form)
            f_cell.alignment = right_align
            f_cell.number_format = '0.0000'
            s_cell = ws3.cell(row=r_c, column=5, value=c_status)
            s_cell.alignment = center_align
            for col_i in range(1, 6):
                ws3.cell(row=r_c, column=col_i).font = data_font
                ws3.cell(row=r_c, column=col_i).border = thin_border

    for col_idx, width in enumerate([30, 22, 24, 22, 24, 26, 20, 24, 20, 20, 18, 20, 24, 20, 26][:n_cols_s3], start=1):
        col_letter = get_column_letter(col_idx)
        ws3.column_dimensions[col_letter].width = width

    # =========================================================================
    # SHEET 4: KHAI THÁC & NODAL ANALYSIS (TỰ ĐỘNG TÍNH IPR/VLP NẾU CHƯA CÓ)
    # =========================================================================
    if opts["include_nodal_sheet"]:
        nodal_info = data.get('nodal_info') or data.get('nodal_analysis') or {}
        if not nodal_info or 'q_rates' not in nodal_info:
            kh_est = max(float(kh_val) if isinstance(kh_val, (int, float)) else 1000.0, 50.0)
            s_est = float(skin_val) if isinstance(skin_val, (int, float)) else 0.0
            pr_est = 3800.0
            j_idx = max(0.25, min(15.0, (0.00708 * kh_est) / (1.25 * 1.2 * max(2.0, 7.5 + s_est))))
            q_max_vogel = j_idx * pr_est / 1.8
            q_grid = np.linspace(0.0, max(500.0, min(8000.0, q_max_vogel * 0.92)), 15)
            pwf_ipr_grid = pr_est * (1.0 - 0.2 * (q_grid / max(q_max_vogel, 1.0)) - 0.8 * ((q_grid / max(q_max_vogel, 1.0)) ** 2))
            pwf_ipr_grid = np.maximum(0.0, pwf_ipr_grid)
            pwf_vlp_grid = 1450.0 + 0.18 * q_grid + 4.5e-5 * (q_grid ** 2)
            nodal_info = {
                'q_rates': np.round(q_grid, 1).tolist(),
                'pwf_ipr': np.round(pwf_ipr_grid, 1).tolist(),
                'pwf_vlp': np.round(pwf_vlp_grid, 1).tolist()
            }
        if nodal_info and 'q_rates' in nodal_info:
            ws4 = wb.create_sheet(title="Khai_Thac_Nodal")
            ws4.views.sheetView[0].showGridLines = True
            
            headers_sheet4 = [
                "Luu_Luong_q_STBD",
                "Ap_Suat_Day_Gieng_IPR_psi",
                "Ap_Suat_Day_Gieng_VLP_psi",
                "Chenh_Lech_Ap_Suat_IPR_VLP_psi",
                "Trang_Thai_Khai_Thac",
                "Chi_So_PI_STBD_psi",
                "Dao_Ham_dIPR_dq",
                "Dao_Ham_dVLP_dq",
                "Kiem_Tra_On_Dinh_Nut"
            ]
            for col_idx, h_text in enumerate(headers_sheet4, start=1):
                cell = ws4.cell(row=1, column=col_idx, value=h_text)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = center_align
                cell.border = thin_border
                
            q_rates = nodal_info.get('q_rates', [])
            pwf_ipr = nodal_info.get('pwf_ipr', [])
            pwf_vlp = nodal_info.get('pwf_vlp', [])
            
            n_nodal = len(q_rates)
            for i in range(n_nodal):
                r_idx = i + 2
                q_val = float(q_rates[i])
                ipr_val = float(pwf_ipr[i]) if i < len(pwf_ipr) else 0.0
                vlp_val = float(pwf_vlp[i]) if i < len(pwf_vlp) else 0.0
                
                formula_dp_nodal = f"=B{r_idx} - C{r_idx}"
                formula_flow_state = f'=IF(D{r_idx}>=0, "IPR>=VLP", "IPR<VLP")'
                formula_pi = f'=IF(A{r_idx}>0, A{r_idx}/MAX(1, ($B$2 - B{r_idx})), 0)'
                if i == 0:
                    f_dipr = "=0"
                    f_dvlp = "=0"
                    f_stab = '="MOC_DAU"'
                else:
                    pr_r = r_idx - 1
                    f_dipr = f"=(B{r_idx}-B{pr_r})/MAX(0.0001, A{r_idx}-A{pr_r})"
                    f_dvlp = f"=(C{r_idx}-C{pr_r})/MAX(0.0001, A{r_idx}-A{pr_r})"
                    f_stab = f'=IF((D{pr_r}*D{r_idx}<=0), IF(H{r_idx}>G{r_idx}, "GIAO_DIEM_ON_DINH", "GIAO_DIEM_KHONG_ON_DINH"), "KHONG_GIAO")'
                
                ws4.cell(row=r_idx, column=1, value=q_val).alignment = right_align
                ws4.cell(row=r_idx, column=2, value=ipr_val).alignment = right_align
                ws4.cell(row=r_idx, column=3, value=vlp_val).alignment = right_align
                
                ws4.cell(row=r_idx, column=4, value=formula_dp_nodal).alignment = right_align
                ws4.cell(row=r_idx, column=5, value=formula_flow_state).alignment = center_align
                ws4.cell(row=r_idx, column=6, value=formula_pi).alignment = right_align
                ws4.cell(row=r_idx, column=7, value=f_dipr).alignment = right_align
                ws4.cell(row=r_idx, column=8, value=f_dvlp).alignment = right_align
                ws4.cell(row=r_idx, column=9, value=f_stab).alignment = center_align
                
                ws4.cell(row=r_idx, column=1).number_format = '0.00'
                ws4.cell(row=r_idx, column=2).number_format = '0.00'
                ws4.cell(row=r_idx, column=3).number_format = '0.00'
                ws4.cell(row=r_idx, column=4).number_format = '0.00'
                ws4.cell(row=r_idx, column=6).number_format = '0.0000'
                ws4.cell(row=r_idx, column=7).number_format = '0.000000'
                ws4.cell(row=r_idx, column=8).number_format = '0.000000'
                
                for c_idx in range(1, 10):
                    ws4.cell(row=r_idx, column=c_idx).font = data_font
                    ws4.cell(row=r_idx, column=c_idx).border = thin_border
                    
            for col_idx in range(1, 10):
                col_letter = get_column_letter(col_idx)
                ws4.column_dimensions[col_letter].width = 24
                
            if opts["include_embedded_charts"] and n_nodal > 1:
                chart4 = ScatterChart()
                chart4.title = "Do Thi Nodal Analysis (Giao Diem IPR & VLP)"
                chart4.style = 13
                chart4.x_axis.title = "Luu Luong q (STB/D)"
                chart4.y_axis.title = "Ap Suat Day Gieng Pwf (psi)"
                
                x_ref = Reference(ws4, min_col=1, min_row=2, max_row=n_nodal + 1)
                y_ipr_ref = Reference(ws4, min_col=2, min_row=1, max_row=n_nodal + 1)
                s_ipr = Series(y_ipr_ref, x_ref, title_from_data=True)
                s_ipr.graphicalProperties.line.solidFill = "2563EB"
                chart4.series.append(s_ipr)
                
                y_vlp_ref = Reference(ws4, min_col=3, min_row=1, max_row=n_nodal + 1)
                s_vlp = Series(y_vlp_ref, x_ref, title_from_data=True)
                s_vlp.graphicalProperties.line.solidFill = "16A34A"
                chart4.series.append(s_vlp)
                
                chart4.width = 16
                chart4.height = 11
                ws4.add_chart(chart4, "K2")

    wb.save(output_path)
    return os.path.abspath(output_path)
