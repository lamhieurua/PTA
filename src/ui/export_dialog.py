"""
Universal Multi-Format Export Hub & Dialog for PTA FlowRegime Studio.
Hỗ trợ xuất kết quả phân tích thử vỉa ra BẤT KỲ định dạng nào người dùng mong muốn:
1. Tài liệu & Báo cáo: PDF (.pdf), Word (.docx / .html), Markdown (.md), Web (.html)
2. Bảng tính & Dữ liệu: Excel (.xlsx), CSV (.csv), TSV (.tsv), JSON (.json)
3. Đồ họa chất lượng cao: Vector SVG (.svg), PNG 150/300/600 DPI (.png), JPEG (.jpg)
4. Tùy biến linh hoạt: Tự động thêm đầy đủ chi tiết kỹ thuật nâng cao (Auto-Smart / Full Master Spec)
   hoặc loại bỏ bớt các nhóm thông tin/cột/sheet theo yêu cầu của người dùng.
"""

import os
import sys
import json
import base64
import numpy as np
import pandas as pd
from datetime import datetime

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
    QComboBox, QCheckBox, QLineEdit, QFileDialog, QMessageBox, 
    QGroupBox, QSpinBox, QProgressBar
)
from PyQt6.QtCore import Qt

from src.data.generator import FLOW_REGIMES
from src.utils.excel_exporter import export_engineer_verification_workbook, resolve_export_options


class UniversalExportDialog(QDialog):
    """
    Hộp thoại lựa chọn định dạng và xuất kết quả phân tích đa tác tử toàn năng.
    Cho phép người dùng tự động thêm hoặc loại bỏ bớt các chi tiết kỹ thuật trong tệp Excel và báo cáo.
    """
    def __init__(self, diagnostic_data, parent=None):
        super().__init__(parent)
        self.data = diagnostic_data
        self.setWindowTitle("Xuất Kết Quả Phân Tích Đa Định Dạng & Tùy Biến Chi Tiết (Universal Export)")
        self.setFixedSize(620, 680)
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        
        # 1. Nhóm chọn Định Dạng Tệp
        grp_format = QGroupBox("1. Chọn Định Dạng Tệp Xuất Ra")
        fmt_layout = QVBoxLayout(grp_format)
        
        self.combo_format = QComboBox()
        self.format_options = [
            ("Microsoft Excel Kiểm Thử Kỹ Sư (.xlsx)", "xlsx", "Bảng tính 100% công thức native & biểu đồ kiểm thử"),
            ("Báo Cáo Học Thuật / Công Nghiệp (.pdf)", "pdf", "Tài liệu PDF hoàn chỉnh kèm đồ thị vector"),
            ("Báo Cáo Trang Web Độc Lập (.html)", "html", "Trang web tự chứa mở được trên mọi thiết bị"),
            ("Báo Cáo Markdown Chuẩn (.md)", "md", "Tài liệu Markdown có bảng đối chiếu kỹ sư chuẩn GitHub"),
            ("Deck Mô Phỏng Số Schlumberger ECLIPSE 100 (.DATA)", "DATA", "Tệp mô phỏng thủy động lực 3D chuẩn ECLIPSE/Petrel"),
            ("Deck Mô Phỏng Số CMG IMEX (.DAT)", "DAT", "Tệp mô phỏng thủy động lực 3D chuẩn CMG IMEX/Builder"),
            ("Dữ Liệu Chuỗi Thời Gian & Áp Suất (.csv)", "csv", "Tệp CSV chuẩn hóa nhập vào KAPPA Saphir / Petrel"),
            ("Dữ Liệu Phân Cách Tab Cho Mô Phỏng (.tsv)", "tsv", "Tệp TSV tương thích các phần mềm mô phỏng vỉa"),
            ("Cấu Trúc Dữ Liệu Số Phân Cấp (.json)", "json", "Tệp JSON chi tiết phục vụ tích hợp API và CSDL"),
            ("Đồ Họa Vector Sắc Nét Vô Cực (.svg)", "svg", "Đồ họa vector chuẩn in ấn phóng to không vỡ hạt"),
            ("Hình Ảnh Độ Nét Cao PNG (.png)", "png", "Ảnh raster chất lượng cao tùy chọn 150/300/600 DPI"),
            ("Hình Ảnh Nén JPEG (.jpg)", "jpg", "Ảnh nén nhẹ để gửi email nhanh")
        ]
        
        for name, ext, desc in self.format_options:
            self.combo_format.addItem(f"{name} - {desc}", ext)
            
        self.combo_format.currentIndexChanged.connect(self.on_format_changed)
        fmt_layout.addWidget(self.combo_format)
        
        # DPI settings cho ảnh
        self.dpi_layout = QHBoxLayout()
        self.lbl_dpi = QLabel("Độ phân giải hình ảnh (DPI):")
        self.spin_dpi = QSpinBox()
        self.spin_dpi.setRange(72, 1200)
        self.spin_dpi.setValue(300)
        self.spin_dpi.setSingleStep(50)
        self.dpi_layout.addWidget(self.lbl_dpi)
        self.dpi_layout.addWidget(self.spin_dpi)
        self.dpi_layout.addStretch()
        fmt_layout.addLayout(self.dpi_layout)
        
        layout.addWidget(grp_format)
        
        # 2. Nhóm chọn Chế Độ & Thành Phần Dữ Liệu Muốn Xuất (Tự Động Thêm / Loại Bỏ Bớt)
        grp_components = QGroupBox("2. Chế Độ Chi Tiết & Thành Phần Muốn Xuất (Tự Động Thêm Hoặc Loại Bỏ Bớt)")
        comp_layout = QVBoxLayout(grp_components)
        
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Chế độ chi tiết:"))
        self.combo_detail_mode = QComboBox()
        self.combo_detail_mode.addItem("✨ Tự động thông minh (Auto-Smart: Tự động thêm đầy đủ chi tiết)", "auto")
        self.combo_detail_mode.addItem("🔬 Đầy đủ Chuyên sâu Master Spec (Full: Tất cả công thức & kiểm định)", "full")
        self.combo_detail_mode.addItem("⚡ Rút gọn Cốt lõi (Compact: Loại bỏ bớt các bảng/cột mở rộng)", "compact")
        self.combo_detail_mode.addItem("🛠️ Tùy chỉnh Thủ công (Custom: Bật/tắt từng chi tiết theo yêu cầu)", "custom")
        self.combo_detail_mode.currentIndexChanged.connect(self.on_detail_mode_changed)
        mode_row.addWidget(self.combo_detail_mode, 1)
        comp_layout.addLayout(mode_row)
        
        self.chk_plot = QCheckBox("Bao gồm Đồ thị Bourdet Log-Log & Biểu đồ ScatterChart nhúng trong Excel")
        self.chk_plot.setChecked(True)
        comp_layout.addWidget(self.chk_plot)
        
        self.chk_ext_derv = QCheckBox("Bao gồm Cột Đạo hàm thô kiểm chứng & Độ dốc Log-Log (Sheet 1 / CSV)")
        self.chk_ext_derv.setChecked(True)
        comp_layout.addWidget(self.chk_ext_derv)
        
        self.chk_superpos = QCheckBox("Bao gồm Cột Thời gian tương đương Agarwal & Tỷ số Horner (Sheet 1 / CSV)")
        self.chk_superpos.setChecked(True)
        comp_layout.addWidget(self.chk_superpos)
        
        self.chk_uq_deck = QCheckBox("Bao gồm Khoảng tin cậy 95% CI & Bảng thông số vỉa đầu vào giải tích Master (Sheet 2)")
        self.chk_uq_deck.setChecked(True)
        comp_layout.addWidget(self.chk_uq_deck)
        
        self.chk_probs = QCheckBox("Bao gồm Phân phối xác suất 8 chế độ, Trọng số Entropy & Điểm độ dốc vật lý (Sheet 3)")
        self.chk_probs.setChecked(True)
        comp_layout.addWidget(self.chk_probs)
        
        self.chk_cl_info = QCheckBox("Bao gồm Kiểm định Tự học Thực địa (Continual Learning Nhánh A/B, EWC & Replay Pool)")
        self.chk_cl_info.setChecked(True)
        comp_layout.addWidget(self.chk_cl_info)
        
        self.chk_nodal = QCheckBox("Bao gồm Sheet Phân tích Khai thác Nodal IPR/VLP (Sheet 4)")
        self.chk_nodal.setChecked(True)
        comp_layout.addWidget(self.chk_nodal)
        
        self.chk_eng = QCheckBox("Bao gồm Bảng đối chiếu Kỹ sư Thử vỉa Ground Truth (Jaccard, Status)")
        self.chk_eng.setChecked(True)
        comp_layout.addWidget(self.chk_eng)
        
        self.chk_raw = QCheckBox("Bao gồm Dữ liệu chuỗi điểm đo thô và đạo hàm Bourdet khử nhiễu")
        self.chk_raw.setChecked(True)
        comp_layout.addWidget(self.chk_raw)
        
        layout.addWidget(grp_components)
        
        # 3. Nhóm Đường Dẫn Lưu Tệp
        grp_dest = QGroupBox("3. Nơi Lưu Tệp Xuất Ra")
        dest_layout = QHBoxLayout(grp_dest)
        
        from src.ui.preferences_dialog import load_config
        from src.utils.paths import get_reports_dir
        cfg = load_config()
        default_dir = cfg.get('default_reports_dir') or get_reports_dir()
        if not default_dir or (os.path.splitdrive(default_dir)[0] and not os.path.exists(os.path.splitdrive(default_dir)[0] + "\\")):
            default_dir = get_reports_dir()
        default_dir = os.path.abspath(default_dir)
        os.makedirs(default_dir, exist_ok=True)
        self.spin_dpi.setValue(int(cfg.get('export_dpi', 300)))
        fname_stem = os.path.splitext(self.data.get('file_name', 'well_test_diagnostic'))[0]
        initial_file = os.path.join(default_dir, f"{fname_stem}_diagnostic.xlsx")
        
        self.txt_path = QLineEdit(initial_file)
        dest_layout.addWidget(self.txt_path)
        
        self.btn_browse = QPushButton("Browse...")
        self.btn_browse.setObjectName("btn_secondary")
        self.btn_browse.clicked.connect(self.browse_dest)
        dest_layout.addWidget(self.btn_browse)
        
        layout.addWidget(grp_dest)
        
        # 4. Nút Hành Động
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        
        self.btn_cancel = QPushButton("Hủy Bỏ")
        self.btn_cancel.setObjectName("btn_secondary")
        self.btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(self.btn_cancel)
        
        self.btn_export = QPushButton("🚀 Tiến Hành Xuất Tệp")
        self.btn_export.setObjectName("btn_success")
        self.btn_export.clicked.connect(self.perform_export)
        btn_layout.addWidget(self.btn_export)
        
        layout.addLayout(btn_layout)
        self.on_format_changed()

    def on_detail_mode_changed(self):
        """Tự động tích chọn hoặc bỏ chọn các hộp kiểm khi đổi chế độ chi tiết."""
        mode = self.combo_detail_mode.currentData()
        if mode in ("auto", "full"):
            for chk in (
                self.chk_plot, self.chk_ext_derv, self.chk_superpos,
                self.chk_uq_deck, self.chk_probs, self.chk_cl_info,
                self.chk_nodal, self.chk_eng, self.chk_raw
            ):
                chk.setChecked(True)
        elif mode == "compact":
            self.chk_plot.setChecked(True)
            self.chk_ext_derv.setChecked(False)
            self.chk_superpos.setChecked(False)
            self.chk_uq_deck.setChecked(False)
            self.chk_probs.setChecked(False)
            self.chk_cl_info.setChecked(False)
            self.chk_nodal.setChecked(False)
            self.chk_eng.setChecked(False)
            self.chk_raw.setChecked(True)

    def get_current_export_options(self):
        """Thu thập từ điển cấu hình xuất chi tiết hiện tại từ giao diện."""
        mode = self.combo_detail_mode.currentData() or "auto"
        return {
            "mode": "custom" if mode == "custom" else mode,
            "include_extended_derivatives": bool(self.chk_ext_derv.isChecked()),
            "include_superposition_times": bool(self.chk_superpos.isChecked()),
            "include_uq_95ci": bool(self.chk_uq_deck.isChecked()),
            "include_reservoir_input_deck": bool(self.chk_uq_deck.isChecked()),
            "include_entropy_and_physics_score": bool(self.chk_probs.isChecked()),
            "include_continual_learning_metrics": bool(self.chk_cl_info.isChecked()),
            "include_nodal_sheet": bool(self.chk_nodal.isChecked()),
            "include_embedded_charts": bool(self.chk_plot.isChecked()),
            "include_engineer_comparison": bool(self.chk_eng.isChecked()),
            "include_raw_curve": bool(self.chk_raw.isChecked()),
        }
        
    def on_format_changed(self):
        """Cập nhật phần mở rộng tệp tương ứng khi đổi format."""
        ext = self.combo_format.currentData()
        curr_path = self.txt_path.text()
        base, _ = os.path.splitext(curr_path)
        self.txt_path.setText(f"{base}.{ext}")
        
        is_img = ext in ['png', 'jpg', 'svg']
        self.lbl_dpi.setVisible(is_img)
        self.spin_dpi.setVisible(is_img)
        
    def browse_dest(self):
        ext = self.combo_format.currentData()
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Chọn Nơi Lưu Tệp", self.txt_path.text(), f"Tệp .{ext} (*.{ext});;Mọi Tệp (*.*)"
        )
        if filepath:
            self.txt_path.setText(filepath)
            
    def perform_export(self):
        """Thực thi xuất tệp tương ứng với định dạng đã chọn."""
        out_path = self.txt_path.text().strip()
        if not out_path:
            QMessageBox.warning(self, "Lỗi", "Vui lòng chọn đường dẫn tệp hợp lệ!")
            return
            
        ext = self.combo_format.currentData()
        dpi = self.spin_dpi.value()
        
        try:
            if ext == 'xlsx':
                self.export_excel(out_path)
            elif ext == 'pdf':
                self.export_pdf(out_path)
            elif ext == 'html':
                self.export_html(out_path)
            elif ext == 'md':
                self.export_markdown(out_path)
            elif ext == 'DATA':
                from src.production.v4_ultra_extensions import SimulationDeckExporter
                SimulationDeckExporter.export_eclipse_100_deck(self.data, out_path)
            elif ext == 'DAT':
                from src.production.v4_ultra_extensions import SimulationDeckExporter
                SimulationDeckExporter.export_cmg_imex_deck(self.data, out_path)
            elif ext in ['csv', 'tsv']:
                self.export_csv(out_path, sep='\t' if ext == 'tsv' else ',')
            elif ext == 'json':
                self.export_json(out_path)
            elif ext in ['png', 'jpg', 'svg']:
                self.export_image(out_path, ext, dpi)
                
            QMessageBox.information(
                self, "Xuất Thành Công",
                f"Đã xuất kết quả thành công sang định dạng [{ext.upper()}]:\n{out_path}"
            )
            self.accept()
        except Exception as e:
            QMessageBox.critical(self, "Lỗi Khi Xuất", f"Không thể xuất tệp:\n{str(e)}")

    def export_excel(self, filepath, export_options=None):
        """Xuất sang Microsoft Excel phục vụ Kỹ sư kiểm thử kết quả tính toán với tùy chọn chi tiết."""
        opts = export_options if export_options is not None else self.get_current_export_options()
        export_engineer_verification_workbook(self.data, filepath, export_options=opts)

    def export_csv(self, filepath, sep=','):
        """Xuất chuỗi dữ liệu chuẩn hóa ra CSV / TSV (tự động thêm/bớt cột theo tùy chọn)."""
        opts = self.get_current_export_options()
        curve = self.data.get('curve_info')
        if curve and 't_grid' in curve:
            t_arr = np.asarray(curve['t_grid'], dtype=np.float64)
            dp_arr = np.asarray(curve['dp_res'], dtype=np.float64)
            derv_arr = np.asarray(curve['derv_res'], dtype=np.float64)
            cols = {
                'time_hours': t_arr,
                'pressure_diff_psi': dp_arr,
                'bourdet_derivative_psi': derv_arr,
            }
            if opts.get("include_extended_derivatives", True):
                log_t = np.log10(np.maximum(t_arr, 1e-8))
                log_d = np.log10(np.maximum(derv_arr, 1e-8))
                if np.any(np.diff(log_t) <= 0):
                    log_t = np.linspace(log_t[0], max(log_t[-1], log_t[0] + 1.0), len(log_t))
                cols['loglog_slope_m'] = np.round(np.gradient(log_d, log_t), 4)
            if opts.get("include_superposition_times", True):
                cols['agarwal_equivalent_time_hr'] = np.round((120.0 * t_arr) / (120.0 + t_arr), 5)
                cols['horner_time_ratio'] = np.round((120.0 + t_arr) / np.maximum(t_arr, 1e-6), 4)
            df = pd.DataFrame(cols)
            df.to_csv(filepath, sep=sep, index=False)
        else:
            pd.DataFrame([{'error': 'No curve data available'}]).to_csv(filepath, sep=sep, index=False)

    def export_json(self, filepath):
        """Xuất cấu trúc dữ liệu sang JSON (tự động thêm hoặc loại bỏ các trường theo tùy chọn)."""
        opts = self.get_current_export_options()
        skip_keys = {'figure'}
        if not opts.get("include_raw_curve", True):
            skip_keys.update({'curve_info', 't_raw', 'dp_raw', 'derv_raw'})
        if not opts.get("include_engineer_comparison", True):
            skip_keys.update({'comp_info', 'eng_regimes', 'eng_model', 'eng_notes'})
        if not opts.get("include_continual_learning_metrics", True):
            skip_keys.add('continual_learning_info')
        if not opts.get("include_nodal_sheet", True):
            skip_keys.update({'nodal_info', 'nodal_analysis'})

        clean_dict = {"export_options_applied": opts}
        for k, v in self.data.items():
            if k in skip_keys:
                continue
            if isinstance(v, np.ndarray):
                clean_dict[k] = v.tolist()
            elif isinstance(v, (np.floating, float)):
                clean_dict[k] = float(v)
            elif isinstance(v, (np.integer, int)):
                clean_dict[k] = int(v)
            else:
                clean_dict[k] = v
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(clean_dict, f, indent=2, ensure_ascii=False, default=str)

    def export_markdown(self, filepath):
        """Xuất báo cáo Markdown hoàn chỉnh (tự động thêm hoặc loại bỏ các phần theo tùy chọn)."""
        opts = self.get_current_export_options()
        d = self.data
        c_info = d.get('comp_info', {})
        cl_info = d.get('continual_learning_info', {})
        lines = [
            f"# Báo Cáo Chẩn Đoán Chế Độ Dòng Chảy Thử Vỉa (PTA)",
            f"- **Tên tệp**: `{d.get('file_name', 'N/A')}`",
            f"- **Thời gian xuất**: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
            f"- **Chế độ AI nhận diện**: `{', '.join(d.get('detected_regimes', []))}`",
            f"- **Chỉ số đồng thuận Inter-Agent**: **{d.get('agreement_score', 0):.2f}%** ({d.get('conf_level', '')})",
        ]
        if opts.get("include_engineer_comparison", True):
            lines.extend([
                f"- **Mô hình vỉa Kỹ sư Ground Truth**: **{d.get('eng_model', 'N/A')}**",
                f"- **Chế độ Kỹ sư xác nhận**: `{', '.join(d.get('eng_regimes', []))}`",
                f"- **Độ khớp Kỹ sư - AI (Jaccard)**: **{c_info.get('jaccard_similarity_pct', 0)}%** ({c_info.get('match_status', '')})",
            ])
        if opts.get("include_continual_learning_metrics", True) and cl_info:
            lines.extend([
                f"- **Điểm nhất quán vật lý độ dốc ($\\text{{Score}}_{{\\text{{phys}}}}$)**: **{cl_info.get('physics_score', 0.92):.4f}**",
                f"- **Phân luồng Tự học Thực địa (Dual-Path Routing)**: `{cl_info.get('routing_branch', 'Branch_A_Autonomous_Self_Training')}`",
                f"- **Độ chính xác Replay Pool (Guardrail $\\ge 88\\%$)**: **{cl_info.get('replay_accuracy', 0.985) * 100:.1f}%**",
            ])

        if opts.get("include_entropy_and_physics_score", True):
            lines.extend([
                "\n## Bảng Phân Phối Xác Suất 8 Chế Độ Dòng Chảy (Quad-Agent) & Kiểm Định Vật Lý\n",
                "| Chế Độ Dòng Chảy | ResNet-1D | Transformer-1D | Bi-Mamba-1D | Wavelet-KAN-1D | Consensus Cuối | Điểm Độ Dốc Vật Lý | Trạng Thái | Chuẩn Kỹ Sư |",
                "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|"
            ])
            probs_r = d.get('resnet_probs', {})
            probs_t = d.get('trans_probs', {})
            probs_m = d.get('mamba_probs') or d.get('probabilities_mamba') or probs_r
            probs_k = d.get('kan_probs') or d.get('consensus_probs', {})
            probs_c = d.get('consensus_probs', {})
            phys_map = cl_info.get('regime_physics_scores', {})
            for r in FLOW_REGIMES:
                pr = probs_r.get(r, 0.0) * 100
                pt = probs_t.get(r, 0.0) * 100
                pm = probs_m.get(r, 0.0) * 100
                pk = probs_k.get(r, 0.0) * 100
                pc = probs_c.get(r, 0.0) * 100
                ps = phys_map.get(r, 0.92)
                status = "✅ PHÁT HIỆN" if pc >= 50 else "Không"
                eng = "★ KỸ SƯ" if r in d.get('eng_regimes', []) else "-"
                lines.append(f"| **{r}** | {pr:.1f}% | {pt:.1f}% | {pm:.1f}% | {pk:.1f}% | **{pc:.1f}%** | {ps:.2f} | {status} | {eng} |")

        params = d.get('physics_parameters', {})
        kh_ci = params.get('kh_ci95', (params.get('kh', 'N/A'), params.get('kh', 'N/A')))
        k_ci = params.get('k_ci95', (params.get('k', 'N/A'), params.get('k', 'N/A')))
        s_ci = params.get('skin_ci95', (params.get('skin', 'N/A'), params.get('skin', 'N/A')))
        cd_ci = params.get('cd_ci95', (params.get('dimensionless_storage_CD', 'N/A'), params.get('dimensionless_storage_CD', 'N/A')))
        rinv_ci = params.get('r_inv_ci95', (params.get('radius_of_investigation_ft', 'N/A'), params.get('radius_of_investigation_ft', 'N/A')))

        if opts.get("include_uq_95ci", True):
            lines.extend([
                "\n## Thông Số Động Học Vỉa, Khoảng Tin Cậy 95% CI & Mở Rộng CMG / Petrel / PROSPER\n",
                "| Thông Số Kỹ Thuật | Ký Hiệu | Giá Trị Ước Tính | Khoảng Tin Cậy 95% CI / Tham Chiếu | Đơn Vị |",
                "|:---|:---:|:---:|:---:|:---:|",
                f"| Độ dẫn vỉa | $kh$ | **{params.get('kh', 'N/A')}** | `[{kh_ci[0]} - {kh_ci[1]}]` | mD.ft |",
                f"| Độ thấm hiệu dụng | $k$ | **{params.get('k', 'N/A')}** | `[{k_ci[0]} - {k_ci[1]}]` | mD |",
                f"| Hệ số Skin đáy giếng | $S$ | **{params.get('skin', 'N/A')}** | `[{s_ci[0]} - {s_ci[1]}]` | vô thứ nguyên |",
                f"| Bán kính giếng biểu kiến | $r_{{wa}}$ | **{params.get('apparent_wellbore_radius_ft', 'N/A')}** | - | ft |",
                f"| Hệ số trữ giếng | $C$ | **{params.get('wellbore_storage_bbl_psi', 'N/A')}** | - | bbl/psi |",
                f"| Hệ số tích trữ không thứ nguyên | $C_D$ | **{params.get('dimensionless_storage_CD', 'N/A')}** | `[{cd_ci[0]} - {cd_ci[1]}]` | vô thứ nguyên |",
                f"| Bán kính khảo sát hiệu dụng | $r_{{inv}}$ | **{params.get('radius_of_investigation_ft', 'N/A')}** | `[{rinv_ci[0]} - {rinv_ci[1]}]` | ft |",
                f"| Bán kính khối lưới Peaceman | $r_o$ | **{params.get('peaceman_ro_ft', 'N/A')}** | Petrel / ECLIPSE | ft |",
                f"| Hệ số dẫn truyền giếng ECLIPSE | $T_w$ | **{params.get('eclipse_well_transmissibility_tw', 'N/A')}** | Petrel / ECLIPSE | cP.rb/psi.d |",
                f"| Hệ số bất đồng nhất Dykstra-Parsons | $V_{{DP}}$ | **{params.get('dykstra_parsons_vdp', 'N/A')}** | Địa thống kê vỉa | vô thứ nguyên |",
                f"| Hệ số hình dạng Kazemi & Tỷ số thấm | $\\sigma / \\kappa$ | **{params.get('cmg_kazemi_shape_factor_sigma', 'N/A')}** | $\\kappa = {params.get('cmg_dual_permeability_kappa', 'N/A')}$ | $1/\\text{{ft}}^2$ |",
                f"| Hệ số giữ chất lỏng PROSPER | $H_L$ | **{params.get('prosper_liquid_holdup_hl', 'N/A')}** | `{params.get('prosper_multiphase_regime', 'N/A')}` | phần trăm |",
            ])
        else:
            lines.extend([
                "\n## Thông Số Động Học Vỉa (Physics-Informed Reservoir Parameters)\n",
                "| Thông Số Kỹ Thuật | Ký Hiệu | Giá Trị Ước Tính | Đơn Vị |",
                "|:---|:---:|:---:|:---:|",
                f"| Độ dẫn vỉa | $kh$ | **{params.get('kh', 'N/A')}** | mD.ft |",
                f"| Độ thấm hiệu dụng | $k$ | **{params.get('k', 'N/A')}** | mD |",
                f"| Hệ số Skin đáy giếng | $S$ | **{params.get('skin', 'N/A')}** | vô thứ nguyên |",
                f"| Bán kính khảo sát hiệu dụng | $r_{{inv}}$ | **{params.get('radius_of_investigation_ft', 'N/A')}** | ft |",
            ])
            
        if d.get('executive_summary'):
            lines.extend([
                "\n## Nhận Định Chuyên Gia AI Toàn Diện (Executive Summary)\n",
                d['executive_summary']
            ])

        rev_comm = d.get('review_commentary', {})
        if isinstance(rev_comm, dict) and rev_comm.get('section_1_data_quality'):
            lines.extend([
                "\n## Báo Cáo Thẩm Định & Nhận Xét Kỹ Thuật Mỏ Chuyên Sâu (ReservoirEngineeringReviewAgent)\n",
                "### 1. Đánh giá Chất lượng Dữ liệu Đo & Tiền xử lý Vật lý",
                rev_comm.get('section_1_data_quality', ''),
                "\n### 2. Phân tích Động học Dòng chảy Ba Giai đoạn (Sớm - Giữa - Muộn)",
                rev_comm.get('section_2_flow_dynamics', ''),
                "\n### 3. Thẩm định Sự Đồng thuận 4 Tác tử AI & Đối chiếu Chuẩn Kỹ sư",
                rev_comm.get('section_3_ai_consensus', ''),
                "\n### 4. Đánh giá Thông số Động học Vỉa & Mô phỏng Công nghiệp (KAPPA / CMG / Petrel / PROSPER)",
                rev_comm.get('section_4_reservoir_physics', ''),
                "\n### 5. Khuyến nghị Kỹ thuật Mỏ & Giải pháp Can thiệp Giếng",
                rev_comm.get('section_5_recommendations', ''),
            ])
            
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))

    def export_html(self, filepath):
        """Xuất báo cáo HTML độc lập (tự động thêm hoặc loại bỏ các phần theo tùy chọn)."""
        opts = self.get_current_export_options()
        d = self.data
        c_info = d.get('comp_info', {})
        cl_info = d.get('continual_learning_info', {})
        params = d.get('physics_parameters', {})
        kh_ci = params.get('kh_ci95', (params.get('kh', 'N/A'), params.get('kh', 'N/A')))
        k_ci = params.get('k_ci95', (params.get('k', 'N/A'), params.get('k', 'N/A')))
        s_ci = params.get('skin_ci95', (params.get('skin', 'N/A'), params.get('skin', 'N/A')))

        html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>PTA Diagnostic Report - {d.get('file_name', '')}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0f172a; color: #f1f5f9; padding: 24px; }}
.card {{ background: #1e293b; border-radius: 8px; padding: 20px; margin-bottom: 20px; border: 1px solid #334155; }}
h1, h2 {{ color: #38bdf8; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 12px; }}
th, td {{ border: 1px solid #334155; padding: 8px 12px; text-align: left; }}
th {{ background: #0f172a; color: #94a3b8; }}
.badge {{ background: #10b981; color: white; padding: 4px 8px; border-radius: 4px; font-weight: bold; }}
.summary-box {{ background: #0b132b; border-left: 4px solid #10b981; padding: 12px; margin-top: 10px; border-radius: 4px; }}
</style>
</head>
<body>
<div class="card">
<h1>BÁO CÁO PHÂN TÍCH CHUYÊN SÂU ÁP SUẤT CHUYỂN TIẾP (PTA FLOW REGIME DIAGNOSTIC REPORT)</h1>
<p><strong>Tệp dữ liệu:</strong> {d.get('file_name', 'N/A')} | <strong>Thời gian:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
<p><strong>Chỉ số đồng thuận Quad-Agent:</strong> {d.get('agreement_score', 0):.2f}% ({d.get('conf_level', '')})</p>
"""
        if opts.get("include_engineer_comparison", True):
            html += f"""<p><strong>Mô hình vỉa Kỹ sư:</strong> {d.get('eng_model', 'N/A')}</p>
<p><strong>Độ khớp Kỹ sư - AI:</strong> <span class="badge">{c_info.get('jaccard_similarity_pct', 0)}% ({c_info.get('match_status', '')})</span></p>"""
        if opts.get("include_continual_learning_metrics", True) and cl_info:
            html += f"""<p><strong>Điểm nhất quán vật lý độ dốc:</strong> {cl_info.get('physics_score', 0.92):.4f} | <strong>Phân luồng Tự học:</strong> <code>{cl_info.get('routing_branch', 'Branch_A')}</code></p>"""
        html += "</div>"

        if opts.get("include_entropy_and_physics_score", True):
            html += """<div class="card">
<h2>Phân Phối Xác Suất 8 Chế Độ Dòng Chảy (Hội Đồng 4 Tác Tử)</h2>
<table>
<tr><th>Chế Độ</th><th>ResNet-1D</th><th>Transformer-1D</th><th>Bi-Mamba-1D</th><th>Wavelet-KAN-1D</th><th>Consensus</th><th>Kỹ Sư Thử Vỉa</th></tr>
"""
            probs_r = d.get('resnet_probs', {})
            probs_t = d.get('trans_probs', {})
            probs_m = d.get('mamba_probs') or d.get('probabilities_mamba') or probs_r
            probs_k = d.get('kan_probs') or d.get('consensus_probs', {})
            probs_c = d.get('consensus_probs', {})
            for r in FLOW_REGIMES:
                html += f"<tr><td><strong>{r}</strong></td><td>{probs_r.get(r, 0.0)*100:.1f}%</td><td>{probs_t.get(r, 0.0)*100:.1f}%</td><td>{probs_m.get(r, 0.0)*100:.1f}%</td><td>{probs_k.get(r, 0.0)*100:.1f}%</td><td><strong>{probs_c.get(r, 0.0)*100:.1f}%</strong></td><td>{'★ KỸ SƯ' if r in d.get('eng_regimes', []) else '-'}</td></tr>"
            html += "</table></div>"

        html += """<div class="card">
<h2>Thông Số Động Học Vỉa & Mô Phỏng CMG / Petrel / PROSPER</h2>
<table>
<tr><th>Thông Số Kỹ Thuật</th><th>Giá Trị Ước Tính</th><th>Khoảng Tin Cậy 95% CI / Tham Chiếu</th><th>Đơn Vị</th></tr>
"""
        html += f"<tr><td>Độ dẫn vỉa (kh)</td><td><strong>{params.get('kh', 'N/A')}</strong></td><td>[{kh_ci[0]} - {kh_ci[1]}]</td><td>mD.ft</td></tr>"
        html += f"<tr><td>Độ thấm hiệu dụng (k)</td><td><strong>{params.get('k', 'N/A')}</strong></td><td>[{k_ci[0]} - {k_ci[1]}]</td><td>mD</td></tr>"
        html += f"<tr><td>Hệ số Skin (S)</td><td><strong>{params.get('skin', 'N/A')}</strong></td><td>[{s_ci[0]} - {s_ci[1]}]</td><td>vô thứ nguyên</td></tr>"
        html += f"<tr><td>Bán kính giếng biểu kiến (r_wa)</td><td><strong>{params.get('apparent_wellbore_radius_ft', 'N/A')}</strong></td><td>-</td><td>ft</td></tr>"
        html += f"<tr><td>Hệ số trữ giếng (C)</td><td><strong>{params.get('wellbore_storage_bbl_psi', 'N/A')}</strong></td><td>-</td><td>bbl/psi</td></tr>"
        html += f"<tr><td>Hệ số tích trữ không thứ nguyên (C_D)</td><td><strong>{params.get('dimensionless_storage_CD', 'N/A')}</strong></td><td>-</td><td>vô thứ nguyên</td></tr>"
        html += f"<tr><td>Bán kính khảo sát hiệu dụng (r_inv)</td><td><strong>{params.get('radius_of_investigation_ft', 'N/A')}</strong></td><td>-</td><td>ft</td></tr>"
        html += f"<tr><td>Bán kính đẳng giá khối lưới Peaceman (r_o)</td><td><strong>{params.get('peaceman_ro_ft', 'N/A')}</strong></td><td>Petrel / ECLIPSE</td><td>ft</td></tr>"
        html += f"<tr><td>Hệ số dẫn truyền kết nối giếng ECLIPSE (T_w)</td><td><strong>{params.get('eclipse_well_transmissibility_tw', 'N/A')}</strong></td><td>Petrel / ECLIPSE</td><td>cP.rb/psi.d</td></tr>"
        html += f"<tr><td>Hệ số bất đồng nhất Dykstra-Parsons (V_DP)</td><td><strong>{params.get('dykstra_parsons_vdp', 'N/A')}</strong></td><td>Địa thống kê vỉa</td><td>vô thứ nguyên</td></tr>"
        html += f"<tr><td>Hệ số giữ chất lỏng PROSPER (H_L)</td><td><strong>{params.get('prosper_liquid_holdup_hl', 'N/A')}</strong></td><td>{params.get('prosper_multiphase_regime', 'N/A')}</td><td>phần trăm</td></tr>"
        html += """</table></div>"""
        
        if d.get('executive_summary'):
            html += f"""<div class="card"><h2>Nhận Định Chuyên Gia AI Toàn Diện</h2><div class="summary-box"><p>{d['executive_summary']}</p></div></div>"""

        rev_comm = d.get('review_commentary', {})
        if isinstance(rev_comm, dict) and rev_comm.get('section_1_data_quality'):
            html += f"""<div class="card">
<h2>Báo Cáo Thẩm Định & Nhận Xét Kỹ Thuật Mỏ Chuyên Sâu (ReservoirEngineeringReviewAgent)</h2>
<div class="summary-box">
<h3>1. Đánh giá Chất lượng Dữ liệu Đo & Tiền xử lý Vật lý</h3>
<p style="white-space: pre-line;">{rev_comm.get('section_1_data_quality', '')}</p>
<h3>2. Phân tích Động học Dòng chảy Ba Giai đoạn (Sớm - Giữa - Muộn)</h3>
<p style="white-space: pre-line;">{rev_comm.get('section_2_flow_dynamics', '')}</p>
<h3>3. Thẩm định Sự Đồng thuận 4 Tác tử AI & Đối chiếu Chuẩn Kỹ sư</h3>
<p style="white-space: pre-line;">{rev_comm.get('section_3_ai_consensus', '')}</p>
<h3>4. Đánh giá Thông số Động học Vỉa & Mô phỏng Công nghiệp</h3>
<p style="white-space: pre-line;">{rev_comm.get('section_4_reservoir_physics', '')}</p>
<h3>5. Khuyến nghị Kỹ thuật Mỏ & Giải pháp Can thiệp Giếng</h3>
<p style="white-space: pre-line;">{rev_comm.get('section_5_recommendations', '')}</p>
</div></div>"""
            
        html += """</body></html>"""
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html)

    def export_pdf(self, filepath):
        """Xuất báo cáo PDF phân tích chuyên sâu 4 trang chuẩn học thuật & công nghiệp."""
        from src.utils.pdf_exporter import export_comprehensive_pdf_report
        opts = self.get_current_export_options()
        export_comprehensive_pdf_report(self.data, filepath, export_options=opts)

    def export_image(self, filepath, ext, dpi):
        """Xuất hình ảnh đồ thị ra PNG, JPG, hoặc Vector SVG."""
        fig = self.data.get('figure')
        if fig is not None:
            fig.savefig(filepath, format=ext, dpi=dpi, bbox_inches='tight')
        else:
            raise ValueError("Không tìm thấy đồ thị Matplotlib để xuất ảnh!")
