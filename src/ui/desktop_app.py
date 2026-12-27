"""
PTA FlowRegime Studio - Ứng Dụng Desktop Native Toàn Năng (PyQt6).
Hệ thống chẩn đoán thử vỉa đa tác tử (ResNet-1D + 1D-Transformer + Adaptive Entropy Coordinator)
với giao diện đồ họa cửa sổ native độc lập, trình xem mọi định dạng tệp, hộp thoại xuất đa định dạng,
và động cơ tự tối ưu hóa theo phần cứng mạnh mẽ nhất của máy đích.
"""

import os
import sys
import io
import base64
import glob
import time
import json
import numpy as np
import pandas as pd

# Matplotlib Qt6 Backend
import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
    QTableWidget, QTableWidgetItem, QHeaderView, QTabWidget, QListWidget,
    QListWidgetItem, QSplitter, QProgressBar, QSlider, QStatusBar, QMenuBar,
    QMenu, QToolBar, QFileDialog, QMessageBox, QGroupBox, QLineEdit, QFrame,
    QApplication, QInputDialog, QTextEdit, QScrollArea, QDialog, QCheckBox,
    QDialogButtonBox, QFormLayout, QDoubleSpinBox, QProgressDialog, QComboBox
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize, QTimer
from PyQt6.QtGui import QIcon, QFont, QColor, QAction, QKeySequence

# Thêm đường dẫn dự án
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.utils.paths import (
    get_project_root, get_benchmarks_dir, get_data_dir, 
    get_reports_dir, get_weights_path, get_doc_path, get_assets_path,
    ensure_local_packages_in_path
)
ensure_local_packages_in_path()

from src.data.bourdet import compute_bourdet_derivative, compute_adaptive_bourdet_derivative
from src.data.preprocessor import (
    log_resample_curve, minmax_scale_log_features,
    sanitize_physical_pressure_data, extract_clean_welltest_curves,
    extract_dual_welltest_curves
)
from src.data.generator import FLOW_REGIMES
from src.agents.resnet_agent import ResNetAgent
from src.agents.transformer_agent import TransformerAgent
from src.agents.coordinator_agent import PTACoordinatorAgent
from src.agents.engineer_matching import get_engineer_ground_truth, evaluate_engineer_vs_ai
from src.agents.gemma_copilot_agent import GemmaServerManager, GemmaPTACopilot
from src.utils.hardware import inspect_hardware, get_optimal_device, benchmark_hardware, configure_hardware_performance
from src.ui.theme import apply_theme
from src.ui.universal_viewer import UniversalFileViewerWidget
from src.ui.export_dialog import UniversalExportDialog
from src.ui.preferences_dialog import PreferencesDialog, load_config
from src.ui.about_dialog import AboutDialog
from src.ui.interactive_plot import InteractivePTACanvas
from src.ui.gemma_chat_dock import GemmaChatDock

SUPPORTED_WELLTEST_EXTS = (
    '.csv', '.tsv', '.txt', '.dat', '.prn', '.las', '.xlsx', '.xls', '.json', '.parquet'
)


class ReservoirInputDialog(QDialog):
    """
    Hộp thoại Thiết lập Thông số Vỉa & Giếng Khoan Đầu vào (Reservoir & Wellbore Input Deck).
    Cho phép kỹ sư mỏ tùy chỉnh thông số thực tế của giếng (q, Bo, mu, h, phi, ct, rw, tp)
    để tính toán chính xác độ thấm k, hệ số Skin S, trữ giếng C, bán kính khảo sát r_inv và mô phỏng CMG/Petrel/PROSPER.
    """
    def __init__(self, current_inputs=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("⚙️ Thiết Lập Thông Số Giếng & Vỉa Đầu Vào (Reservoir Input Deck)")
        self.setFixedSize(500, 440)
        inp = current_inputs or {}

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        lbl_desc = QLabel(
            "<b>Nhập thông số khai thác & đặc trưng vỉa thực tế của giếng:</b><br>"
            "Hệ thống sẽ cập nhật toàn bộ thông số giải tích (kh, k, S, C, r_inv), "
            "báo cáo thẩm định AI 5 phần, PDF 5 trang và công thức Excel kiểm thử."
        )
        lbl_desc.setWordWrap(True)
        layout.addWidget(lbl_desc)

        grp = QGroupBox("Thông Số Vật Lý Giếng Khoan & Chất Lưu Vỉa")
        form = QFormLayout(grp)

        self.sp_q = QDoubleSpinBox()
        self.sp_q.setRange(1.0, 200000.0)
        self.sp_q.setDecimals(1)
        self.sp_q.setValue(float(inp.get('q_bpd', 1000.0)))
        form.addRow("Lưu lượng khai thác q (STB/d):", self.sp_q)

        self.sp_bo = QDoubleSpinBox()
        self.sp_bo.setRange(0.50, 5.00)
        self.sp_bo.setDecimals(3)
        self.sp_bo.setSingleStep(0.05)
        self.sp_bo.setValue(float(inp.get('B_rb_stb', 1.25)))
        form.addRow("Hệ số thể tích thành hệ B_o (rb/STB):", self.sp_bo)

        self.sp_mu = QDoubleSpinBox()
        self.sp_mu.setRange(0.01, 500.0)
        self.sp_mu.setDecimals(3)
        self.sp_mu.setSingleStep(0.1)
        self.sp_mu.setValue(float(inp.get('mu_cp', 1.50)))
        form.addRow("Độ nhớt chất lưu vỉa μ (cP):", self.sp_mu)

        self.sp_h = QDoubleSpinBox()
        self.sp_h.setRange(1.0, 3000.0)
        self.sp_h.setDecimals(1)
        self.sp_h.setValue(float(inp.get('h_ft', 50.0)))
        form.addRow("Chiều dày hiệu dụng vỉa h (ft):", self.sp_h)

        self.sp_phi = QDoubleSpinBox()
        self.sp_phi.setRange(0.005, 0.500)
        self.sp_phi.setDecimals(3)
        self.sp_phi.setSingleStep(0.01)
        self.sp_phi.setValue(float(inp.get('phi', 0.18)))
        form.addRow("Độ rỗng hiệu dụng φ (phần thập phân):", self.sp_phi)

        self.sp_ct = QDoubleSpinBox()
        self.sp_ct.setRange(0.1, 5000.0)
        self.sp_ct.setDecimals(2)
        self.sp_ct.setValue(float(inp.get('ct_psi_inv', 1.2e-5)) * 1e6)
        form.addRow("Độ nén tổng cộng c_t (× 10⁻⁶ psi⁻¹):", self.sp_ct)

        self.sp_rw = QDoubleSpinBox()
        self.sp_rw.setRange(0.05, 3.00)
        self.sp_rw.setDecimals(3)
        self.sp_rw.setSingleStep(0.05)
        self.sp_rw.setValue(float(inp.get('rw_ft', 0.354)))
        form.addRow("Bán kính giếng khoan r_w (ft):", self.sp_rw)

        self.sp_tp = QDoubleSpinBox()
        self.sp_tp.setRange(0.5, 100000.0)
        self.sp_tp.setDecimals(1)
        self.sp_tp.setValue(float(inp.get('t_producing_hr', 120.0)))
        form.addRow("Thời gian khai thác trước đóng giếng t_p (giờ):", self.sp_tp)

        self.cmb_unit = QComboBox()
        self.cmb_unit.addItems(["auto", "Field", "SI", "Petrobras_Metric"])
        self.cmb_unit.setCurrentText(str(inp.get('unit_system', 'auto')))
        form.addRow("Hệ đơn vị đầu vào:", self.cmb_unit)

        self.cmb_test_type = QComboBox()
        self.cmb_test_type.addItems(["auto", "PBU", "DD", "Falloff"])
        self.cmb_test_type.setCurrentText(str(inp.get('test_type', 'auto')))
        form.addRow("Loại thử vỉa:", self.cmb_test_type)

        layout.addWidget(grp)

        btn_row = QHBoxLayout()
        btn_reset = QPushButton("Mặc Định Chuẩn")
        btn_reset.clicked.connect(self._reset_defaults)
        btn_row.addWidget(btn_reset)
        btn_row.addStretch()

        btn_cancel = QPushButton("Hủy")
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(btn_cancel)

        btn_ok = QPushButton("Áp Dụng & Tính Lại")
        btn_ok.setObjectName("btn_success")
        btn_ok.clicked.connect(self.accept)
        btn_row.addWidget(btn_ok)
        layout.addLayout(btn_row)

    def _reset_defaults(self):
        self.sp_q.setValue(1000.0)
        self.sp_bo.setValue(1.25)
        self.sp_mu.setValue(1.50)
        self.sp_h.setValue(50.0)
        self.sp_phi.setValue(0.18)
        self.sp_ct.setValue(12.0)
        self.sp_rw.setValue(0.354)
        self.sp_tp.setValue(120.0)

    def get_inputs(self):
        return {
            'q_bpd': float(self.sp_q.value()),
            'B_rb_stb': float(self.sp_bo.value()),
            'mu_cp': float(self.sp_mu.value()),
            'h_ft': float(self.sp_h.value()),
            'phi': float(self.sp_phi.value()),
            'ct_psi_inv': float(self.sp_ct.value()) * 1e-6,
            'rw_ft': float(self.sp_rw.value()),
            't_producing_hr': float(self.sp_tp.value()),
            'unit_system': str(self.cmb_unit.currentText()),
            'test_type': str(self.cmb_test_type.currentText()),
        }


class BatchSummaryDialog(QDialog):
    """
    Hộp thoại Tổng hợp Kết quả Phân tích Hàng loạt (Batch Well-Testing Diagnostic Summary).
    Cho phép xem toàn bộ các giếng trong thư mục, nhấp đúp mở giếng bất kỳ, và xuất ra Excel/CSV.
    """
    well_selected_signal = pyqtSignal(str)

    def __init__(self, batch_records, reports_dir, parent=None):
        super().__init__(parent)
        self.records = batch_records
        self.reports_dir = reports_dir
        self.setWindowTitle(f"📊 Bảng Tổng Hợp Phân Tích Hàng Loạt ({len(batch_records)} Bộ Dữ Liệu)")
        self.resize(1120, 620)

        layout = QVBoxLayout(self)
        lbl = QLabel(
            f"<b>Đã hoàn tất chẩn đoán hàng loạt {len(batch_records)} bộ dữ liệu thử vỉa.</b> "
            "Nhấp đúp vào một dòng bất kỳ để hiển thị chi tiết đồ thị Bourdet của giếng đó trên màn hình chính:"
        )
        lbl.setWordWrap(True)
        layout.addWidget(lbl)

        headers = [
            "STT", "Tên Tệp", "Điểm Đo", "Chế Độ Chủ Đạo", "Tổ Hợp Phát Hiện",
            "Đồng Thuận (%)", "Độ Thấm k (mD)", "Skin S", "Bán Kính r_inv (m)",
            "Khớp Kỹ Sư (%)", "Thời Gian (ms)"
        ]
        self.table = QTableWidget(len(batch_records), len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemDoubleClicked.connect(self._on_row_double_clicked)

        for idx, rec in enumerate(batch_records):
            params = rec.get('physics_parameters', {})
            comp = rec.get('comp_info', {})
            n_pts = len(rec.get('curve_info', {}).get('dt_clean', []))
            vals = [
                str(idx + 1),
                str(rec.get('file_name', '')),
                str(n_pts),
                str(rec.get('dominant_regime', '')),
                ", ".join(rec.get('detected_regimes', [])),
                f"{rec.get('agreement_score', 0.0):.1f}%",
                str(params.get('k', 'N/A')),
                str(params.get('skin', 'N/A')),
                str(params.get('radius_of_investigation_m', 'N/A')),
                f"{comp.get('jaccard_similarity_pct', 100.0):.1f}%",
                f"{rec.get('latency_ms', 0.0):.1f}",
            ]
            for c_i, v_str in enumerate(vals):
                it = QTableWidgetItem(v_str)
                if c_i in (0, 2, 5, 6, 7, 8, 9, 10):
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if c_i == 0:
                    it.setData(Qt.ItemDataRole.UserRole, rec.get('file_path', ''))
                self.table.setItem(idx, c_i, it)

        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, stretch=1)

        btn_row = QHBoxLayout()
        btn_csv = QPushButton("💾 Xuất Bảng Tổng Hợp (.CSV / .XLSX)")
        btn_csv.setObjectName("btn_success")
        btn_csv.clicked.connect(self._export_summary)
        btn_row.addWidget(btn_csv)
        btn_row.addStretch()
        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

    def _on_row_double_clicked(self, item):
        row = item.row()
        first_item = self.table.item(row, 0)
        if first_item:
            fpath = first_item.data(Qt.ItemDataRole.UserRole)
            if fpath and os.path.exists(str(fpath)):
                self.well_selected_signal.emit(str(fpath))
                self.accept()

    def _export_summary(self):
        default_out = os.path.join(self.reports_dir, "Batch_WellTest_Summary.xlsx")
        out_p, _ = QFileDialog.getSaveFileName(
            self, "Lưu Bảng Tổng Hợp Phân Tích Hàng Loạt", default_out,
            "Microsoft Excel (*.xlsx);;CSV (*.csv)"
        )
        if not out_p:
            return
        rows_df = []
        for idx, rec in enumerate(self.records, 1):
            params = rec.get('physics_parameters', {})
            comp = rec.get('comp_info', {})
            rows_df.append({
                'STT': idx,
                'Ten_Tep': rec.get('file_name', ''),
                'So_Diem_Do': len(rec.get('curve_info', {}).get('dt_clean', [])),
                'Che_Do_Chu_Dao': rec.get('dominant_regime', ''),
                'Cac_Che_Do_Phat_Hien': ', '.join(rec.get('detected_regimes', [])),
                'Do_Dong_Thuan_Pct': round(float(rec.get('agreement_score', 0.0)), 2),
                'Do_Dan_Via_kh_mD_ft': params.get('kh', 0.0),
                'Do_Tham_k_mD': params.get('k', 0.0),
                'He_So_Skin_S': params.get('skin', 0.0),
                'He_So_Tru_Gieng_C_bbl_psi': params.get('wellbore_storage_bbl_psi', 0.0),
                'Ban_Kinh_Khao_Sat_m': params.get('radius_of_investigation_m', 0.0),
                'Do_Khop_Ky_Su_Pct': comp.get('jaccard_similarity_pct', 100.0),
                'Latency_ms': rec.get('latency_ms', 0.0),
            })
        df_out = pd.DataFrame(rows_df)
        try:
            if out_p.lower().endswith('.xlsx'):
                df_out.to_excel(out_p, index=False)
            else:
                df_out.to_csv(out_p, index=False, encoding='utf-8-sig')
            QMessageBox.information(self, "Thành Công", f"Đã xuất bảng tổng hợp hàng loạt tại:\n{out_p}")
        except Exception as e:
            QMessageBox.critical(self, "Lỗi Xuất Tệp", f"Không thể xuất bảng tổng hợp:\n{e}")


class ManualOverrideDialog(QDialog):
    """
    Hộp thoại Kỹ Sư Ghi Đè Nhãn (Manual Label Override) & Cập Nhật Active Learning Loop.
    Cho phép kỹ sư mỏ:
    - Điều chỉnh nhãn phân loại theo chuyên môn thực tế.
    - Kích hoạt fine-tune thích nghi nhẹ (5 epoch, lr=1e-5) để mô hình học ngay lập tức.
    """
    def __init__(self, current_regimes, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Kỹ Sư Ghi Đè Nhãn (Manual Override) & Active Learning")
        self.resize(460, 420)
        
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        
        lbl_info = QLabel(
            "<b>Chuyên Gia / Kỹ Sư Mỏ Ghi Đè Nhãn Phân Loại:</b><br>"
            "Tích chọn các chế độ dòng chảy thực tế theo đánh giá chuyên môn để cập nhật mô hình AI:"
        )
        lbl_info.setWordWrap(True)
        layout.addWidget(lbl_info)
        
        self.checkboxes = {}
        grp_regimes = QGroupBox("Danh Sách 8 Chế Độ Dòng Chảy Thử Vỉa")
        vbox_reg = QVBoxLayout(grp_regimes)
        for r in FLOW_REGIMES:
            chk = QCheckBox(r)
            if r in current_regimes:
                chk.setChecked(True)
            vbox_reg.addWidget(chk)
            self.checkboxes[r] = chk
        layout.addWidget(grp_regimes)
        
        self.btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.btn_box.button(QDialogButtonBox.StandardButton.Ok).setText("Cập Nhật & Huấn Luyện (Active Learning)")
        self.btn_box.button(QDialogButtonBox.StandardButton.Cancel).setText("Hủy Bỏ")
        self.btn_box.accepted.connect(self.accept)
        self.btn_box.rejected.connect(self.reject)
        layout.addWidget(self.btn_box)

    def get_selected_regimes(self):
        return [r for r, chk in self.checkboxes.items() if chk.isChecked()]


class AnalysisWorker(QThread):
    """
    Luồng xử lý ngầm (QThread) thực thi tính toán đạo hàm Bourdet và mạng nơ-ron AI
    đảm bảo giao diện cửa sổ ứng dụng 100% mượt mà, không bao giờ bị đơ hay treo (Not Responding).
    """
    finished_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)

    def __init__(self, filepath, L_factor=0.25, device=None, coordinator=None, reservoir_inputs=None, request_id=0):
        super().__init__()
        self.filepath = filepath
        self.L_factor = L_factor
        self.device = device
        self.coordinator = coordinator
        self.reservoir_inputs = reservoir_inputs
        self.request_id = request_id

    def run(self):
        try:
            start_t = time.time()
            if isinstance(self.filepath, str):
                fname = os.path.basename(self.filepath)
            else:
                fname = getattr(self.filepath, 'name', 'Dữ Liệu Thử Vỉa Bảng Tính')
            
            # 1. Trích xuất song song 2 kênh dữ liệu `raw` (giữ đạo hàm <= 0) và `processed`
            res_in = dict(self.reservoir_inputs) if isinstance(self.reservoir_inputs, dict) else {}
            req_unit = res_in.pop('unit_system', 'auto')
            req_ttype = res_in.pop('test_type', 'auto')
            dual = extract_dual_welltest_curves(
                self.filepath, L_factor=self.L_factor,
                test_type=None if req_ttype == 'auto' else req_ttype,
                unit_system=req_unit,
                t_producing_hr=res_in.get('t_producing_hr'),
            )
            if dual is None or len(dual['dt_clean']) < 3:
                curr_pts = 0 if dual is None else len(dual['dt_clean'])
                raise ValueError(f"Tệp dữ liệu '{fname}' không đủ điểm đo biến thiên áp suất hợp lệ (cần tối thiểu >= 3 điểm đo thời gian và áp suất hợp lệ, hiện có: {curr_pts})!")

            dt_clean = dual['dt_clean']
            dp_clean = dual['dp_clean']
            bourdet_dp = dual['bourdet_processed']
            t_raw_orig = dual['t_raw']
            dp_raw_orig = dual['dp_raw']
            bourdet_raw_orig = dual['bourdet_raw']
            is_nonpos = dual['is_nonpositive_deriv']

            # Áp dụng thuật toán LTTB downsampling nếu dữ liệu đo liên tục PDG quá lớn (> 5.000 điểm)
            if len(dt_clean) > 5000:
                from src.data.lttb import lttb_downsample
                dt_clean, dp_clean, sampled_idx = lttb_downsample(dt_clean, dp_clean, n_out=5000)
                bourdet_dp = bourdet_dp[sampled_idx]

            # 2. Lấy mẫu lưới Logarit 128 điểm
            t_grid, dp_res, derv_res = log_resample_curve(dt_clean, dp_clean, bourdet_dp, target_points=128)
            bourdet_raw_res = np.interp(
                np.log10(np.maximum(t_grid, 1e-12)),
                np.log10(np.maximum(t_raw_orig, 1e-12)),
                bourdet_raw_orig,
            )

            # Gộp metadata đầu vào ưu tiên do người dùng đặt, bổ sung deck từ file nếu chưa đặt
            merged_res_in = dict(dual.get('deck_inputs', {}))
            merged_res_in.update(res_in)
            merged_res_in['unit_system'] = dual['detected_unit_system'] if req_unit == 'auto' else req_unit
            merged_res_in['bourdet_raw'] = bourdet_raw_orig if len(bourdet_raw_orig) == len(dt_clean) else None
            merged_res_in['has_explicit_deck'] = bool(dual['has_explicit_deck'] or bool(res_in))
            
            # 3. Chạy chẩn đoán đa tác tử AI Consensus
            if self.coordinator is None:
                self.coordinator = PTACoordinatorAgent(device=self.device)
                
            diag = self.coordinator.diagnose_consensus(
                dt_clean, dp_clean, threshold=0.5, L_factor=self.L_factor,
                use_adaptive=True, bourdet_dp=bourdet_dp,
                reservoir_inputs=merged_res_in,
                nonpositive_deriv_mask=is_nonpos,
                phase_redistribution_detected=dual['phase_redistribution_detected'],
            )
            
            # 4. Đối chiếu chuẩn Kỹ Sư Thử Vỉa Ground Truth (kèm phân tích giải tích tự động cho tệp mới của người dùng)
            eng_regimes, eng_model, eng_notes, _ = get_engineer_ground_truth(
                self.filepath, t_clean=dt_clean, dp_clean=dp_clean, bourdet_dp=bourdet_dp
            )
            detected = diag['consensus_regimes']
            if not detected:
                detected = [diag['dominant_regime']]
            comp_info = evaluate_engineer_vs_ai(eng_regimes, detected)
            
            latency_ms = (time.time() - start_t) * 1000.0
            mamba_details = diag['agent_details'].get('mamba_expert') or {}
            mamba_probs = mamba_details.get('predictions', diag['consensus_predictions'])
            kan_details = diag['agent_details'].get('kan_expert') or {}
            kan_probs = kan_details.get('predictions', diag['consensus_predictions'])

            # 5. Gọi Tác tử Chuyên gia Nhận xét & Thẩm định Kỹ thuật (ReservoirEngineeringReviewAgent) kèm đối chiếu Kỹ sư
            review_commentary = diag.get('review_commentary', {})
            if hasattr(self.coordinator, 'review_agent'):
                review_commentary = self.coordinator.review_agent.generate_comprehensive_review(
                    t_clean=dt_clean,
                    dp_clean=dp_clean,
                    bourdet_dp=bourdet_dp,
                    detected_regimes=detected,
                    dominant_regime=diag['dominant_regime'],
                    consensus_probs=diag['consensus_predictions'],
                    agent_probs={
                        'resnet': diag['agent_details']['resnet_expert']['predictions'],
                        'transformer': diag['agent_details']['transformer_expert']['predictions'],
                        'mamba': mamba_probs,
                        'kan': kan_probs,
                    },
                    weight_info=diag['weight_info'],
                    agreement_score=diag['agreement_score'] * 100.0,
                    physics_params=diag.get('physics_parameters', {}),
                    continual_info=diag.get('continual_learning_info', {}),
                    timeline=diag.get('timeline', {}),
                    comp_info=comp_info,
                    eng_regimes=eng_regimes,
                    eng_model=eng_model,
                    file_name=fname
                )
            
            # 5b. Tự động nhận diện phân cấp Giếng x Vỉa x Giới hạn địa chất & giải ngược tham số (Auto-PTA Phase 2)
            auto_pta_hierarchy = None
            try:
                from core.pipeline.auto_pta_identifier import AutoPTAIdentifier

                auto_pta_hierarchy = AutoPTAIdentifier().identify_from_preprocessed(
                    dt_clean,
                    dp_clean,
                    bourdet_dp,
                    bourdet_raw=bourdet_raw_orig,
                    ai_probs=diag.get('consensus_predictions'),
                    pvt_rock=self.reservoir_inputs,
                    test_type=str(dual.get('detected_test_type', 'buildup')).lower(),
                    source_name=fname,
                    fast_mode=True,
                )
            except Exception:
                auto_pta_hierarchy = None

            res = {
                'request_id': self.request_id,
                'file_path': self.filepath,
                'file_name': fname,
                'curve_info': {
                    'dt_clean': dt_clean,
                    'dp_clean': dp_clean,
                    't_grid': t_grid,
                    'dp_res': dp_res,
                    'derv_res': derv_res,
                    't_raw': t_raw_orig,
                    'dp_raw': dp_raw_orig,
                    'bourdet_raw': bourdet_raw_orig,
                    'bourdet_raw_res': bourdet_raw_res,
                    'is_nonpositive_deriv': is_nonpos,
                    'nonpositive_count': int(np.sum(is_nonpos)),
                },
                'test_type': dual['detected_test_type'],
                'unit_system': dual['detected_unit_system'],
                'rate_history_provided': dual['rate_history_provided'],
                'phase_redistribution_detected': dual['phase_redistribution_detected'],
                'warnings': dual['warnings'],
                'dominant_regime': diag['dominant_regime'],
                'detected_regimes': detected,
                'pre_gate_consensus_predictions': diag.get('pre_gate_consensus_predictions', {}),
                'gate_adjustments': diag.get('gate_adjustments', {}),
                'temperatures_used': diag.get('temperatures_used', {}),
                'class_thresholds_used': diag.get('class_thresholds_used', {}),
                'ood_warning': diag.get('ood_warning', False),
                'ood_flag_label': diag.get('ood_flag_label', ''),
                'consensus_probs': diag['consensus_predictions'],
                'resnet_probs': diag['agent_details']['resnet_expert']['predictions'],
                'trans_probs': diag['agent_details']['transformer_expert']['predictions'],
                'mamba_probs': mamba_probs,
                'kan_probs': kan_probs,
                'weight_info': diag['weight_info'],
                'agreement_score': diag['agreement_score'] * 100.0,
                'conf_level': diag['confidence_level'],
                'attention_weights': diag.get('attention_weights'),
                'eng_regimes': eng_regimes,
                'eng_model': eng_model,
                'eng_notes': eng_notes,
                'comp_info': comp_info,
                'latency_ms': round(latency_ms, 1),
                'device_used': str(self.coordinator.resnet_agent.device),
                'physics_parameters': diag.get('physics_parameters', {}),
                'continual_learning_info': diag.get('continual_learning_info', {}),
                'timeline': diag.get('timeline', {}),
                'executive_summary': diag.get('executive_summary', ''),
                'review_commentary': review_commentary,
                'auto_pta_hierarchy': auto_pta_hierarchy,
            }
            self.finished_signal.emit(res)
        except Exception as e:
            self.error_signal.emit(str(e))

class PTAFlowRegimeStudio(QMainWindow):
    """
    Cửa Sổ Chính Của Ứng Dụng Desktop Native PTA FlowRegime Studio (PyQt6).
    """
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PTA FlowRegime Studio v4.2 - 4-Agent Reservoir Diagnostic Suite")
        self.resize(1420, 890)
        self.setMinimumSize(1100, 700)
        
        # Thiết lập Icon ứng dụng
        icon_path = get_assets_path("icon.png")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
            
        # Nạp cấu hình & Phần cứng
        self.config = load_config()
        self.current_theme = self.config.get('theme', 'dark')
        self.hw_info = inspect_hardware()
        self.device = self._resolve_configured_device()
        configure_hardware_performance()
        
        # Khởi tạo Coordinator Agent sẵn sàng
        self.coordinator = None

        # Khởi tạo Quản lý Sidecar Gemma 4 26B A4B (Post-Analysis Offline Copilot - tách biệt VRAM pha DL)
        self.gemma_server_manager = GemmaServerManager(
            port=int(self.config.get('gemma_server_port', 8080)),
            offload_overrides={
                'n_cpu_moe': int(self.config.get('gemma_n_cpu_moe', 21)),
                'ctx_size': int(self.config.get('gemma_ctx_size', 16384)),
            }
        )
        self.gemma_copilot = GemmaPTACopilot(self.gemma_server_manager)
        self.gemma_chat_dock = None
        
        # Trạng thái hiện tại & Quản lý luồng QThread an toàn tuyệt đối
        self.current_filepath = None
        self.current_folder = get_benchmarks_dir()
        self.current_diagnostic_data = None
        self.recent_files = []
        self.show_attention_heatmap = True
        self.reservoir_inputs = dict(self.config.get('reservoir_inputs', {}))
        self._active_workers = []
        self._analysis_seq = 0
        self.slider_debounce_timer = QTimer(self)
        self.slider_debounce_timer.setSingleShot(True)
        self.slider_debounce_timer.setInterval(220)
        self.slider_debounce_timer.timeout.connect(self._on_slider_debounced_apply)
        
        # Kích hoạt Drag & Drop toàn cửa sổ
        self.setAcceptDrops(True)
        
        # Xây dựng giao diện
        self.init_menus_and_toolbars()
        self.init_main_ui()
        self.init_status_bar()
        
        # Khởi tạo Coordinator ngầm
        self.init_coordinator_async()
        
        # Nạp tệp mẫu ban đầu nếu có
        sample_path = os.path.join(self.current_folder, "spe_synthetic_channel.csv")
        if not os.path.exists(sample_path):
            csvs = glob.glob(os.path.join(self.current_folder, "*.csv"))
            if csvs:
                sample_path = csvs[0]
        if os.path.exists(sample_path):
            self.load_and_analyze_file(sample_path)
            
    def _resolve_configured_device(self):
        """Áp dụng thiết bị tính toán theo cấu hình người dùng trong Preferences (hoặc Auto Detect)."""
        import torch
        pref = str(self.config.get('hardware_device', 'auto')).lower()
        if pref == 'cpu':
            return torch.device('cpu')
        if pref == 'cuda' and torch.cuda.is_available():
            return torch.device('cuda:0')
        if pref == 'directml':
            try:
                import torch_directml
                if torch_directml.is_available():
                    return torch_directml.device()
            except Exception:
                pass
        return get_optimal_device()

    def _get_safe_reports_dir(self) -> str:
        """Lấy thư mục xuất báo cáo an toàn (tự động dự phòng nếu cấu hình trỏ tới ổ đĩa không tồn tại trên máy mới)."""
        cfg_dir = self.config.get('default_reports_dir')
        if cfg_dir:
            drv = os.path.splitdrive(str(cfg_dir))[0]
            if not drv or os.path.exists(drv + "\\"):
                try:
                    os.makedirs(cfg_dir, exist_ok=True)
                    return os.path.abspath(cfg_dir)
                except Exception:
                    pass
        return get_reports_dir()

    def init_coordinator_async(self):
        """Khởi tạo Coordinator Agent trên linh kiện mạnh nhất hỗ trợ 4-Agent."""
        try:
            r_weights = get_weights_path("best_resnet1d.pth")
            t_weights = get_weights_path("best_transformer.pth")
            m_weights = get_weights_path("best_mamba1d.pth")
            k_weights = get_weights_path("best_wavelet_kan1d.pth")
            self.coordinator = PTACoordinatorAgent(
                resnet_weights=r_weights if os.path.exists(r_weights) else None,
                transformer_weights=t_weights if os.path.exists(t_weights) else None,
                mamba_weights=m_weights if os.path.exists(m_weights) else None,
                kan_weights=k_weights if os.path.exists(k_weights) else None,
                device=self.device,
                enable_mamba=True,
                enable_kan=True
            )
        except Exception as e:
            print(f"Lỗi khởi tạo Coordinator: {e}")

    def init_menus_and_toolbars(self):
        """Khởi tạo hệ thống Menu Bar và Tool Bar đầy đủ mọi tính năng chuẩn."""
        menubar = self.menuBar()
        
        # 1. MENU FILE
        menu_file = menubar.addMenu("&File")
        
        act_open_file = QAction("&Mở Tệp Dữ Liệu...", self)
        act_open_file.setShortcut(QKeySequence("Ctrl+O"))
        act_open_file.triggered.connect(self.browse_single_file)
        menu_file.addAction(act_open_file)
        
        act_open_folder = QAction("&Chọn Thư Mục Chứa Data...", self)
        act_open_folder.setShortcut(QKeySequence("Ctrl+Shift+O"))
        act_open_folder.triggered.connect(self.browse_data_folder)
        menu_file.addAction(act_open_folder)

        act_open_1000 = QAction("📚 Mở Kho 1.000 Bộ Dữ Liệu Chính Thống (expanded_900)...", self)
        act_open_1000.triggered.connect(self.open_1000_datasets_folder)
        menu_file.addAction(act_open_1000)

        act_open_100 = QAction("🧪 Mở 100 Bộ Dữ Liệu Chuẩn Quốc Tế (public_data)...", self)
        act_open_100.triggered.connect(self.open_100_datasets_folder)
        menu_file.addAction(act_open_100)

        act_open_rep_folder = QAction("📁 Mở Thư Mục Báo Cáo Phiên Mới Nhất (reports)...", self)
        act_open_rep_folder.triggered.connect(self.open_reports_folder)
        menu_file.addAction(act_open_rep_folder)
        
        self.menu_recent = menu_file.addMenu("Tệp &Gần Đây")
        self.update_recent_menu()
        
        menu_file.addSeparator()
        
        act_export_all = QAction("&Xuất Kết Quả Đa Định Dạng (Universal Export)...", self)
        act_export_all.setShortcut(QKeySequence("Ctrl+E"))
        act_export_all.triggered.connect(self.open_export_dialog)
        menu_file.addAction(act_export_all)
        
        act_quick_excel = QAction("Xuất File &Excel Kiểm Thử (Data, Columns & Plot)...", self)
        act_quick_excel.setShortcut(QKeySequence("Ctrl+Shift+E"))
        act_quick_excel.triggered.connect(self.quick_export_excel)
        menu_file.addAction(act_quick_excel)
        
        act_quick_pdf = QAction("Xuất Nhanh Báo Cáo &PDF...", self)
        act_quick_pdf.setShortcut(QKeySequence("Ctrl+P"))
        act_quick_pdf.triggered.connect(self.quick_export_pdf)
        menu_file.addAction(act_quick_pdf)
        
        act_save_plot = QAction("&Lưu Ảnh Đồ Thị Bourdet...", self)
        act_save_plot.setShortcut(QKeySequence("Ctrl+S"))
        act_save_plot.triggered.connect(self.quick_save_plot)
        menu_file.addAction(act_save_plot)
        
        menu_file.addSeparator()
        
        act_exit = QAction("&Thoát Ứng Dụng", self)
        act_exit.setShortcut(QKeySequence("Ctrl+Q"))
        act_exit.triggered.connect(self.close)
        menu_file.addAction(act_exit)
        
        # 2. MENU EDIT
        menu_edit = menubar.addMenu("&Edit")
        
        act_copy = QAction("&Sao Chép Ảnh Đồ Thị Vào Clipboard", self)
        act_copy.setShortcut(QKeySequence("Ctrl+C"))
        act_copy.triggered.connect(self.copy_plot_to_clipboard)
        menu_edit.addAction(act_copy)
        
        act_reset = QAction("&Đặt Lại Dữ Liệu Hiện Tại", self)
        act_reset.triggered.connect(self.reset_current_data)
        menu_edit.addAction(act_reset)
        
        menu_edit.addSeparator()
        
        act_prefs = QAction("&Cài Đặt Hệ Thống (Preferences)...", self)
        act_prefs.setShortcut(QKeySequence("Ctrl+,"))
        act_prefs.triggered.connect(self.open_preferences)
        menu_edit.addAction(act_prefs)
        
        # 3. MENU VIEW
        menu_view = menubar.addMenu("&View")
        
        act_toggle_theme = QAction("Chuyển Đổi &Giao Diện (Dark/Light)", self)
        act_toggle_theme.triggered.connect(self.toggle_theme)
        menu_view.addAction(act_toggle_theme)

        self.act_toggle_gemma = QAction("✨ Trợ Lý &Gemma 4 26B (Offline)", self)
        self.act_toggle_gemma.setCheckable(True)
        self.act_toggle_gemma.triggered.connect(self.toggle_gemma_dock)
        menu_view.addAction(self.act_toggle_gemma)
        
        act_fullscreen = QAction("&Toàn Màn Hình", self)
        act_fullscreen.setShortcut(QKeySequence("F11"))
        act_fullscreen.triggered.connect(self.toggle_fullscreen)
        menu_view.addAction(act_fullscreen)
        
        # 4. MENU TOOLS & HARDWARE
        menu_tools = menubar.addMenu("&Tools")
        
        act_reanalyze = QAction("&Chạy Lại Phân Tích Tệp Này", self)
        act_reanalyze.setShortcut(QKeySequence("F5"))
        act_reanalyze.triggered.connect(self.reanalyze_current_file)
        menu_tools.addAction(act_reanalyze)
        
        act_batch = QAction("Phân Tích &Hàng Loạt Cả Thư Mục...", self)
        act_batch.setShortcut(QKeySequence("F6"))
        act_batch.triggered.connect(self.run_batch_analysis)
        menu_tools.addAction(act_batch)
        
        menu_tools.addSeparator()
        
        act_res_inputs = QAction("⚙️ Thiết Lập &Thông Số Giếng & Vỉa Đầu Vào...", self)
        act_res_inputs.setShortcut(QKeySequence("F7"))
        act_res_inputs.triggered.connect(self.open_reservoir_inputs_dialog)
        menu_tools.addAction(act_res_inputs)

        act_bench = QAction("Kiểm Tra & &Benchmark Linh Kiện Phần Cứng", self)
        act_bench.setShortcut(QKeySequence("F8"))
        act_bench.triggered.connect(self.run_hardware_benchmark)
        menu_tools.addAction(act_bench)

        act_nodal = QAction("Studio Phân Tích &Điểm Nút & Khai Thác...", self)
        act_nodal.setShortcut(QKeySequence("F9"))
        act_nodal.triggered.connect(self.open_production_studio)
        menu_tools.addAction(act_nodal)

        act_3d = QAction("Mô Hình Vỉa Địa Chất &3D (On-Demand)...", self)
        act_3d.setShortcut(QKeySequence("F10"))
        act_3d.triggered.connect(lambda: self.open_3d_reservoir_viewer())
        menu_tools.addAction(act_3d)

        act_onnx = QAction("Xuất Mô Hình &ONNX & Lượng Tử Hóa INT8...", self)
        act_onnx.triggered.connect(self.export_onnx_models_dialog)
        menu_tools.addAction(act_onnx)
        
        # 5. MENU HELP
        menu_help = menubar.addMenu("&Help")
        
        act_tutorial = QAction("📖 &Cẩm Nang Hướng Dẫn Sử Dụng (Tutorial)...", self)
        act_tutorial.setShortcut(QKeySequence("F1"))
        act_tutorial.triggered.connect(self.open_tutorial_guide)
        menu_help.addAction(act_tutorial)
        
        act_guide = QAction("⌨️ &Phím Tắt & Giới Thiệu Chức Năng", self)
        act_guide.triggered.connect(self.open_about_dialog)
        menu_help.addAction(act_guide)
        
        act_open_plan_pdf = QAction("Xem Kế Hoạch Triển Khai (&Implementation Plan PDF)", self)
        act_open_plan_pdf.triggered.connect(lambda: self.open_pdf_external(get_doc_path("Implementation_Plan.pdf")))
        menu_help.addAction(act_open_plan_pdf)
        
        act_open_diagram_pdf = QAction("Xem Sơ Đồ Mạng Nơ-ron (&Neural Architecture PDF)", self)
        act_open_diagram_pdf.triggered.connect(lambda: self.open_pdf_external(get_doc_path("So_Do_Quy_Trinh_Kiem_Thu_Mang_Neuron_Agent.pdf")))
        menu_help.addAction(act_open_diagram_pdf)

        act_open_sosanh = QAction("📊 Xem Báo Cáo Đối Sánh Toàn Diện Thị Trường (sosanh.md)", self)
        act_open_sosanh.triggered.connect(lambda: self.open_markdown_doc_external("sosanh.md"))
        menu_help.addAction(act_open_sosanh)

        act_open_thongtin = QAction("📝 Xem Báo Cáo Nâng Cấp Hệ Thống (thong_tin_nang_cap.md)", self)
        act_open_thongtin.triggered.connect(lambda: self.open_markdown_doc_external("thong_tin_nang_cap.md"))
        menu_help.addAction(act_open_thongtin)
        
        menu_help.addSeparator()
        
        act_about = QAction("&Giới Thiệu PTA FlowRegime Studio...", self)
        act_about.triggered.connect(self.open_about_dialog)
        menu_help.addAction(act_about)
        
        # TOOLBAR CHÍNH
        toolbar = self.addToolBar("Quick Actions")
        toolbar.setIconSize(QSize(20, 20))
        
        btn_tb_open = QPushButton("📂 Mở Tệp")
        btn_tb_open.clicked.connect(self.browse_single_file)
        toolbar.addWidget(btn_tb_open)
        
        btn_tb_folder = QPushButton("📁 Chọn Thư Mục")
        btn_tb_folder.clicked.connect(self.browse_data_folder)
        toolbar.addWidget(btn_tb_folder)

        btn_tb_1000 = QPushButton("📚 Kho 1.000 Data")
        btn_tb_1000.setStyleSheet("font-weight: bold; color: #a855f7;")
        btn_tb_1000.clicked.connect(self.open_1000_datasets_folder)
        toolbar.addWidget(btn_tb_1000)
        
        btn_tb_run = QPushButton("⚡ Chạy Phân Tích (F5)")
        btn_tb_run.setObjectName("btn_success")
        btn_tb_run.clicked.connect(self.reanalyze_current_file)
        toolbar.addWidget(btn_tb_run)
        
        btn_tb_batch = QPushButton("⏩ Chạy Hàng Loạt (F6)")
        btn_tb_batch.clicked.connect(self.run_batch_analysis)
        toolbar.addWidget(btn_tb_batch)

        btn_tb_res_in = QPushButton("⚙️ Thông Số Vỉa (F7)")
        btn_tb_res_in.clicked.connect(self.open_reservoir_inputs_dialog)
        toolbar.addWidget(btn_tb_res_in)
        
        btn_tb_nodal = QPushButton("🛢️ Nodal & Gas Lift (F9)")
        btn_tb_nodal.setStyleSheet("font-weight: bold; color: #38bdf8;")
        btn_tb_nodal.clicked.connect(self.open_production_studio)
        toolbar.addWidget(btn_tb_nodal)

        self.btn_tb_3d = QPushButton("🧊 Vỉa 3D (F10)")
        self.btn_tb_3d.setObjectName("btn_tb_3d")
        self.btn_tb_3d.clicked.connect(lambda: self.open_3d_reservoir_viewer())
        toolbar.addWidget(self.btn_tb_3d)

        btn_tb_export = QPushButton("🚀 Xuất Đa Định Dạng (Ctrl+E)")
        btn_tb_export.setObjectName("btn_warning")
        btn_tb_export.clicked.connect(self.open_export_dialog)
        toolbar.addWidget(btn_tb_export)
        
        btn_tb_excel = QPushButton("📊 Xuất Excel Kiểm Thử")
        btn_tb_excel.setStyleSheet("font-weight: bold; background-color: #065f46; color: #34d399;")
        btn_tb_excel.clicked.connect(self.quick_export_excel)
        toolbar.addWidget(btn_tb_excel)
        
        toolbar.addSeparator()

        self.btn_tb_gemma = QPushButton("✨ Trợ lý Gemma 4 26B")
        self.btn_tb_gemma.setCheckable(True)
        self.btn_tb_gemma.setStyleSheet("font-weight: bold; color: #34d399; border: 1px solid #10b981;")
        self.btn_tb_gemma.clicked.connect(self.toggle_gemma_dock)
        toolbar.addWidget(self.btn_tb_gemma)

        btn_tb_theme = QPushButton("🌓 Dark/Light")
        btn_tb_theme.setObjectName("btn_secondary")
        btn_tb_theme.clicked.connect(self.toggle_theme)
        toolbar.addWidget(btn_tb_theme)
        
        # Telemetry Badge hiển thị linh kiện trên Toolbar
        toolbar.addWidget(QLabel("   "))
        self.lbl_hw_badge = QLabel(f"⚡ [{str(self.device).upper()}] {self.hw_info['gpu_name'] if self.hw_info['has_cuda'] else 'Multi-Core CPU'}")
        self.lbl_hw_badge.setStyleSheet("color: #38bdf8; font-weight: bold; background: #0f172a; padding: 4px 10px; border: 1px solid #334155; border-radius: 4px;")
        toolbar.addWidget(self.lbl_hw_badge)

    def init_main_ui(self):
        """Khởi tạo bố cục chính 3 cột phân vùng linh hoạt với QSplitter."""
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # ==================== CỘT TRÁI: DATA INGESTION & EXPLORER ====================
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(6, 6, 6, 6)
        left_layout.setSpacing(8)
        
        # Tab Explorer: Thư Mục vs Universal Viewer
        self.left_tabs = QTabWidget()
        
        # Tab 1: Folder Data Browser
        tab_folder = QWidget()
        f_layout = QVBoxLayout(tab_folder)
        f_layout.setContentsMargins(4, 4, 4, 4)
        
        f_top = QHBoxLayout()
        self.lbl_folder_path = QLabel(f"📁 {os.path.basename(self.current_folder)}")
        self.lbl_folder_path.setStyleSheet("font-weight: bold; color: #38bdf8;")
        f_top.addWidget(self.lbl_folder_path, stretch=1)
        btn_chg_folder = QPushButton("Đổi...")
        btn_chg_folder.setObjectName("btn_secondary")
        btn_chg_folder.clicked.connect(self.browse_data_folder)
        f_top.addWidget(btn_chg_folder)
        f_layout.addLayout(f_top)
        
        self.txt_filter = QLineEdit()
        self.txt_filter.setPlaceholderText("🔍 Tìm nhanh tệp trong thư mục...")
        self.txt_filter.textChanged.connect(self.filter_file_list)
        f_layout.addWidget(self.txt_filter)
        
        self.file_list_widget = QListWidget()
        self.file_list_widget.itemClicked.connect(self.on_file_selected_from_list)
        f_layout.addWidget(self.file_list_widget)
        
        btn_run_folder = QPushButton("⏩ Phân Tích Toàn Bộ Thư Mục")
        btn_run_folder.setObjectName("btn_success")
        btn_run_folder.clicked.connect(self.run_batch_analysis)
        f_layout.addWidget(btn_run_folder)
        
        self.left_tabs.addTab(tab_folder, "📁 Thư Mục Dữ Liệu")
        
        # Tab 2: Universal File Viewer
        self.universal_viewer = UniversalFileViewerWidget()
        self.universal_viewer.data_ready_for_analysis.connect(self.on_universal_viewer_analysis_requested)
        self.left_tabs.addTab(self.universal_viewer, "🔍 Trình Xem Tệp Phổ Quát")
        
        left_layout.addWidget(self.left_tabs, stretch=1)
        
        # Bảng điều chỉnh tham số Bourdet
        grp_param = QGroupBox("Tham Số Làm Mịn Bourdet")
        p_layout = QVBoxLayout(grp_param)
        
        h_slider = QHBoxLayout()
        h_slider.addWidget(QLabel("Hệ số L:"))
        self.slider_L = QSlider(Qt.Orientation.Horizontal)
        self.slider_L.setRange(5, 50)
        self.slider_L.setValue(int(self.config.get('bourdet_smoothing_L', 0.25) * 100))
        self.slider_L.valueChanged.connect(self.on_slider_L_changed)
        h_slider.addWidget(self.slider_L)
        self.lbl_L_val = QLabel(f"{self.slider_L.value() / 100:.2f}")
        self.lbl_L_val.setStyleSheet("font-weight: bold; color: #f59e0b;")
        h_slider.addWidget(self.lbl_L_val)
        p_layout.addLayout(h_slider)

        self.chk_attention = QCheckBox("🔥 Bản đồ chú ý Transformer-1D (hỗ trợ soi xét)")
        self.chk_attention.setChecked(True)
        self.chk_attention.setStyleSheet("font-weight: bold; color: #f59e0b;")
        self.chk_attention.stateChanged.connect(self.on_toggle_attention_heatmap)
        p_layout.addWidget(self.chk_attention)

        self.chk_show_raw_neg = QCheckBox("🔍 Hiển thị Raw vs Processed & Đạo hàm âm (Δp' ≤ 0)")
        self.chk_show_raw_neg.setChecked(True)
        self.chk_show_raw_neg.setStyleSheet("font-weight: bold; color: #38bdf8;")
        self.chk_show_raw_neg.stateChanged.connect(self._on_toggle_raw_overlay)
        p_layout.addWidget(self.chk_show_raw_neg)
        
        left_layout.addWidget(grp_param)
        
        main_splitter.addWidget(left_widget)
        
        # ==================== CỘT GIỮA: INTERACTIVE MATPLOTLIB CANVAS ====================
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(6, 6, 6, 6)
        center_layout.setSpacing(4)
        
        # Tạo Canvas Matplotlib Native Tăng Tốc Phần Cứng & Thước Đo Độ Dốc Ảo
        self.canvas = InteractivePTACanvas(center_widget, theme=self.current_theme)
        self.fig = self.canvas.fig
        self.toolbar = NavigationToolbar2QT(self.canvas, center_widget)
        self.canvas.toolbar = self.toolbar
        self.canvas.cursor_position_signal.connect(self.on_cursor_position)
        self.canvas.slope_measured_signal.connect(self.on_slope_measured)
        
        center_layout.addWidget(self.toolbar)
        self.lbl_assumption_banner = QLabel("")
        self.lbl_assumption_banner.setWordWrap(True)
        self.lbl_assumption_banner.setStyleSheet("background-color: #78350f; color: #fef3c7; padding: 4px 8px; border-radius: 4px; font-size: 11px;")
        self.lbl_assumption_banner.setVisible(False)
        center_layout.addWidget(self.lbl_assumption_banner)
        center_layout.addWidget(self.canvas, stretch=1)
        
        main_splitter.addWidget(center_widget)
        
        # ==================== CỘT PHẢI: DIAGNOSTICS, PHYSICS & AI REPORT ====================
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(4, 4, 4, 4)
        right_layout.setSpacing(6)
        
        self.right_tabs = QTabWidget()
        
        # ---------------- TAB 1: CHẨN ĐOÁN FLOW REGIME & KỸ SƯ ----------------
        tab1_widget = QWidget()
        tab1_layout = QVBoxLayout(tab1_widget)
        tab1_layout.setContentsMargins(4, 4, 4, 4)
        tab1_layout.setSpacing(8)
        
        # Thẻ 1: Kết Quả Đa Tác Tử
        grp_ai = QGroupBox("Kết Quả Nhận Diện Đa Tác Tử (AI Consensus)")
        ai_layout = QVBoxLayout(grp_ai)
        
        self.lbl_dominant = QLabel("Chế Độ Chủ Đạo: --")
        self.lbl_dominant.setStyleSheet("font-size: 15px; font-weight: bold; color: #10b981;")
        ai_layout.addWidget(self.lbl_dominant)
        
        self.lbl_confidence = QLabel("Độ Tin Cậy: --")
        self.lbl_confidence.setStyleSheet("font-weight: bold; color: #38bdf8;")
        ai_layout.addWidget(self.lbl_confidence)
        
        self.lbl_weights_info = QLabel("Trọng Số Thích Nghi: R = -- | T = --\nShannon Entropy: H_R = -- | H_T = --")
        self.lbl_weights_info.setStyleSheet("font-size: 11px; color: #94a3b8;")
        ai_layout.addWidget(self.lbl_weights_info)
        
        # Thanh xác suất 8 chế độ
        self.prob_bars = {}
        for r in FLOW_REGIMES:
            row = QHBoxLayout()
            lbl = QLabel(f"{r}:")
            lbl.setFixedWidth(130)
            pbar = QProgressBar()
            pbar.setRange(0, 100)
            pbar.setValue(0)
            pbar.setFixedHeight(14)
            row.addWidget(lbl)
            row.addWidget(pbar)
            ai_layout.addLayout(row)
            self.prob_bars[r] = pbar
            
        tab1_layout.addWidget(grp_ai)
        
        # Thẻ 2: Đối Chiếu Kỹ Sư Thử Vỉa Ground Truth
        grp_eng = QGroupBox("Đối Chiếu Kỹ Sư Thử Vỉa (Ground Truth)")
        eng_layout = QVBoxLayout(grp_eng)
        
        self.lbl_eng_model = QLabel("Mô Hình Vỉa: --")
        self.lbl_eng_model.setStyleSheet("font-weight: bold; color: #f59e0b;")
        self.lbl_eng_model.setWordWrap(True)
        eng_layout.addWidget(self.lbl_eng_model)
        
        self.lbl_eng_regimes = QLabel("Kỹ Sư Xác Định: --")
        self.lbl_eng_regimes.setStyleSheet("color: #e2e8f0;")
        eng_layout.addWidget(self.lbl_eng_regimes)
        
        self.lbl_match_status = QLabel("Độ Khớp Kỹ Sư - AI: --")
        self.lbl_match_status.setStyleSheet("font-size: 13px; font-weight: bold; color: #38bdf8;")
        eng_layout.addWidget(self.lbl_match_status)
        
        self.lbl_eng_notes = QLabel("Ghi chú: --")
        self.lbl_eng_notes.setStyleSheet("font-size: 11px; color: #94a3b8; font-style: italic;")
        self.lbl_eng_notes.setWordWrap(True)
        eng_layout.addWidget(self.lbl_eng_notes)
        tab1_layout.addWidget(grp_eng)

        # Thẻ 3: Tương Tác Chuyên Gia & Active Learning
        grp_override = QGroupBox("Tương Tác Chuyên Gia (Human-in-the-Loop)")
        override_layout = QVBoxLayout(grp_override)
        self.btn_manual_override = QPushButton("✏️ Kỹ Sư Ghi Đè Nhãn (Manual Override) & Active Learning")
        self.btn_manual_override.setStyleSheet("font-weight: bold; padding: 6px; background-color: #0284c7; color: white;")
        self.btn_manual_override.clicked.connect(self.open_manual_override_dialog)
        override_layout.addWidget(self.btn_manual_override)
        tab1_layout.addWidget(grp_override)

        tab1_layout.addStretch()
        self.right_tabs.addTab(tab1_widget, "🤖 Flow Regime")
        
        # ---------------- TAB 2: THÔNG SỐ VỈA VẬT LÝ & AI REPORT ----------------
        tab2_widget = QWidget()
        tab2_layout = QVBoxLayout(tab2_widget)
        tab2_layout.setContentsMargins(4, 4, 4, 4)
        tab2_layout.setSpacing(6)
        
        # Bảng Thông số vỉa vật lý
        grp_physics = QGroupBox("Thông Số Động Học Vỉa (Physics-Informed)")
        p_vbox = QVBoxLayout(grp_physics)
        self.table_physics = QTableWidget(10, 2)
        self.table_physics.setHorizontalHeaderLabels(["Thông Số Kỹ Thuật", "Giá Trị Ước Tính"])
        self.table_physics.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table_physics.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table_physics.verticalHeader().setVisible(False)
        self.table_physics.setAlternatingRowColors(True)
        self.table_physics.setFixedHeight(210)
        p_vbox.addWidget(self.table_physics)
        tab2_layout.addWidget(grp_physics)
        
        # Bảng phân đoạn timeline
        grp_timeline = QGroupBox("Phân Đoạn Tiến Trình Thời Gian (Timeline)")
        tl_vbox = QVBoxLayout(grp_timeline)
        self.table_timeline = QTableWidget(3, 3)
        self.table_timeline.setHorizontalHeaderLabels(["Chế Độ", "Pha", "Thời Gian (hr)"])
        self.table_timeline.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table_timeline.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table_timeline.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table_timeline.verticalHeader().setVisible(False)
        self.table_timeline.setFixedHeight(105)
        tl_vbox.addWidget(self.table_timeline)
        tab2_layout.addWidget(grp_timeline)
        
        # Textbox AI Executive Summary
        grp_summary = QGroupBox("Nhận Định Chuyên Gia AI Toàn Diện")
        sum_vbox = QVBoxLayout(grp_summary)
        self.txt_ai_summary = QTextEdit()
        self.txt_ai_summary.setReadOnly(True)
        self.txt_ai_summary.setPlaceholderText("Đoạn tóm tắt nhận định kỹ thuật mỏ sẽ tự động xuất hiện sau khi phân tích...")
        self.txt_ai_summary.setStyleSheet("color: #38bdf8; font-size: 11px; padding: 6px;")
        self.txt_ai_summary.setFixedHeight(120)
        sum_vbox.addWidget(self.txt_ai_summary)
        tab2_layout.addWidget(grp_summary)
        tab2_layout.addStretch()
        
        self.right_tabs.addTab(tab2_widget, "⚡ Đặc Trưng Vỉa & AI")
        
        # ---------------- TAB 3: XUẤT BÁO CÁO ----------------
        tab3_widget = QWidget()
        tab3_layout = QVBoxLayout(tab3_widget)
        tab3_layout.setContentsMargins(4, 4, 4, 4)
        tab3_layout.setSpacing(8)
        
        grp_action = QGroupBox("Xuất Báo Cáo & Dữ Liệu")
        act_layout = QVBoxLayout(grp_action)
        
        btn_universal_export = QPushButton("🚀 Xuất Kết Quả Đa Định Dạng (Ctrl+E)")
        btn_universal_export.setObjectName("btn_warning")
        btn_universal_export.clicked.connect(self.open_export_dialog)
        act_layout.addWidget(btn_universal_export)
        
        btn_excel_report = QPushButton("📊 Xuất File Excel Kiểm Thử Kỹ Sư (Data & Plot)")
        btn_excel_report.setStyleSheet("font-weight: bold; background-color: #065f46; color: #34d399;")
        btn_excel_report.clicked.connect(self.quick_export_excel)
        act_layout.addWidget(btn_excel_report)
        
        btn_pdf_report = QPushButton("📄 Xuất Nhanh Báo Cáo PDF Học Thuật")
        btn_pdf_report.clicked.connect(self.quick_export_pdf)
        act_layout.addWidget(btn_pdf_report)
        
        btn_save_plot = QPushButton("🖼️ Lưu Ảnh Đồ Thị Bourdet (Ctrl+S)")
        btn_save_plot.clicked.connect(self.quick_save_plot)
        act_layout.addWidget(btn_save_plot)
        
        tab3_layout.addWidget(grp_action)
        tab3_layout.addStretch()
        self.right_tabs.addTab(tab3_widget, "📊 Xuất Báo Cáo")
        
        right_layout.addWidget(self.right_tabs)
        main_splitter.addWidget(right_widget)
        
        # Tỷ lệ phân bổ 3 cột: Cột trái (320px), Cột giữa (680px), Cột phải (380px)
        main_splitter.setSizes([340, 720, 360])
        self.setCentralWidget(main_splitter)

        # Khung Trợ lý Hội thoại Offline Gemma 4 26B A4B bên phải (ẩn mặc định cho tới khi người dùng bật)
        self.gemma_chat_dock = GemmaChatDock(
            server_manager=self.gemma_server_manager,
            copilot=self.gemma_copilot,
            plot_capture_cb=self.capture_current_plot_base64,
            theme=self.current_theme,
            parent=self,
        )
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.gemma_chat_dock)
        self.gemma_chat_dock.visibilityChanged.connect(self._sync_gemma_button_state)
        self.gemma_chat_dock.request_3d_view_signal.connect(self.open_3d_reservoir_viewer)
        self.gemma_chat_dock.hide()
        
        # Nạp danh sách tệp ban đầu
        self.refresh_folder_file_list()

    def init_status_bar(self):
        """Khởi tạo thanh trạng thái đa năng."""
        statusbar = self.statusBar()
        
        self.status_msg = QLabel("🟢 Sẵn Sàng")
        statusbar.addWidget(self.status_msg, stretch=1)
        
        self.status_cursor = QLabel("t = -- | Δp = -- | Δp' = --")
        self.status_cursor.setStyleSheet("color: #38bdf8;")
        statusbar.addPermanentWidget(self.status_cursor)
        
        self.status_slope = QLabel("📏 Độ dốc m: --")
        self.status_slope.setStyleSheet("font-weight: bold; color: #f59e0b;")
        statusbar.addPermanentWidget(self.status_slope)
        
        self.status_latency = QLabel("Latency: -- ms")
        statusbar.addPermanentWidget(self.status_latency)
        
        self.status_hw = QLabel(f"Linh Kiện: {str(self.device).upper()}")
        self.status_hw.setStyleSheet("font-weight: bold; color: #10b981;")
        statusbar.addPermanentWidget(self.status_hw)

        # Chỉ báo xác thực chữ ký số bản quyền BabyLeeSiniuchi (không dùng inline hex QSS)
        try:
            from src.utils.digital_signature import verify_project_signature
            from src.utils.paths import get_project_root

            sig_res = verify_project_signature(get_project_root())
            sig_ok = bool(sig_res.get("valid"))
            sig_fp = sig_res.get("key_fingerprint", "N/A")
            sig_msg = sig_res.get("message", "")
        except Exception as sig_exc:
            sig_ok = False
            sig_fp = "ERR"
            sig_msg = str(sig_exc)
        self.status_copyright = QLabel("🔐 © BabyLeeSiniuchi" if sig_ok else "⚠️ © BabyLeeSiniuchi (Unverified)")
        self.status_copyright.setObjectName("status_copyright_ok" if sig_ok else "status_copyright_warn")
        self.status_copyright.setToolTip(f"KeyID: {sig_fp} | {sig_msg}")
        statusbar.addPermanentWidget(self.status_copyright)

    # ==================== CÁC HÀM XỬ LÝ DỮ LIỆU & PHÂN TÍCH ====================
    def refresh_folder_file_list(self):
        """Quét và làm mới danh sách mọi tệp thử vỉa hợp lệ (CSV/TSV/TXT/DAT/LAS/XLSX/XLS/JSON/PARQUET) trong thư mục hiện tại."""
        self.file_list_widget.clear()
        if not os.path.exists(self.current_folder):
            return
            
        self.lbl_folder_path.setText(f"📁 {os.path.basename(self.current_folder)}")
        files = []
        for ext in SUPPORTED_WELLTEST_EXTS:
            files.extend(glob.glob(os.path.join(self.current_folder, f"*{ext}")))
        files = sorted(set(files))
        
        for f in files:
            fname = os.path.basename(f)
            icon_tag = "📊" if fname.lower().endswith(('.xlsx', '.xls')) else "📄"
            item = QListWidgetItem(f"{icon_tag} {fname}")
            item.setData(Qt.ItemDataRole.UserRole, f)
            self.file_list_widget.addItem(item)
            
    def filter_file_list(self, query):
        """Lọc danh sách file theo chuỗi tìm kiếm."""
        q = query.lower().strip()
        for i in range(self.file_list_widget.count()):
            item = self.file_list_widget.item(i)
            item.setHidden(q not in item.text().lower())

    def on_file_selected_from_list(self, item):
        """Khi người dùng nhấp chọn 1 file từ danh sách thư mục."""
        fpath = item.data(Qt.ItemDataRole.UserRole)
        if fpath and os.path.exists(fpath):
            self.load_and_analyze_file(fpath)

    def browse_single_file(self):
        """Hộp thoại chọn 1 tệp dữ liệu thử vỉa đơn lẻ."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Mở Tệp Dữ Liệu Thử Vỉa", self.current_folder,
            "Dữ Liệu Thử Vỉa (*.csv *.tsv *.txt *.dat *.prn *.las *.xlsx *.xls *.json *.parquet);;Mọi Tệp (*.*)"
        )
        if path:
            self.load_and_analyze_file(path)

    def browse_data_folder(self):
        """Hộp thoại duyệt chọn thư mục chứa dữ liệu."""
        folder = QFileDialog.getExistingDirectory(self, "Chọn Thư Mục Chứa Dữ Liệu Thử Vỉa", self.current_folder)
        if folder:
            self.current_folder = folder
            self.refresh_folder_file_list()

    def on_universal_viewer_analysis_requested(self, fpath, df):
        """Khi người dùng bấm 'Phân Tích Thử Vỉa Ngay' từ Trình xem tệp phổ quát."""
        self.load_and_analyze_file(fpath)
        self.left_tabs.setCurrentIndex(0)

    def on_slider_L_changed(self, val):
        """Khi người dùng kéo thanh trượt làm mịn Bourdet: cập nhật hiển thị tức thì và debounce 220ms tránh xung đột QThread."""
        l_float = val / 100.0
        self.lbl_L_val.setText(f"{l_float:.2f}")
        if self.current_filepath:
            self.slider_debounce_timer.start()

    def _on_slider_debounced_apply(self):
        """Thực thi phân tích lại sau khi người dùng dừng kéo thanh trượt."""
        if self.current_filepath:
            self.load_and_analyze_file(self.current_filepath, L_factor=self.slider_L.value() / 100.0)

    def reanalyze_current_file(self):
        """Chạy lại phân tích tệp hiện tại (F5)."""
        if self.current_filepath:
            self.load_and_analyze_file(self.current_filepath, L_factor=self.slider_L.value() / 100.0)

    def _cleanup_worker(self, worker):
        """Giải phóng tham chiếu QThread an toàn sau khi tiến trình kết thúc hoàn toàn."""
        if worker in self._active_workers:
            self._active_workers.remove(worker)
        worker.deleteLater()

    def load_and_analyze_file(self, filepath, L_factor=None):
        """Bắt đầu luồng phân tích ngầm tệp dữ liệu an toàn đa luồng (không ghi đè QThread đang chạy)."""
        if L_factor is None:
            L_factor = self.slider_L.value() / 100.0
            
        self.current_filepath = filepath
        self.add_recent_file(filepath)
        self.status_msg.setText(f"⏳ Đang phân tích: {os.path.basename(filepath)}...")
        
        self._analysis_seq += 1
        req_id = self._analysis_seq
        worker = AnalysisWorker(
            filepath, L_factor=L_factor, device=self.device,
            coordinator=self.coordinator, reservoir_inputs=self.reservoir_inputs,
            request_id=req_id
        )
        self._active_workers.append(worker)
        self.worker = worker
        worker.finished_signal.connect(self.on_analysis_finished)
        worker.error_signal.connect(self.on_analysis_error)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        worker.start()

    def on_analysis_finished(self, data):
        """Khi luồng phân tích ngầm hoàn tất thành công (chỉ hiển thị yêu cầu mới nhất)."""
        req_id = data.get('request_id', 0)
        if req_id > 0 and req_id < self._analysis_seq:
            return
        self.current_diagnostic_data = data
        self.status_msg.setText(f"✅ Hoàn tất: {data['file_name']}")
        self.status_latency.setText(f"Latency: {data['latency_ms']} ms")
        self.status_hw.setText(f"Linh Kiện: {data['device_used'].upper()}")
        
        # Cập nhật Card AI
        self.lbl_dominant.setText(f"Chế Độ Chủ Đạo: {data['dominant_regime']}")
        self.lbl_confidence.setText(f"Độ Tin Cậy: {data['conf_level']} ({data['agreement_score']:.1f}%) | {data.get('ood_flag_label', '')}")
        warnings_list = data.get('warnings') or []
        if warnings_list:
            self.lbl_assumption_banner.setText("⚠️ " + "  |  ".join(warnings_list))
            self.lbl_assumption_banner.setVisible(True)
        else:
            self.lbl_assumption_banner.setVisible(False)
        w = data['weight_info']
        w_r = w.get('resnet', 0.30)
        w_t = w.get('transformer', 0.35)
        w_m = w.get('mamba', 0.20)
        w_k = w.get('kan', 0.15)
        h_r = w.get('entropy_resnet', 0.0)
        h_t = w.get('entropy_transformer', 0.0)
        h_m = w.get('entropy_mamba', 0.0)
        h_k = w.get('entropy_kan', 0.0)
        self.lbl_weights_info.setText(
            f"Trọng Số Thích Nghi (Quad-Agent): R={w_r:.2f} | T={w_t:.2f} | M={w_m:.2f} | K={w_k:.2f}\n"
            f"Shannon Entropy: H_R={h_r:.3f} | H_T={h_t:.3f} | H_M={h_m:.3f} | H_K={h_k:.3f}"
        )
        for r, pbar in self.prob_bars.items():
            prob_pct = int(round(data['consensus_probs'].get(r, 0.0) * 100))
            pbar.setValue(prob_pct)
            
        # Cập nhật Card Kỹ Sư Ground Truth
        c_info = data['comp_info']
        self.lbl_eng_model.setText(f"Mô Hình Vỉa: {data['eng_model']}")
        self.lbl_eng_regimes.setText(f"Kỹ Sư Xác Định: [{', '.join(data['eng_regimes'])}]")
        self.lbl_match_status.setText(f"Độ Khớp Kỹ Sư - AI: {c_info['jaccard_similarity_pct']}% ({c_info['status_code']})")
        self.lbl_eng_notes.setText(f"Ghi Chú Kỹ Sư: {data['eng_notes']}")
        
        # Cập nhật Tab 2: Thông số vỉa vật lý (Physics-Informed + 95% CI UQ + Superposition + Continual Learning)
        params = data.get('physics_parameters', {})
        cl_info = data.get('continual_learning_info', {})
        kh_ci = params.get('kh_ci95', (params.get('kh', 'N/A'), params.get('kh', 'N/A')))
        k_ci = params.get('k_ci95', (params.get('k', 'N/A'), params.get('k', 'N/A')))
        skin_ci = params.get('skin_ci95', (params.get('skin', 'N/A'), params.get('skin', 'N/A')))
        cd_ci = params.get('cd_ci95', (params.get('dimensionless_storage_CD', 'N/A'), params.get('dimensionless_storage_CD', 'N/A')))
        r_inv_ci = params.get('r_inv_ci95', (params.get('radius_of_investigation_ft', 'N/A'), params.get('radius_of_investigation_ft', 'N/A')))
        phase_seg_status = "Phát hiện & Bảo toàn (Fair/Hegeman)" if params.get('phase_redistribution_detected', False) else "Bình thường (Đơn điệu chuẩn)"
        param_rows = [
            ("Độ dẫn vỉa kh [70.6 ln t_e / 162.6 log10 t_e]", f"{params.get('kh', 'N/A')} mD.ft [{kh_ci[0]} - {kh_ci[1]}]" if isinstance(kh_ci, (list, tuple)) else f"{params.get('kh', 'N/A')} mD.ft (CI: thiếu điểm bình nguyên)"),
            ("Độ thấm hiệu dụng k (hệ đơn vị: " + str(params.get('unit_system_input', 'Field')) + ")", f"{params.get('k', 'N/A')} mD [{k_ci[0]} - {k_ci[1]}]" if isinstance(k_ci, (list, tuple)) else f"{params.get('k', 'N/A')} mD"),
            ("Hệ số Skin S (ngoại suy IARF 1 hr)", f"{params.get('skin', 'N/A')} [{skin_ci[0]} - {skin_ci[1]}]" if isinstance(skin_ci, (list, tuple)) else f"{params.get('skin', 'N/A')}"),
            ("Bán kính giếng r_wa", f"{params.get('apparent_wellbore_radius_ft', 'N/A')} ft"),
            ("Tích trữ giếng C", f"{params.get('wellbore_storage_bbl_psi', 'N/A')} bbl/psi"),
            ("Hệ số C_D (95% CI)", f"{params.get('dimensionless_storage_CD', 'N/A')} [{cd_ci[0]} - {cd_ci[1]}]" if isinstance(cd_ci, (list, tuple)) else f"{params.get('dimensionless_storage_CD', 'N/A')} (CI: thiếu điểm bình nguyên)"),
            ("Bán kính dò tìm r_inv (95% CI)", f"{params.get('radius_of_investigation_ft', 'N/A')} ft [{r_inv_ci[0]} - {r_inv_ci[1]}] ({params.get('radius_of_investigation_m', 'N/A')} m)" if isinstance(r_inv_ci, (list, tuple)) else f"{params.get('radius_of_investigation_ft', 'N/A')} ft ({params.get('radius_of_investigation_m', 'N/A')} m)"),
            ("Cự ly đứt gãy / Nứt nẻ L_f", f"{params.get('fracture_half_length_ft', 'N/A')} ft" if params.get('fracture_half_length_ft') else "N/A"),
            ("Tỷ số nứt nẻ omega", f"{params.get('storativity_ratio_omega', 'N/A')}" if params.get('storativity_ratio_omega') else "N/A"),
            ("Giao lưu lambda", f"{params.get('interporosity_flow_lambda', 'N/A')}" if params.get('interporosity_flow_lambda') else "N/A"),
            ("Độ bất định tương đối UQ (±%)", f"±{params.get('relative_uncertainty_pct', 'N/A')}%"),
            ("Thời gian tương đương Agarwal max", f"{params.get('agarwal_equivalent_time_max_hr', 'N/A')} hr"),
            ("Tỷ số thời gian Horner min", f"{params.get('horner_time_ratio_min', 'N/A')}"),
            ("Bảo vệ phân tách pha (Phase Guard)", phase_seg_status),
            ("Bán kính tương đương Peaceman r_o", f"{params.get('peaceman_equivalent_radius_ro_ft', 'N/A')} ft" if params.get('peaceman_equivalent_radius_ro_ft') else "N/A (CMG/Petrel)"),
            ("Hệ số dẫn truyền giếng ECLIPSE T_w", f"{params.get('eclipse_well_transmissibility_Tw', 'N/A')} cP.rb/psi.d" if params.get('eclipse_well_transmissibility_Tw') else "N/A (Petrel/ECLIPSE)"),
            ("Hệ số biến dị Dykstra-Parsons V_DP", f"{params.get('dykstra_parsons_V_DP', 'N/A')}" if params.get('dykstra_parsons_V_DP') else "N/A"),
            ("CMG Kazemi Hệ số hình dạng nứt nẻ sigma", f"{params.get('cmg_kazemi_sigma_ft2', 'N/A')} 1/ft2" if params.get('cmg_kazemi_sigma_ft2') else "N/A (CMG Dual-Perm)"),
            ("CMG Tỷ số độ thấm nứt nẻ/ma trận kappa", f"{params.get('cmg_permeability_ratio_kappa', 'N/A')}" if params.get('cmg_permeability_ratio_kappa') else "N/A"),
            ("PROSPER Hệ số giữ chất lỏng Holdup H_L", f"{params.get('prosper_liquid_holdup_HL', 'N/A')}" if params.get('prosper_liquid_holdup_HL') else "N/A (PROSPER Nodal)"),
            ("PROSPER Chế độ dòng chảy đa pha ống", f"{params.get('prosper_multiphase_flow_regime', 'N/A')}" if params.get('prosper_multiphase_flow_regime') else "N/A (Hagedorn-Brown)"),
            ("Điểm nhất quán vật lý độ dốc (Score_phys)", f"{cl_info.get('physics_score', 0.95)}"),
            ("Phân luồng Tự học Thực địa (EWC Route)", str(cl_info.get('routing_branch', 'Branch_A_Autonomous_Self_Training'))),
        ]
        self.table_physics.setRowCount(len(param_rows))
        for row_idx, (p_name, p_val) in enumerate(param_rows):
            item_name = QTableWidgetItem(p_name)
            item_val = QTableWidgetItem(str(p_val))
            item_val.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table_physics.setItem(row_idx, 0, item_name)
            self.table_physics.setItem(row_idx, 1, item_val)
            
        # Cập nhật Timeline
        timeline = data.get('timeline', {})
        if isinstance(timeline, dict) and timeline:
            tl_items = list(timeline.items())
            self.table_timeline.setRowCount(len(tl_items))
            for row_idx, (r_name, r_info) in enumerate(tl_items):
                tr = r_info.get('time_range_hours', [0.0, 0.0])
                phase = r_info.get('phase', 'Middle-time')
                self.table_timeline.setItem(row_idx, 0, QTableWidgetItem(r_name))
                self.table_timeline.setItem(row_idx, 1, QTableWidgetItem(phase))
                self.table_timeline.setItem(row_idx, 2, QTableWidgetItem(f"{tr[0]:.4f} - {tr[1]:.4f} hr"))
        else:
            self.table_timeline.setRowCount(1)
            self.table_timeline.setItem(0, 0, QTableWidgetItem("IARF"))
            self.table_timeline.setItem(0, 1, QTableWidgetItem("Middle-time"))
            self.table_timeline.setItem(0, 2, QTableWidgetItem("Chuyển tiếp vô hạn"))
            
        # Cập nhật AI Executive Summary & Nhận xét chuyên sâu từ Tác tử Chuyên gia Nhận xét (Agent thứ 5)
        rev_comm = data.get('review_commentary', {})
        if isinstance(rev_comm, dict) and rev_comm.get('full_commentary_text'):
            summary_text = rev_comm['full_commentary_text']
        else:
            summary_text = data.get('executive_summary', '')
        self.txt_ai_summary.setPlainText(summary_text)
        
        # Vẽ biểu đồ tương tác trên Canvas
        self.plot_diagnostic_figure(data)
        
        # Cập nhật dữ liệu vào data dict để dialog có thể xuất
        data['figure'] = self.fig

        # Giải phóng bộ nhớ đệm CUDA sau khi pha DL hoàn tất và đồng bộ ngữ cảnh giếng sang Gemma 4 26B
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        if getattr(self, 'gemma_chat_dock', None) is not None:
            analysis_bundle = {
                'file_name': data.get('file_name'),
                'file_path': data.get('file_path'),
                'dominant_regime': data.get('dominant_regime'),
                'detected_regimes': data.get('detected_regimes'),
                'consensus_probs': data.get('consensus_probs'),
                'weight_info': data.get('weight_info'),
                'agreement_score': data.get('agreement_score'),
                'conf_level': data.get('conf_level'),
                'physics_parameters': data.get('physics_parameters'),
                'continual_learning_info': data.get('continual_learning_info'),
                'eng_regimes': data.get('eng_regimes'),
                'eng_model': data.get('eng_model'),
                'comp_info': data.get('comp_info'),
                'executive_summary': data.get('executive_summary'),
                'review_commentary': data.get('review_commentary'),
                'auto_pta_hierarchy': data.get('auto_pta_hierarchy'),
            }
            self.gemma_chat_dock.sync_well_context(analysis_bundle)
            if self.config.get('gemma_auto_start_after_analysis', False) and self.gemma_server_manager.is_installed():
                self.gemma_chat_dock.start_engine_async()

    def on_analysis_error(self, err_msg):
        self.status_msg.setText("❌ Lỗi khi phân tích")
        QMessageBox.warning(self, "Lỗi Phân Tích Thử Vỉa", f"Không thể xử lý tệp:\n{err_msg}")

    def plot_diagnostic_figure(self, data):
        """Vẽ biểu đồ Log-Log Bourdet và phân phối xác suất trên Canvas Qt."""
        self.fig.clear()
        bg_col = '#0f172a' if self.current_theme == 'dark' else '#ffffff'
        text_col = '#f1f5f9' if self.current_theme == 'dark' else '#0f172a'
        grid_col = '#334155' if self.current_theme == 'dark' else '#e2e8f0'
        
        self.fig.patch.set_facecolor(bg_col)
        ax1, ax2 = self.fig.subplots(2, 1, gridspec_kw={'height_ratios': [1.3, 1.0]})
        self.canvas.ax_bourdet = ax1
        self.canvas.ax_probs = ax2
        
        curve = data['curve_info']
        dt_clean = curve['dt_clean']
        dp_clean = curve['dp_clean']
        t_grid = curve['t_grid']
        dp_res = curve['dp_res']
        derv_res = curve['derv_res']
        
        # 1. Đồ thị Log-Log Bourdet (Raw vs Processed + Marker Đạo Hàm Âm Δp' <= 0)
        ax1.set_facecolor(bg_col)
        show_raw_neg = getattr(self, 'show_raw_neg_overlay', True)
        if show_raw_neg and curve.get('t_raw') is not None and curve.get('dp_raw') is not None:
            ax1.loglog(curve['t_raw'], curve['dp_raw'], 'o', color='#94a3b8', alpha=0.45, markersize=3.5, label=r'Raw $\Delta p$')
            b_raw = curve.get('bourdet_raw')
            is_np = curve.get('is_nonpositive_deriv')
            if b_raw is not None and is_np is not None:
                b_raw_arr = np.asarray(b_raw, dtype=np.float64)
                np_mask = np.asarray(is_np, dtype=bool)
                pos_m = (~np_mask) & np.isfinite(b_raw_arr) & (b_raw_arr > 0)
                if np.any(pos_m):
                    ax1.loglog(np.asarray(curve['t_raw'])[pos_m], b_raw_arr[pos_m], 'x', color='#fb923c', alpha=0.7, markersize=4, label=r'Raw $\Delta p^\prime > 0$')
                if np.any(np_mask):
                    y_floor = float(max(np.min(derv_res) * 0.45, 1e-4))
                    ax1.loglog(
                        np.asarray(curve['t_raw'])[np_mask],
                        np.full(int(np.sum(np_mask)), y_floor),
                        'v', color='#f43f5e', markersize=6.5, zorder=8,
                        label=rf'Vị trí $\Delta p^\prime_{{raw}} \leq 0$ ({int(np.sum(np_mask))} điểm)'
                    )
        else:
            ax1.loglog(dt_clean, dp_clean, 'o', color='#94a3b8', alpha=0.45, markersize=3.5, label=r'Dữ liệu $\Delta p$')
        ax1.loglog(t_grid, dp_res, '.-', color='#38bdf8', linewidth=1.8, label=r'Processed $\Delta p$')
        ax1.loglog(t_grid, derv_res, '.-', color='#ef4444', linewidth=2.0, label=r'Processed Bourdet $\Delta p^\prime$')
        
        # Lớp phủ Bản đồ nhiệt chú ý Attention Heatmap (Transformer-1D)
        if getattr(self, 'show_attention_heatmap', True) and data.get('attention_weights') is not None:
            attn = np.array(data['attention_weights'], dtype=np.float64)
            if len(attn) == len(t_grid):
                a_min, a_max = attn.min(), attn.max()
                a_norm = (attn - a_min) / (a_max - a_min + 1e-12) if a_max > a_min else np.zeros_like(attn)
                ax1.scatter(
                    t_grid, derv_res,
                    c=a_norm, cmap='plasma',
                    s=25 + 85 * a_norm,
                    alpha=0.92,
                    zorder=6,
                    edgecolors='white',
                    linewidths=0.5,
                    label='Bản đồ chú ý Transformer-1D'
                )
                max_idx = int(np.argmax(attn))
                ax1.scatter([t_grid[max_idx]], [derv_res[max_idx]], s=150, facecolors='none', edgecolors='#fbbf24', linewidths=2.2, zorder=7)
                ax1.annotate(
                    'Attention Focus (tham khảo, không phải bằng chứng nhân quả)',
                    xy=(t_grid[max_idx], derv_res[max_idx]),
                    xytext=(t_grid[max_idx] * 1.4, derv_res[max_idx] * 1.55),
                    arrowprops=dict(arrowstyle="->", color='#fbbf24', lw=1.2),
                    fontsize=7.2, fontweight='bold', color='#fbbf24'
                )

        # Timeline Shading trên Bourdet plot
        timeline = data.get('timeline', {})
        if isinstance(timeline, dict):
            shade_styles = {
                'WBS': ('#38bdf8', 'Early (WBS)'),
                'IARF': ('#10b981', 'Middle (IARF)'),
                'Sealing_Fault': ('#f59e0b', 'Late (Sealing Fault)'),
                'Dual_Porosity': ('#a855f7', 'Dual Porosity Dip')
            }
            for reg, (color, label) in shade_styles.items():
                if reg in timeline:
                    tr = timeline[reg].get('time_range_hours', [])
                    if len(tr) == 2 and tr[1] > tr[0]:
                        ax1.axvspan(tr[0], tr[1], color=color, alpha=0.10, label=label)
        
        # Slopes & Bình nguyên IARF thực đo
        t_mid = 10 ** (0.5 * (np.log10(max(1e-4, t_grid[0])) + np.log10(t_grid[-1])))
        dp_mid = float(np.median(dp_res))
        iarf_y = float((data.get('physics_parameters') or {}).get('iarf_plateau_psi') or (dp_mid * 0.5))
        t_ref = np.logspace(np.log10(t_mid) - 0.7, np.log10(t_mid) + 0.7, 20)
        ax1.loglog(t_ref, dp_mid * (t_ref / t_mid) ** 1.0, '--', color='#64748b', alpha=0.6, label='Slope 1:1 (WBS/PSS)')
        ax1.loglog(t_ref, dp_mid * 0.7 * (t_ref / t_mid) ** 0.5, ':', color='#10b981', alpha=0.6, label='Slope 1:2 (Linear)')
        ax1.axhline(y=max(1e-3, iarf_y), color='#a855f7', linestyle='-.', alpha=0.65, label=f'Bình nguyên IARF ({iarf_y:.1f} psi)')
        
        ax1.set_ylabel(r'Biến thiên $\Delta p$ & $\Delta p^\prime$ (psi)', color=text_col, fontsize=9.5, fontweight='bold')
        ax1.set_title(f"PTA LOG-LOG DIAGNOSTIC: {data['file_name'].upper()}", color=text_col, fontsize=10.5, fontweight='bold')
        ax1.grid(True, which="both", ls="--", color=grid_col, alpha=0.5)
        ax1.tick_params(colors=text_col, labelsize=8.5)
        ax1.legend(loc='upper left', fontsize=7.5, facecolor=bg_col, edgecolor=grid_col, labelcolor=text_col)
        
        # 2. Phân phối xác suất 8 chế độ (4-Agent: ResNet-1D + Transformer-1D + Mamba-1D + Wavelet-KAN-1D)
        ax2.set_facecolor(bg_col)
        regimes = FLOW_REGIMES
        x_idx = np.arange(len(regimes))
        width = 0.16
        
        mamba_probs = data.get('mamba_probs') or data['consensus_probs']
        kan_probs = data.get('kan_probs') or data['consensus_probs']
        r_vals = [data['resnet_probs'].get(r, 0.0) * 100.0 for r in regimes]
        t_vals = [data['trans_probs'].get(r, 0.0) * 100.0 for r in regimes]
        m_vals = [mamba_probs.get(r, 0.0) * 100.0 for r in regimes]
        k_vals = [kan_probs.get(r, 0.0) * 100.0 for r in regimes]
        c_vals = [data['consensus_probs'].get(r, 0.0) * 100.0 for r in regimes]
        
        w_r = data['weight_info'].get('resnet', 0.30)
        w_t = data['weight_info'].get('transformer', 0.35)
        w_m = data['weight_info'].get('mamba', 0.20)
        w_k = data['weight_info'].get('kan', 0.15)
        
        ax2.bar(x_idx - 2.0*width, r_vals, width, label='ResNet-1D Expert', color='#3b82f6', alpha=0.85)
        ax2.bar(x_idx - 1.0*width, t_vals, width, label='Transformer-1D Expert', color='#8b5cf6', alpha=0.85)
        ax2.bar(x_idx, m_vals, width, label='Mamba-1D SSM Expert', color='#ec4899', alpha=0.85)
        ax2.bar(x_idx + 1.0*width, k_vals, width, label='Wavelet-KAN Expert', color='#06b6d4', alpha=0.85)
        ax2.bar(x_idx + 2.0*width, c_vals, width, label=f'Consensus ({w_r*100:.0f}%R+{w_t*100:.0f}%T+{w_m*100:.0f}%M+{w_k*100:.0f}%K)', color='#10b981', alpha=0.92)
        
        # Ngôi sao Kỹ sư Ground Truth
        for i, r in enumerate(regimes):
            if r in data['eng_regimes']:
                ax2.plot(i + 2.0*width, min(105.0, c_vals[i] + 5.0), marker='*', markersize=9, color='gold', markeredgecolor='black', markeredgewidth=0.8)
                ax2.text(i, 108.0, "KỸ SƯ", ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#f59e0b')
                
        ax2.axhline(y=50.0, color='#ef4444', linestyle='--', alpha=0.6, label='Ngưỡng nhận diện (50%)')
        ax2.set_ylabel('Xác suất (%)', color=text_col, fontsize=9.5, fontweight='bold')
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels(regimes, rotation=15, ha='right', color=text_col, fontsize=8.5, fontweight='bold')
        ax2.set_ylim(0, 120)
        ax2.grid(True, ls="--", color=grid_col, alpha=0.4, axis='y')
        ax2.tick_params(colors=text_col, labelsize=8.5)
        ax2.legend(loc='upper right', fontsize=7.5, facecolor=bg_col, edgecolor=grid_col, labelcolor=text_col)
        
        self.fig.tight_layout()
        self.canvas.draw()

    def on_canvas_mouse_move(self, event):
        """Cập nhật tọa độ chuột thời gian thực trên đồ thị."""
        if event.inaxes and event.xdata is not None and event.ydata is not None:
            self.status_cursor.setText(f"t = {event.xdata:.4e} hr | Δp = {event.ydata:.2f} psi")

    def on_cursor_position(self, t_val, p_val):
        """Cập nhật tọa độ từ tín hiệu phát ra của canvas."""
        self.status_cursor.setText(f"t = {t_val:.4e} hr | Δp = {p_val:.2f} psi")

    def on_slope_measured(self, slope_val, desc):
        """Hiển thị độ dốc log-log được đo bằng công cụ ảo."""
        self.status_slope.setText(f"📏 m = {slope_val:.2f} ({desc})")

    def on_toggle_attention_heatmap(self, state):
        """Bật/tắt hiển thị lớp phủ Attention Heatmap trên đồ thị Bourdet."""
        self.show_attention_heatmap = (state == Qt.CheckState.Checked.value or state == 2)
        if self.current_diagnostic_data:
            self.plot_diagnostic_figure(self.current_diagnostic_data)

    def _on_toggle_raw_overlay(self, state):
        """Bật/tắt hiển thị kênh raw và marker vị trí đạo hàm âm Δp' <= 0."""
        self.show_raw_neg_overlay = (state == Qt.CheckState.Checked.value or state == 2)
        if self.current_diagnostic_data:
            self.plot_diagnostic_figure(self.current_diagnostic_data)

    def open_manual_override_dialog(self):
        """Mở hộp thoại ghi đè nhãn và kích hoạt vòng lặp Active Learning."""
        if not self.current_diagnostic_data:
            QMessageBox.warning(self, "Cảnh Báo", "Chưa có dữ liệu chẩn đoán để ghi đè nhãn!")
            return
            
        current_detected = self.current_diagnostic_data.get('detected_regimes', [])
        dlg = ManualOverrideDialog(current_detected, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            selected_regimes = dlg.get_selected_regimes()
            if not selected_regimes:
                QMessageBox.warning(self, "Cảnh Báo", "Vui lòng chọn ít nhất một chế độ dòng chảy!")
                return
                
            self.status_msg.setText("⏳ Đang cập nhật trọng số Active Learning...")
            QApplication.processEvents()
            
            try:
                curve = self.current_diagnostic_data['curve_info']
                dt_clean = curve['dt_clean']
                dp_clean = curve['dp_clean']
                
                if self.coordinator is None:
                    self.coordinator = PTACoordinatorAgent(device=self.device)
                    
                # Thực hiện Active Learning Step
                updated_diag = self.coordinator.active_learning_step(
                    dt_clean, dp_clean, selected_regimes, epochs=5, lr=1e-5
                )
                
                # Cập nhật kết quả hiện tại (bao gồm cả đối chiếu Kỹ sư và bài nhận xét 5 phần của Tác tử Chuyên gia)
                mamba_details = updated_diag['agent_details'].get('mamba_expert') or {}
                kan_details = updated_diag['agent_details'].get('kan_expert') or {}
                new_detected = updated_diag['consensus_regimes'] or [updated_diag['dominant_regime']]
                new_comp = evaluate_engineer_vs_ai(selected_regimes, new_detected)

                self.current_diagnostic_data['eng_regimes'] = list(selected_regimes)
                self.current_diagnostic_data['comp_info'] = new_comp
                self.current_diagnostic_data['dominant_regime'] = updated_diag['dominant_regime']
                self.current_diagnostic_data['detected_regimes'] = new_detected
                self.current_diagnostic_data['consensus_probs'] = updated_diag['consensus_predictions']
                self.current_diagnostic_data['resnet_probs'] = updated_diag['agent_details']['resnet_expert']['predictions']
                self.current_diagnostic_data['trans_probs'] = updated_diag['agent_details']['transformer_expert']['predictions']
                self.current_diagnostic_data['mamba_probs'] = mamba_details.get('predictions', updated_diag['consensus_predictions'])
                self.current_diagnostic_data['kan_probs'] = kan_details.get('predictions', updated_diag['consensus_predictions'])
                self.current_diagnostic_data['weight_info'] = updated_diag['weight_info']
                self.current_diagnostic_data['agreement_score'] = updated_diag['agreement_score'] * 100.0
                self.current_diagnostic_data['conf_level'] = updated_diag['confidence_level']
                self.current_diagnostic_data['attention_weights'] = updated_diag.get('attention_weights')
                self.current_diagnostic_data['physics_parameters'] = updated_diag.get('physics_parameters', {})
                self.current_diagnostic_data['continual_learning_info'] = updated_diag.get('continual_learning_info', {})
                self.current_diagnostic_data['timeline'] = updated_diag.get('timeline', {})
                self.current_diagnostic_data['executive_summary'] = updated_diag.get('executive_summary', '')

                if hasattr(self.coordinator, 'review_agent'):
                    derv_interp = np.interp(
                        np.log10(np.maximum(dt_clean, 1e-8)),
                        np.log10(np.maximum(curve['t_grid'], 1e-8)),
                        curve['derv_res']
                    )
                    self.current_diagnostic_data['review_commentary'] = self.coordinator.review_agent.generate_comprehensive_review(
                        t_clean=dt_clean,
                        dp_clean=dp_clean,
                        bourdet_dp=derv_interp,
                        detected_regimes=new_detected,
                        dominant_regime=updated_diag['dominant_regime'],
                        consensus_probs=updated_diag['consensus_predictions'],
                        agent_probs={
                            'resnet': self.current_diagnostic_data['resnet_probs'],
                            'transformer': self.current_diagnostic_data['trans_probs'],
                            'mamba': self.current_diagnostic_data['mamba_probs'],
                            'kan': self.current_diagnostic_data['kan_probs'],
                        },
                        weight_info=updated_diag['weight_info'],
                        agreement_score=updated_diag['agreement_score'] * 100.0,
                        physics_params=updated_diag.get('physics_parameters', {}),
                        continual_info=updated_diag.get('continual_learning_info', {}),
                        timeline=updated_diag.get('timeline', {}),
                        comp_info=new_comp,
                        eng_regimes=list(selected_regimes),
                        eng_model=self.current_diagnostic_data.get('eng_model', ''),
                        file_name=self.current_diagnostic_data.get('file_name', '')
                    )
                else:
                    self.current_diagnostic_data['review_commentary'] = updated_diag.get('review_commentary', {})
                
                # Cập nhật giao diện (request_id = 0 để luôn áp dụng ngay)
                self.current_diagnostic_data['request_id'] = 0
                self.on_analysis_finished(self.current_diagnostic_data)
                
                QMessageBox.information(
                    self, "Thành Công (Active Learning)",
                    f"Đã ghi nhận nhãn kỹ sư [{', '.join(selected_regimes)}] thành công!\n"
                    f"Trọng số các mô hình ResNet-1D, Transformer-1D, Mamba-1D và Wavelet-KAN-1D đã được tinh chỉnh cục bộ."
                )
            except Exception as e:
                QMessageBox.critical(self, "Lỗi Active Learning", f"Quá trình tinh chỉnh gặp lỗi: {e}")

    # ==================== CÁC CHỨC NĂNG MENU & TOOLBAR ====================
    def open_export_dialog(self):
        """Mở Hộp Thoại Xuất Kết Quả Đa Định Dạng Toàn Năng (Ctrl+E)."""
        if not self.current_diagnostic_data:
            QMessageBox.warning(self, "Cảnh Báo", "Chưa có kết quả phân tích nào để xuất!")
            return
        dlg = UniversalExportDialog(self.current_diagnostic_data, self)
        dlg.exec()

    def quick_export_excel(self):
        """Xuất file Excel kiểm thử kết quả tính toán có biểu đồ native (Ctrl+Shift+E)."""
        if not self.current_diagnostic_data:
            QMessageBox.warning(self, "Cảnh Báo", "Chưa có kết quả phân tích để xuất Excel kiểm thử!")
            return
        from src.utils.excel_exporter import export_engineer_verification_workbook
        fname_stem = os.path.splitext(self.current_diagnostic_data.get('file_name', 'sample'))[0]
        default_out = os.path.join(self._get_safe_reports_dir(), f"{fname_stem}_kiem_thu.xlsx")
        out_xlsx, _ = QFileDialog.getSaveFileName(
            self, "Xuất File Excel Kiểm Thử Kỹ Sư", default_out, "Microsoft Excel (*.xlsx)"
        )
        if out_xlsx:
            try:
                export_engineer_verification_workbook(self.current_diagnostic_data, out_xlsx)
                QMessageBox.information(
                    self, "Thành Công",
                    f"Đã xuất thành công tệp Excel kiểm thử kỹ sư (kèm biểu đồ native):\n{out_xlsx}"
                )
            except Exception as e:
                QMessageBox.critical(self, "Lỗi Khi Xuất", f"Không thể xuất tệp Excel:\n{str(e)}")

    def quick_export_pdf(self):
        """Xuất nhanh báo cáo PDF phân tích chuyên sâu 5 trang kèm Tác tử Nhận xét (Ctrl+P)."""
        if not self.current_diagnostic_data:
            QMessageBox.warning(self, "Cảnh Báo", "Chưa có kết quả để xuất PDF!")
            return
        from src.utils.pdf_exporter import export_comprehensive_pdf_report
        fname_stem = os.path.splitext(self.current_diagnostic_data['file_name'])[0]
        default_pdf = os.path.join(self._get_safe_reports_dir(), f"{fname_stem}_Deep_Analysis_Report.pdf")
        out_pdf, _ = QFileDialog.getSaveFileName(
            self, "Xuất Báo Cáo PDF Phân Tích Chuyên Sâu (5 Trang - Kèm Agent Nhận Xét)", default_pdf, "Tệp PDF (*.pdf)"
        )
        if out_pdf:
            try:
                export_comprehensive_pdf_report(self.current_diagnostic_data, out_pdf)
                QMessageBox.information(
                    self, "Thành Công",
                    f"Đã xuất Báo cáo PDF Phân tích Chuyên sâu (5 Trang) thành công:\n{out_pdf}\n\n"
                    f"Báo cáo bao gồm:\n"
                    f"• Trang 1: Tổng quan chẩn đoán Quad-Agent AI & Đồ thị Log-Log Bourdet\n"
                    f"• Trang 2: Bảng định lượng 8 chế độ dòng chảy & Đồ thị Semilog / Độ dốc m(t)\n"
                    f"• Trang 3: 16 Thông số vỉa vật lý (95% CI), CMG/Petrel/PROSPER & Nhận định tóm tắt\n"
                    f"• Trang 4: Bảng trích xuất dữ liệu đo kiểm chứng & Cơ sở phương pháp luận\n"
                    f"• Trang 5: Báo cáo thẩm định & khuyến nghị kỹ thuật mỏ 5 phần từ Tác tử Chuyên gia Nhận xét (ReservoirEngineeringReviewAgent)"
                )
            except Exception as e:
                QMessageBox.critical(self, "Lỗi Khi Xuất PDF", f"Không thể xuất báo cáo PDF:\n{str(e)}")

    def quick_save_plot(self):
        """Lưu ảnh đồ thị (Ctrl+S)."""
        if not self.current_diagnostic_data:
            QMessageBox.warning(self, "Cảnh Báo", "Chưa có đồ thị để lưu!")
            return
        fname_stem = os.path.splitext(self.current_diagnostic_data['file_name'])[0]
        default_img = os.path.join(self._get_safe_reports_dir(), f"{fname_stem}_plot.png")
        out_img, _ = QFileDialog.getSaveFileName(
            self, "Lưu Ảnh Đồ Thị", default_img, "PNG (*.png);;SVG (*.svg);;JPG (*.jpg)"
        )
        if out_img:
            dpi_val = int(self.config.get('export_dpi', 300))
            self.fig.savefig(out_img, dpi=dpi_val, bbox_inches='tight')
            QMessageBox.information(self, "Thành Công", f"Đã lưu ảnh đồ thị ({dpi_val} DPI) thành công:\n{out_img}")

    def copy_plot_to_clipboard(self):
        """Sao chép hình ảnh đồ thị vào Clipboard của Windows (Ctrl+C)."""
        try:
            from PyQt6.QtGui import QImage
            # Render canvas to pixmap
            pixmap = self.canvas.grab()
            QApplication.clipboard().setPixmap(pixmap)
            self.status_msg.setText("📋 Đã sao chép ảnh đồ thị vào Clipboard!")
        except Exception as e:
            QMessageBox.warning(self, "Lỗi", f"Không thể sao chép: {e}")

    def reset_current_data(self):
        """Xóa trắng đồ thị và đặt lại giao diện."""
        self.fig.clear()
        self.canvas.draw()
        self.current_diagnostic_data = None
        self.lbl_dominant.setText("Chế Độ Chủ Đạo: --")
        self.lbl_confidence.setText("Độ Tin Cậy: --")
        self.lbl_eng_model.setText("Mô Hình Vỉa: --")
        for pbar in self.prob_bars.values():
            pbar.setValue(0)
        self.status_msg.setText("Đã đặt lại dữ liệu")

    def toggle_theme(self):
        """Chuyển đổi linh hoạt giữa Dark Theme và Light Theme."""
        app = QApplication.instance()
        if self.current_theme == 'dark':
            self.current_theme = 'light'
        else:
            self.current_theme = 'dark'
        self.canvas.theme = self.current_theme
        apply_theme(app, self.current_theme)
        if getattr(self, 'gemma_chat_dock', None) is not None:
            self.gemma_chat_dock.apply_theme_colors(self.current_theme)
        if self.current_diagnostic_data:
            self.plot_diagnostic_figure(self.current_diagnostic_data)

    def _sync_gemma_button_state(self, visible: bool):
        if hasattr(self, 'btn_tb_gemma'):
            self.btn_tb_gemma.blockSignals(True)
            self.btn_tb_gemma.setChecked(bool(visible))
            self.btn_tb_gemma.blockSignals(False)
        if hasattr(self, 'act_toggle_gemma'):
            self.act_toggle_gemma.blockSignals(True)
            self.act_toggle_gemma.setChecked(bool(visible))
            self.act_toggle_gemma.blockSignals(False)

    def toggle_gemma_dock(self):
        """Bật / Ẩn khung Trợ lý Hội thoại Gemma 4 26B A4B (Offline Copilot)."""
        if getattr(self, 'gemma_chat_dock', None) is None:
            return
        if not self.gemma_chat_dock.isHidden():
            self.gemma_chat_dock.hide()
        else:
            self.gemma_chat_dock.show()
            self.gemma_chat_dock.raise_()
            self.gemma_chat_dock.refresh_status()

    def capture_current_plot_base64(self):
        """Chụp ảnh đồ thị Log-Log Bourdet hiện tại thành chuỗi PNG base64 gửi kèm prompt Gemma 4."""
        if getattr(self, 'fig', None) is None or not self.fig.axes:
            return None
        try:
            buf = io.BytesIO()
            self.fig.savefig(buf, format='png', dpi=130, bbox_inches='tight')
            return base64.b64encode(buf.getvalue()).decode('ascii')
        except Exception:
            return None

    def toggle_fullscreen(self):
        """Bật / Tắt toàn màn hình (F11)."""
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def run_hardware_benchmark(self):
        """Chạy kiểm tra linh kiện và Benchmark tính toán (F8)."""
        self.status_msg.setText("⏳ Đang chạy Benchmark phần cứng...")
        QApplication.processEvents()
        bench = benchmark_hardware(size=2048, iterations=10)
        info = inspect_hardware()
        msg = (
            f"<b>KẾT QUẢ BENCHMARK LINH KIỆN MÁY TÍNH</b><br><br>"
            f"• <b>Linh kiện sử dụng:</b> {bench['device_name']} ({bench['device_used'].upper()})<br>"
            f"• <b>Tốc độ xử lý trung bình:</b> <b>{bench['avg_latency_ms']} ms</b> / phép tính ma trận 2048x2048<br>"
            f"• <b>Năng lực tính toán (Throughput):</b> <b>{bench['throughput_tflops']} TFLOPS</b><br>"
            f"• <b>Bộ nhớ RAM:</b> {info['ram_available_gb']} GB trống / {info['ram_total_gb']} GB tổng<br>"
        )
        if info['has_cuda']:
            msg += f"• <b>Bộ nhớ VRAM GPU:</b> {info['gpu_vram_free_gb']} GB trống / {info['gpu_vram_total_gb']} GB tổng<br>"
            msg += f"• <b>Tensor Cores TF32:</b> {'ĐÃ KÍCH HOẠT TĂNG TỐC' if info['tensor_cores_supported'] else 'Không'}<br>"
        QMessageBox.information(self, "Benchmark Phần Cứng", msg)
        self.status_msg.setText("🟢 Sẵn Sàng")

    def open_reservoir_inputs_dialog(self):
        """Mở hộp thoại tùy chỉnh thông số giếng & vỉa đầu vào (q, Bo, mu, h, phi, ct, rw, tp) - F7."""
        from src.ui.preferences_dialog import save_config
        dlg = ReservoirInputDialog(self.reservoir_inputs, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.reservoir_inputs = dlg.get_inputs()
            self.config['reservoir_inputs'] = self.reservoir_inputs
            save_config(self.config)
            if self.current_filepath:
                self.reanalyze_current_file()

    def run_batch_analysis(self):
        """Phân tích hàng loạt toàn bộ thư mục dữ liệu với thanh tiến trình có nút Hủy & Bảng Tổng Hợp (F6)."""
        if not os.path.exists(self.current_folder):
            QMessageBox.warning(self, "Lỗi", "Thư mục không tồn tại!")
            return
            
        target_files = []
        for ext in SUPPORTED_WELLTEST_EXTS:
            target_files.extend(glob.glob(os.path.join(self.current_folder, f"*{ext}")))
        target_files = sorted(set(target_files))
            
        if not target_files:
            QMessageBox.warning(self, "Thông Báo", "Không tìm thấy tệp dữ liệu thử vỉa nào trong thư mục này!")
            return
            
        confirm = QMessageBox.question(
            self, "Xác Nhận Chạy Hàng Loạt",
            f"Tìm thấy {len(target_files)} tệp dữ liệu trong thư mục:\n{self.current_folder}\n\nBạn có muốn phân tích hàng loạt không?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return
            
        progress = QProgressDialog(
            f"Đang phân tích hàng loạt trên [{str(self.device).upper()}]...",
            "Dừng Lại (Cancel)", 0, len(target_files), self
        )
        progress.setWindowTitle("Đang Phân Tích Hàng Loạt")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()
        
        batch_results = []
        L_val = self.slider_L.value() / 100.0
        if self.coordinator is None:
            self.init_coordinator_async()

        for idx, fpath in enumerate(target_files, 1):
            if progress.wasCanceled():
                break
            progress.setLabelText(f"Đang xử lý [{idx}/{len(target_files)}]: {os.path.basename(fpath)}")
            progress.setValue(idx - 1)
            QApplication.processEvents()
            try:
                worker = AnalysisWorker(
                    fpath, L_factor=L_val, device=self.device,
                    coordinator=self.coordinator, reservoir_inputs=self.reservoir_inputs
                )
                worker.finished_signal.connect(lambda r: batch_results.append(r))
                worker.run()
            except Exception:
                pass
        progress.setValue(len(target_files))
        progress.close()

        if batch_results:
            last_res = batch_results[-1]
            last_res['request_id'] = 0
            self.current_filepath = last_res.get('file_path', self.current_filepath)
            self.on_analysis_finished(last_res)
            summary_dlg = BatchSummaryDialog(batch_results, self._get_safe_reports_dir(), self)
            summary_dlg.well_selected_signal.connect(self.load_and_analyze_file)
            summary_dlg.exec()
        else:
            QMessageBox.information(self, "Thông Báo", "Không có tệp hợp lệ nào được phân tích hoàn tất.")

    def open_preferences(self):
        """Mở hộp thoại Cài đặt (Preferences) và áp dụng ngay lập tức thiết bị phần cứng / L-factor."""
        dlg = PreferencesDialog(self)
        if dlg.exec():
            self.config = load_config()
            new_device = self._resolve_configured_device()
            if str(new_device) != str(self.device):
                self.device = new_device
                self.status_hw.setText(f"Linh Kiện: {str(self.device).upper()}")
                self.lbl_hw_badge.setText(f"⚡ [{str(self.device).upper()}] {self.hw_info['gpu_name'] if (self.hw_info['has_cuda'] and 'cuda' in str(self.device)) else 'Multi-Core CPU'}")
                self.init_coordinator_async()
            self.slider_L.blockSignals(True)
            self.slider_L.setValue(int(self.config.get('bourdet_smoothing_L', 0.25) * 100))
            self.lbl_L_val.setText(f"{self.slider_L.value() / 100.0:.2f}")
            self.slider_L.blockSignals(False)
            self.gemma_server_manager.update_settings(
                port=int(self.config.get('gemma_server_port', 8080)),
                n_cpu_moe=int(self.config.get('gemma_n_cpu_moe', 21)),
                ctx_size=int(self.config.get('gemma_ctx_size', 16384)),
            )
            if getattr(self, 'gemma_chat_dock', None) is not None:
                self.gemma_chat_dock.refresh_status()
            if self.current_filepath:
                self.reanalyze_current_file()

    def open_about_dialog(self):
        """Mở hộp thoại Giới thiệu."""
        dlg = AboutDialog(self)
        dlg.exec()

    def open_production_studio(self):
        """Mở Studio Phân Tích Điểm Nút & Kỹ Thuật Khai Thác Dầu Khí (đồng bộ thông số từ giếng đang phân tích)."""
        from src.ui.production_studio import ProductionStudioDialog
        dlg = ProductionStudioDialog(self, diagnostic_data=self.current_diagnostic_data)
        dlg.exec()

    def export_onnx_models_dialog(self):
        """Xuất cả 4 mô hình sang định dạng chuẩn ONNX và lượng tử hóa INT8."""
        from src.models.onnx_exporter import export_all_trained_models, HAS_ONNX
        if not HAS_ONNX:
            QMessageBox.warning(self, "Cảnh báo", "Thư viện onnxruntime chưa được cài đặt trong môi trường!")
            return
        try:
            data_dir = get_data_dir()
            results = export_all_trained_models(weights_dir=data_dir, output_dir=os.path.join(data_dir, "onnx"))
            msg = "Đã xuất thành công các mô hình sang định dạng ONNX & INT8:\n\n"
            for k, v in results.items():
                msg += f"• {k.upper()}:\n  - FP32: {v['fp32']}\n  - INT8: {v['int8']}\n"
            QMessageBox.information(self, "Xuất Mô Hình ONNX Hoàn Tất", msg)
        except Exception as e:
            QMessageBox.critical(self, "Lỗi Xuất ONNX", f"Không thể xuất mô hình: {str(e)}")

    def open_pdf_external(self, pdf_path):
        """Mở tệp PDF học thuật bằng ứng dụng PDF mặc định của Windows."""
        if os.path.exists(pdf_path):
            os.startfile(pdf_path)
        else:
            QMessageBox.warning(self, "Không Tìm Thấy", f"Không tìm thấy tệp:\n{pdf_path}")

    def open_1000_datasets_folder(self):
        """Chuyển nhanh sang Kho 1.000 Bộ Dữ Liệu Thử Vỉa Chính Thống."""
        f1000 = os.path.join(get_project_root(), "data", "raw", "expanded_900")
        if os.path.exists(f1000):
            self.current_folder = f1000
            self.refresh_folder_file_list()
            self.status_msg.setText("📚 Đã chuyển sang Kho 1.000 Bộ Dữ Liệu Chính Thống (expanded_900)")
        else:
            QMessageBox.information(self, "Thông Báo", f"Không tìm thấy thư mục: {f1000}")

    def open_100_datasets_folder(self):
        """Chuyển nhanh sang 100 Bộ Dữ Liệu Thử Vỉa Chuẩn Quốc Tế."""
        f100 = os.path.join(get_project_root(), "data", "raw", "public_data")
        if os.path.exists(f100):
            self.current_folder = f100
            self.refresh_folder_file_list()
            self.status_msg.setText("🧪 Đã chuyển sang 100 Bộ Dữ Liệu Chuẩn Quốc Tế (public_data)")
        else:
            QMessageBox.information(self, "Thông Báo", f"Không tìm thấy thư mục: {f100}")

    def open_reports_folder(self):
        """Mở thư mục chứa báo cáo và kết quả kiểm thử phiên mới nhất."""
        rep = os.path.join(get_project_root(), "reports", "test_run_time_12")
        if not os.path.exists(rep):
            rep = os.path.join(get_project_root(), "reports", "test_run_time_11")
        if not os.path.exists(rep):
            rep = os.path.join(get_project_root(), "reports")
        if os.path.exists(rep):
            if sys.platform == 'win32':
                os.startfile(rep)
            else:
                import subprocess
                subprocess.run(["xdg-open", rep])
        else:
            QMessageBox.information(self, "Thông Báo", "Chưa tìm thấy thư mục báo cáo.")

    def open_markdown_doc_external(self, filename):
        """Mở tệp tài liệu Markdown ngoài bằng ứng dụng mặc định."""
        path = os.path.join(get_project_root(), filename)
        if os.path.exists(path):
            if sys.platform == 'win32':
                os.startfile(path)
            else:
                import subprocess
                subprocess.run(["xdg-open", path])
        else:
            QMessageBox.information(self, "Thông Báo", f"Không tìm thấy tệp: {filename}")

    def open_tutorial_guide(self):
        """Hiển thị Cẩm Nang Hướng Dẫn Sử Dụng (Tutorial) trực tiếp trong cửa sổ PyQt6 tích hợp."""
        tut_paths = [
            get_doc_path("TUTORIAL_HUONG_DAN_SU_DUNG.md"),
            get_doc_path("README_HUONG_DAN_CAI_DAT.txt")
        ]
        content = ""
        found_path = None
        for p in tut_paths:
            if os.path.exists(p):
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        content = f.read()
                    found_path = p
                    break
                except Exception:
                    pass

        if not content:
            content = (
                "# CẨM NANG HƯỚNG DẪN SỬ DỤNG PTA FLOWREGIME STUDIO\n\n"
                "1. **Mở tệp dữ liệu:** Nhấn `Ctrl+O` hoặc chọn từ danh sách thư mục bên trái.\n"
                "2. **Phân tích AI:** Nhấn `F5` để hệ thống Đa Tác Tử (ResNet-1D + Transformer-1D + Mamba-1D) chẩn đoán.\n"
                "3. **Ghi đè nhãn & Học chủ động:** Nhấn nút *Kỹ Sư Ghi Đè Nhãn (Manual Override)* ở cột phải.\n"
                "4. **Mô phỏng khai thác:** Nhấn `F9` để mở Studio Phân tích Điểm nút (Nodal), Gas Lift, Saphir, PROSPER, Topaze.\n"
                "5. **Xuất báo cáo Excel kiểm thử:** Nhấn `Ctrl+Shift+E` để xuất tệp `.xlsx` chứa 100% công thức native và biểu đồ."
            )

        dlg = QDialog(self)
        dlg.setWindowTitle("📖 Cẩm Nang Hướng Dẫn Sử Dụng - PTA FlowRegime Studio")
        dlg.resize(860, 640)
        vbox = QVBoxLayout(dlg)
        txt_view = QTextEdit(dlg)
        txt_view.setReadOnly(True)
        if found_path and found_path.endswith(".md") and hasattr(txt_view, "setMarkdown"):
            txt_view.setMarkdown(content)
        else:
            txt_view.setPlainText(content)
        vbox.addWidget(txt_view, stretch=1)

        btn_row = QHBoxLayout()
        if found_path:
            btn_ext = QPushButton("📂 Mở Tệp Bằng Trình Soạn Thảo Ngoài")
            btn_ext.clicked.connect(lambda: os.startfile(found_path) if os.path.exists(found_path) else None)
            btn_row.addWidget(btn_ext)
        btn_row.addStretch()
        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_close)
        vbox.addLayout(btn_row)
        dlg.exec()

    # ==================== QUẢN LÝ RECENT FILES & DRAG AND DROP ====================
    def add_recent_file(self, fpath):
        if fpath in self.recent_files:
            self.recent_files.remove(fpath)
        self.recent_files.insert(0, fpath)
        self.recent_files = self.recent_files[:10]
        self.update_recent_menu()

    def update_recent_menu(self):
        self.menu_recent.clear()
        if not self.recent_files:
            act_none = QAction("(Chưa có tệp nào)", self)
            act_none.setEnabled(False)
            self.menu_recent.addAction(act_none)
            return
        for f in self.recent_files:
            act = QAction(f"📄 {os.path.basename(f)}", self)
            act.setData(f)
            act.triggered.connect(lambda chk, p=f: self.load_and_analyze_file(p))
            self.menu_recent.addAction(act)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if os.path.isdir(path):
                self.current_folder = path
                self.refresh_folder_file_list()
            elif os.path.isfile(path):
                if path.lower().endswith(SUPPORTED_WELLTEST_EXTS):
                    self.load_and_analyze_file(path)
                else:
                    self.universal_viewer.load_file(path)
                    self.left_tabs.setCurrentIndex(1)

    def open_3d_reservoir_viewer(self, intent_opts=None):
        """Mở trình xem Mô Hình Vỉa Địa Chất 3D theo cơ chế Lazy-Load (chỉ nạp khi người dùng yêu cầu)."""
        opts = intent_opts if isinstance(intent_opts, dict) else {}
        data = getattr(self, "current_diagnostic_data", None) or {}
        auto_pta = data.get("auto_pta_hierarchy")
        if not auto_pta:
            curve = data.get("curve_info") or {}
            if len(curve.get("dt_clean") or []) >= 6:
                from core.pipeline.auto_pta_identifier import AutoPTAIdentifier

                auto_pta = AutoPTAIdentifier().identify_from_preprocessed(
                    curve["dt_clean"],
                    curve["dp_clean"],
                    curve["derv_res"] if len(curve.get("derv_res") or []) == len(curve["dt_clean"]) else curve["dp_clean"],
                    ai_probs=data.get("consensus_probs"),
                    pvt_rock=self.reservoir_inputs,
                    source_name=data.get("file_name", "current_well"),
                    fast_mode=True,
                )
            else:
                auto_pta = {
                    "source_name": "default_demo",
                    "best_model": {
                        "well_model": "vertical_radial",
                        "reservoir_model": "homogeneous",
                        "boundary_model": "single_sealing_fault",
                    },
                    "parameters": {
                        "k_md": 45.0,
                        "kh_md_ft": 2250.0,
                        "skin": 1.5,
                        "Pi_psia": 3500.0,
                        "L1_ft": 260.0,
                        "re_ft": 850.0,
                    },
                    "pvt_rock_used": dict(self.reservoir_inputs or {"h_ft": 50.0, "q_bpd": 1000.0}),
                }

        from src.ui.reservoir_3d_viewer import Reservoir3DViewerDialog

        dlg = Reservoir3DViewerDialog(
            auto_pta_json=auto_pta,
            initial_camera=str(opts.get("camera_preset") or "iso"),
            highlight_layer=opts.get("highlight_layer"),
            grid_mode=opts.get("grid_mode"),
            render_mode=opts.get("render_mode"),
            viewport_layout=opts.get("viewport_layout"),
            quality=opts.get("quality"),
            enable_cross_section=bool(opts.get("enable_cross_section", False)),
            parent=self,
        )
        dlg.exec()

    def closeEvent(self, event):
        """Đảm bảo mọi luồng QThread và tiến trình sidecar Gemma 4 26B được đóng gọn trước khi thoát."""
        self.slider_debounce_timer.stop()
        if getattr(self, 'gemma_chat_dock', None) is not None:
            self.gemma_chat_dock.shutdown()
        if getattr(self, 'gemma_server_manager', None) is not None:
            self.gemma_server_manager.stop()
        for w in list(self._active_workers):
            if w.isRunning():
                w.wait(6000)
        super().closeEvent(event)


def main():
    smoke_test = "--smoke-test" in sys.argv
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app, load_config().get('theme', 'dark'))
    window = PTAFlowRegimeStudio()
    window.show()
    if smoke_test:
        QTimer.singleShot(700, window.close)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
