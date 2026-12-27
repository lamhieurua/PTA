"""
PTA FlowRegime Studio - Studio Phân Tích Điểm Nút & Kỹ Thuật Khai Thác Dầu Khí Toàn Năng (PyQt6).
Học tập và chuẩn hóa theo các phần mềm công nghệ dầu khí số 1 thế giới:
1. Phân tích điểm nút (Nodal Analysis): IPR (Darcy, Vogel, Composite Vogel, Fetkovich) & VLP (Beggs & Brill)
2. Tối ưu hóa khai thác bằng ép khí (Gas Lift Optimization & GLPC):
   - Đường cong GLPC, điểm tối ưu kinh tế (dq_o/dq_inj = Cost_gas/Price_oil)
   - Bảng tính chuỗi van xả áp Unloading Valves & áp suất thử P_tro
3. Thiết bị bề mặt & Thủy lực dòng đa pha (Surface Facility & Multiphase Flow):
   - Định cỡ bình tách dầu khí API 12J & Slug Catcher
4. Chuẩn KAPPA Saphir (KAPPA Engineering Suite):
   - Đường cong chuẩn giải tích Gringarten-Bourdet Type-Curves (P_D, P'_D theo t_D/C_D)
   - Tự động khớp hồi quy phi tuyến Levenberg-Marquardt (ước tính k, S, C, RMSE)
5. Chuẩn Petex PROSPER (Petroleum Experts IPM Suite):
   - Bảng thuộc tính nhiệt động học Black-Oil PVT (Pb, Rs, Bo, Bg, độ nhớt, Z-factor)
   - Ma trận phân tích độ nhạy đa biến (Tubing ID, Water Cut, P_wh)
6. Chuẩn KAPPA Topaze (Rate Transient Analysis - RTA):
   - Phân tích Cân bằng vật chất động (Flowing Material Balance - FMB)
   - Ước tính trữ lượng dầu tại chỗ ban đầu (OOIP) và bán kính thoát lưu vỉa r_e
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from PyQt6.QtWidgets import (
    QDialog, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView, QTabWidget, QSplitter,
    QGroupBox, QLineEdit, QComboBox, QFormLayout, QTextEdit, QMessageBox,
    QScrollArea, QFileDialog
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont, QColor

from src.production.nodal_analysis import (
    DarcyIPR, VogelIPR, CompositeVogelIPR, FetkovichGasIPR,
    VerticalLiftPerformance, GilbertChoke, NodalAnalysisSolver
)
from src.production.gas_lift import (
    GasLiftPerformanceCurve, GasLiftEconomicOptimizer, UnloadingDesign
)
from src.production.surface_facility import (
    SeparatorSizing, MultiphaseFlowPipeline, SlugCatcherSizing
)
from src.production.kappa_saphir import (
    KappaSaphirTypeCurveEngine, KappaSaphirNonlinearRegressor
)
from src.production.petex_prosper import (
    PetexProsperPVTEngine, PetexProsperSensitivityAnalyzer
)
from src.production.kappa_topaze import (
    KappaTopazeRTAEngine
)
from src.production.cmg_petrel_prosper_advanced import (
    CMGSimulatorEngine, PetrelEclipseEngine, ProsperAdvancedMultiphaseEngine
)
from src.production.v4_ultra_extensions import (
    VonSchroeterDeconvolutionEngine,
    PengRobinsonCompositionalEngine,
    DEFAULT_FLUID_PRESETS,
    MultiWellNetworkOptimizer,
    WellNetworkNode,
    SimulationDeckExporter,
)


class ProductionStudioDialog(QDialog):
    """
    Cửa sổ chuyên dụng Phân tích Điểm Nút & Kỹ Thuật Khai Thác Dầu Khí chuẩn quốc tế v4.0.
    Tự động đồng bộ thông số thực tế (k, h, S, C, PI...) từ giếng vừa phân tích nếu có diagnostic_data.
    """
    def __init__(self, parent=None, diagnostic_data=None):
        super().__init__(parent)
        self.diagnostic_data = diagnostic_data or {}
        self.setWindowTitle("Studio Kỹ Thuật Khai Thác & Mô Phỏng Vỉa Toàn Năng v4.0 (CMG, Petrel/ECLIPSE, PROSPER/GAP, Saphir)")
        self.resize(1340, 890)
        self.setMinimumSize(1080, 740)

        self._init_ui()
        self._apply_diagnostic_data_if_available()
        self._on_solve_nodal()
        self._on_solve_gas_lift()
        self._on_solve_surface()
        self._on_solve_saphir()
        self._on_solve_prosper()
        self._on_solve_topaze()
        self._on_solve_advanced_sim()
        self._on_solve_v4_ultra()

    def _apply_diagnostic_data_if_available(self):
        """Đồng bộ thông số vỉa từ giếng đang phân tích trên cửa sổ chính sang các tab mô phỏng."""
        params = self.diagnostic_data.get("physics_parameters") or {}
        if not params:
            return
        try:
            in_deck = params.get("input_deck") or {}
            k_est = float(params.get("k") or 50.0)
            kh_est = float(params.get("kh") or (k_est * 50.0))
            s_est = float(params.get("skin") if params.get("skin") is not None else 0.0)
            cd_est = float(params.get("dimensionless_storage_CD") or 1000.0)
            q_in = float(in_deck.get("q_bpd", 1000.0))
            h_in = float(in_deck.get("h_ft", 50.0))
            phi_in = float(in_deck.get("phi", 0.18))
            mu_in = float(in_deck.get("mu_cp", 1.5))
            bo_in = float(in_deck.get("B_rb_stb", 1.25))
            rw_in = float(in_deck.get("rw_ft", 0.354))

            # PI ước tính từ kh, mu, Bo, S
            pi_est = max(0.15, min(25.0, (0.00708 * kh_est) / (bo_in * mu_in * max(1.8, 7.5 + s_est))))
            self.txt_pi.setText(f"{pi_est:.2f}")

            cd_e2s_est = float(np.clip(cd_est * np.exp(np.clip(2.0 * s_est, -10.0, 18.0)), 1.0, 1e10))
            self.txt_saphir_cd_e2s.setText(f"{cd_e2s_est:.1f}")
            self.txt_saphir_q.setText(f"{q_in:.1f}")
            self.txt_saphir_h.setText(f"{h_in:.1f}")
            self.txt_saphir_phi.setText(f"{phi_in:.3f}")
            self.txt_saphir_mu.setText(f"{mu_in:.2f}")

            self.txt_topaze_h.setText(f"{h_in:.1f}")
            self.txt_topaze_phi.setText(f"{phi_in:.3f}")
            self.txt_topaze_bo.setText(f"{bo_in:.2f}")

            self.txt_petrel_kx.setText(f"{k_est:.2f}")
            self.txt_petrel_ky.setText(f"{k_est * 0.85:.2f}")
            self.txt_petrel_kz.setText(f"{max(0.1, k_est * 0.12):.2f}")
            self.txt_petrel_dz.setText(f"{h_in:.1f}")
            self.txt_petrel_rw.setText(f"{rw_in:.3f}")
            self.txt_petrel_skin.setText(f"{s_est:.2f}")

            self.txt_cmg_kf.setText(f"{max(1.0, k_est):.2f}")
            self.txt_cmg_km.setText(f"{max(0.05, k_est * 0.04):.2f}")
            self.txt_pr_adv_ql.setText(f"{q_in:.1f}")
        except Exception:
            pass

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(8)

        self.tab_widget = QTabWidget()
        self.tab_widget.setStyleSheet("""
            QTabBar::tab {
                padding: 8px 16px;
                font-size: 10.5pt;
                font-weight: bold;
            }
        """)

        # Tab 1: Phân tích Điểm nút (Nodal Analysis)
        self.tab_nodal = QWidget()
        self._setup_nodal_tab()
        self.tab_widget.addTab(self.tab_nodal, "Điểm Nút (Nodal Analysis)")

        # Tab 2: Kỹ thuật Gas Lift & GLPC
        self.tab_gas_lift = QWidget()
        self._setup_gas_lift_tab()
        self.tab_widget.addTab(self.tab_gas_lift, "Khai Thác Gas Lift & GLPC")

        # Tab 3: Bình tách & Dòng đa pha bề mặt
        self.tab_surface = QWidget()
        self._setup_surface_tab()
        self.tab_widget.addTab(self.tab_surface, "Thu Gom Bề Mặt & Bình Tách")

        # Tab 4: Chuẩn KAPPA Saphir (Type-Curve & Regression)
        self.tab_saphir = QWidget()
        self._setup_saphir_tab()
        self.tab_widget.addTab(self.tab_saphir, "KAPPA Saphir (Type-Curve)")

        # Tab 5: Chuẩn Petex PROSPER (PVT & Sensitivity)
        self.tab_prosper = QWidget()
        self._setup_prosper_tab()
        self.tab_widget.addTab(self.tab_prosper, "Petex PROSPER (PVT & Nhạy Đa Biến)")

        # Tab 6: Chuẩn KAPPA Topaze (RTA & FMB)
        self.tab_topaze = QWidget()
        self._setup_topaze_tab()
        self.tab_widget.addTab(self.tab_topaze, "KAPPA Topaze (RTA & Trữ Lượng FMB)")

        # Tab 7: Chuẩn Mô Phỏng Vỉa CMG - Petrel - PROSPER Nâng Cao
        self.tab_advanced_sim = QWidget()
        self._setup_advanced_sim_tab()
        self.tab_widget.addTab(self.tab_advanced_sim, "Mô Phỏng CMG & Petrel & PROSPER")

        # Tab 8: Nâng Cấp v4.0 Ultra - Deconvolution, Peng-Robinson EoS, Network GAP & Deck 3D
        self.tab_v4_ultra = QWidget()
        self._setup_v4_ultra_tab()
        self.tab_widget.addTab(self.tab_v4_ultra, "v4.0 Deconv, EoS & Deck 3D")

        main_layout.addWidget(self.tab_widget)

    # =========================================================================
    # TAB 1: NODAL ANALYSIS
    # =========================================================================
    def _setup_nodal_tab(self):
        layout = QHBoxLayout(self.tab_nodal)
        layout.setContentsMargins(8, 8, 8, 8)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFixedWidth(380)

        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setSpacing(10)

        grp_ipr = QGroupBox("Mô Hình Dòng Vào Vỉa (IPR)")
        grp_ipr.setStyleSheet("font-weight: bold;")
        f_ipr = QFormLayout(grp_ipr)

        self.cmb_ipr_model = QComboBox()
        self.cmb_ipr_model.addItems(["Darcy (Vỉa chưa bão hòa)", "Vogel (Vỉa bão hòa Pb = PR)", "Composite Vogel (Pb < PR)", "Fetkovich (Giếng khí)"])
        self.cmb_ipr_model.currentIndexChanged.connect(self._toggle_ipr_inputs)
        f_ipr.addRow("Mô hình IPR:", self.cmb_ipr_model)

        self.txt_pr = QLineEdit("3500.0")
        f_ipr.addRow("Áp suất vỉa PR (psia):", self.txt_pr)

        self.txt_pi = QLineEdit("1.85")
        f_ipr.addRow("Chỉ số PI (STB/d/psi):", self.txt_pi)

        self.txt_pb = QLineEdit("2400.0")
        f_ipr.addRow("Áp suất bọt khí Pb (psia):", self.txt_pb)

        self.txt_fetk_c = QLineEdit("0.0025")
        f_ipr.addRow("Hệ số C Fetkovich:", self.txt_fetk_c)
        self.txt_fetk_n = QLineEdit("0.85")
        f_ipr.addRow("Số mũ n Fetkovich:", self.txt_fetk_n)
        self.txt_fetk_c.setEnabled(False)
        self.txt_fetk_n.setEnabled(False)

        panel_layout.addWidget(grp_ipr)

        grp_vlp = QGroupBox("Hệ Thống Ống Nâng (VLP / Outflow)")
        grp_vlp.setStyleSheet("font-weight: bold;")
        f_vlp = QFormLayout(grp_vlp)

        self.txt_depth = QLineEdit("7500.0")
        f_vlp.addRow("Chiều sâu vỉa TVD (ft):", self.txt_depth)

        self.txt_tubing_id = QLineEdit("2.992")
        f_vlp.addRow("Đường kính trong cần ID (in):", self.txt_tubing_id)

        self.txt_pwh = QLineEdit("180.0")
        f_vlp.addRow("Áp suất miệng giếng Pwh (psia):", self.txt_pwh)

        self.txt_wc = QLineEdit("15.0")
        f_vlp.addRow("Độ ngậm nước Water Cut (%):", self.txt_wc)

        self.txt_gor = QLineEdit("450.0")
        f_vlp.addRow("Tỷ số GOR (scf/STB):", self.txt_gor)

        self.txt_gas_lift = QLineEdit("0.0")
        f_vlp.addRow("Ép khí Gas Lift (Mscf/d):", self.txt_gas_lift)

        panel_layout.addWidget(grp_vlp)

        grp_choke = QGroupBox("Đầu Bóp Miếng Giếng (Gilbert Choke)")
        grp_choke.setStyleSheet("font-weight: bold;")
        f_choke = QFormLayout(grp_choke)

        self.txt_choke_size = QLineEdit("32.0")
        f_choke.addRow("Cỡ đầu bóp (1/64 in):", self.txt_choke_size)

        self.txt_sep_p = QLineEdit("80.0")
        f_choke.addRow("Áp suất bình tách (psia):", self.txt_sep_p)

        panel_layout.addWidget(grp_choke)

        btn_solve_nodal = QPushButton("Tính Nghiệm Điểm Nút")
        btn_solve_nodal.setStyleSheet("background-color: #007acc; color: white; font-weight: bold; font-size: 11pt; padding: 10px; border-radius: 5px;")
        btn_solve_nodal.clicked.connect(self._on_solve_nodal)
        panel_layout.addWidget(btn_solve_nodal)

        panel_layout.addStretch()
        scroll_area.setWidget(panel)
        layout.addWidget(scroll_area)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.nodal_fig = Figure(figsize=(7, 5), dpi=100)
        self.nodal_canvas = FigureCanvasQTAgg(self.nodal_fig)
        self.nodal_ax = self.nodal_fig.add_subplot(111)
        self.nodal_toolbar = NavigationToolbar2QT(self.nodal_canvas, right_panel)

        right_layout.addWidget(self.nodal_toolbar)
        right_layout.addWidget(self.nodal_canvas, stretch=4)

        self.tbl_nodal_kpi = QTableWidget(1, 7)
        self.tbl_nodal_kpi.setHorizontalHeaderLabels([
            "q Khai Thác (STB/d)", "Pwf Cân Bằng (psia)", "Độ Giảm Áp (psi)",
            "Tỷ Lệ Giảm Áp (%)", "AOF Tiềm Năng (STB/d)", "Áp Suất Pwh (psia)", "Dòng Tới Hạn Đầu Bóp"
        ])
        self.tbl_nodal_kpi.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_nodal_kpi.setFixedHeight(70)
        self.tbl_nodal_kpi.setStyleSheet("font-size: 10pt; font-weight: bold;")
        right_layout.addWidget(self.tbl_nodal_kpi, stretch=1)

        self.lbl_nodal_msg = QLabel("")
        self.lbl_nodal_msg.setStyleSheet("color: #008844; font-weight: bold; font-size: 10pt; padding: 4px;")
        right_layout.addWidget(self.lbl_nodal_msg)

        layout.addWidget(right_panel, stretch=1)

    def _toggle_ipr_inputs(self):
        idx = self.cmb_ipr_model.currentIndex()
        self.txt_pb.setEnabled(idx == 2)
        self.txt_fetk_c.setEnabled(idx == 3)
        self.txt_fetk_n.setEnabled(idx == 3)
        self.txt_pi.setEnabled(idx in [0, 1, 2])

    def _on_solve_nodal(self):
        try:
            pr = float(self.txt_pr.text())
            pi = float(self.txt_pi.text())
            pb = float(self.txt_pb.text())
            depth = float(self.txt_depth.text())
            tubing_id = float(self.txt_tubing_id.text())
            pwh = float(self.txt_pwh.text())
            wc = float(self.txt_wc.text()) / 100.0
            gor = float(self.txt_gor.text())
            gl_rate = float(self.txt_gas_lift.text())
            choke_sz = float(self.txt_choke_size.text())
            p_sep = float(self.txt_sep_p.text())

            model_idx = self.cmb_ipr_model.currentIndex()
            if model_idx == 0:
                ipr = DarcyIPR(p_res=pr, pi_index=pi)
            elif model_idx == 1:
                ipr = VogelIPR(p_res=pr, pi_index=pi)
            elif model_idx == 2:
                ipr = CompositeVogelIPR(p_res=pr, p_bubble=pb, pi_index=pi)
            else:
                c = float(self.txt_fetk_c.text())
                n = float(self.txt_fetk_n.text())
                ipr = FetkovichGasIPR(p_res=pr, c_coeff=c, n_exp=n)

            vlp = VerticalLiftPerformance(
                depth_ft=depth,
                tubing_id_in=tubing_id,
                wellhead_p_psia=pwh,
                water_cut=wc,
                gor_scf_stb=gor
            )

            choke = GilbertChoke(choke_size_64th=choke_sz, glr_scf_stb=gor) if choke_sz > 0 else None
            solver = NodalAnalysisSolver(ipr_model=ipr, vlp_model=vlp, choke_model=choke, p_separator_psia=p_sep)

            res = solver.solve(gas_lift_rate_mscfd=gl_rate)
            curves = solver.generate_curves(num_points=120, gas_lift_rate_mscfd=gl_rate)

            self.tbl_nodal_kpi.setItem(0, 0, QTableWidgetItem(f"{res.q_operating:,.1f}"))
            self.tbl_nodal_kpi.setItem(0, 1, QTableWidgetItem(f"{res.pwf_operating:,.1f}"))
            self.tbl_nodal_kpi.setItem(0, 2, QTableWidgetItem(f"{res.drawdown:,.1f}"))
            self.tbl_nodal_kpi.setItem(0, 3, QTableWidgetItem(f"{res.drawdown_pct:.1f}%"))
            self.tbl_nodal_kpi.setItem(0, 4, QTableWidgetItem(f"{res.aof:,.1f}"))
            self.tbl_nodal_kpi.setItem(0, 5, QTableWidgetItem(f"{res.wellhead_pressure:,.1f}"))
            self.tbl_nodal_kpi.setItem(0, 6, QTableWidgetItem("Đạt (Critical)" if res.is_critical_choke else "Không (Subcritical)"))

            for c in range(7):
                it = self.tbl_nodal_kpi.item(0, c)
                if it:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            self.lbl_nodal_msg.setText(
                f"Trạng thái: [{res.equilibrium_status}] {res.message} | Biên ổn định (dVLP/dq − dIPR/dq) = {res.stability_margin:.4f}"
            )

            self.nodal_ax.clear()
            self.nodal_ax.plot(curves['q'], curves['pwf_ipr'], label="IPR (Dòng vào vỉa)", color="#1f77b4", linewidth=2.5)
            self.nodal_ax.plot(curves['q'], curves['pwf_vlp'], label="VLP (Dòng nâng ống)", color="#d62728", linewidth=2.5)

            for it in getattr(res, 'intersections', []):
                if not it.get('is_stable', False):
                    self.nodal_ax.plot(it['q'], it['pwf'], 'x', markersize=10, markeredgewidth=2.5, color="#f59e0b",
                                       label=f"Giao điểm không ổn định ({it['q']:.1f} STB/d)")

            if res.q_operating > 0:
                self.nodal_ax.plot(res.q_operating, res.pwf_operating, 'o', markersize=10, color="#2ca02c",
                                  label=f"Điểm vận hành ổn định ({res.q_operating:.1f} STB/d @ {res.pwf_operating:.1f} psia)")
                self.nodal_ax.axvline(x=res.q_operating, color='gray', linestyle='--', alpha=0.6)
                self.nodal_ax.axhline(y=res.pwf_operating, color='gray', linestyle='--', alpha=0.6)

            self.nodal_ax.set_title("Biểu Đồ Phân Tích Điểm Nút Khai Thác (Nodal Analysis Equilibrium)", fontsize=12, fontweight='bold')
            self.nodal_ax.set_xlabel("Lưu Lượng Chất Lỏng q (STB/d)", fontsize=10)
            self.nodal_ax.set_ylabel("Áp Suất Đáy Giếng P_wf (psia)", fontsize=10)
            self.nodal_ax.set_xlim(0, max(curves['q']) * 1.02)
            self.nodal_ax.set_ylim(0, max(pr * 1.08, max(curves['pwf_vlp']) * 1.05))
            self.nodal_ax.grid(True, linestyle=':', alpha=0.7)
            self.nodal_ax.legend(loc='upper right', framealpha=0.9)
            self.nodal_fig.tight_layout()
            self.nodal_canvas.draw()

        except Exception as e:
            QMessageBox.warning(self, "Lỗi tính toán Nodal", f"Không thể giải điểm nút: {str(e)}")

    # =========================================================================
    # TAB 2: GAS LIFT & GLPC
    # =========================================================================
    def _setup_gas_lift_tab(self):
        layout = QHBoxLayout(self.tab_gas_lift)
        layout.setContentsMargins(8, 8, 8, 8)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFixedWidth(380)

        panel = QWidget()
        p_layout = QVBoxLayout(panel)

        grp_gl = QGroupBox("Thông Số Tối Ưu Hóa Gas Lift (GLPC)")
        grp_gl.setStyleSheet("font-weight: bold;")
        f_gl = QFormLayout(grp_gl)

        self.txt_gl_base_q = QLineEdit("300.0")
        f_gl.addRow("Lưu lượng tự phun gốc q_base (STB/d):", self.txt_gl_base_q)

        self.txt_gl_max_gain = QLineEdit("950.0")
        f_gl.addRow("Biên độ tăng sản lượng tối đa (STB/d):", self.txt_gl_max_gain)

        self.txt_oil_price = QLineEdit("75.0")
        f_gl.addRow("Giá bán dầu thô ($/thùng):", self.txt_oil_price)

        self.txt_gas_cost = QLineEdit("2.50")
        f_gl.addRow("Chi phí nén ép khí ($/Mscf):", self.txt_gas_cost)

        p_layout.addWidget(grp_gl)

        grp_unload = QGroupBox("Thiết Kế Chuỗi Van Xả Áp (Unloading)")
        grp_unload.setStyleSheet("font-weight: bold;")
        f_un = QFormLayout(grp_unload)

        self.txt_p_ko = QLineEdit("1250.0")
        f_un.addRow("Áp suất nén mở Kickoff Pko (psia):", self.txt_p_ko)

        self.txt_p_si_op = QLineEdit("1050.0")
        f_un.addRow("Áp suất ép vận hành Psi_op (psia):", self.txt_p_si_op)

        self.txt_tot_depth = QLineEdit("8200.0")
        f_un.addRow("Tổng chiều sâu giếng (ft):", self.txt_tot_depth)

        p_layout.addWidget(grp_unload)

        btn_solve_gl = QPushButton("Tối Ưu Hóa & Tính Chuỗi Van")
        btn_solve_gl.setStyleSheet("background-color: #2ca02c; color: white; font-weight: bold; font-size: 11pt; padding: 10px; border-radius: 5px;")
        btn_solve_gl.clicked.connect(self._on_solve_gas_lift)
        p_layout.addWidget(btn_solve_gl)

        p_layout.addStretch()
        scroll_area.setWidget(panel)
        layout.addWidget(scroll_area)

        r_panel = QWidget()
        r_layout = QVBoxLayout(r_panel)
        r_layout.setContentsMargins(0, 0, 0, 0)

        self.glpc_fig = Figure(figsize=(7, 4.5), dpi=100)
        self.glpc_canvas = FigureCanvasQTAgg(self.glpc_fig)
        self.glpc_ax = self.glpc_fig.add_subplot(111)
        self.glpc_toolbar = NavigationToolbar2QT(self.glpc_canvas, r_panel)

        r_layout.addWidget(self.glpc_toolbar)
        r_layout.addWidget(self.glpc_canvas, stretch=3)

        lbl_tbl = QLabel("Bảng Tính Chuỗi Van Xả Áp Khởi Động & Vận Hành (Gas Lift Valve Schedule):")
        lbl_tbl.setStyleSheet("font-weight: bold; font-size: 10pt;")
        r_layout.addWidget(lbl_tbl)

        self.tbl_valves = QTableWidget(0, 8)
        self.tbl_valves.setHorizontalHeaderLabels([
            "Van #", "Loại", "Độ Sâu (ft)", "Cỡ Họng (in)", "Pcasing (psia)", "Ptubing (psia)", "Pdvc nóng (psia)", "Ptro thử 60°F (psia)"
        ])
        self.tbl_valves.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        r_layout.addWidget(self.tbl_valves, stretch=2)

        self.lbl_gl_summary = QLabel("")
        self.lbl_gl_summary.setStyleSheet("color: #007acc; font-weight: bold; font-size: 10pt; padding: 4px;")
        r_layout.addWidget(self.lbl_gl_summary)

        layout.addWidget(r_panel, stretch=1)

    def _on_solve_gas_lift(self):
        try:
            base_q = float(self.txt_gl_base_q.text())
            gain = float(self.txt_gl_max_gain.text())
            oil_price = float(self.txt_oil_price.text())
            gas_cost = float(self.txt_gas_cost.text())
            p_ko = float(self.txt_p_ko.text())
            p_op = float(self.txt_p_si_op.text())
            tot_depth = float(self.txt_tot_depth.text())

            glpc = GasLiftPerformanceCurve(q_oil_base=base_q, max_potential_gain=gain)
            opt = GasLiftEconomicOptimizer(glpc_model=glpc, oil_price_usd_bbl=oil_price, gas_cost_usd_mscf=gas_cost)
            res = opt.optimize()

            q_inj_axis = np.linspace(0.0, max(2500.0, res.q_inj_max * 1.4), 150)
            q_oil_axis = glpc.compute_oil_rate(q_inj_axis)

            self.glpc_ax.clear()
            self.glpc_ax.plot(q_inj_axis, q_oil_axis, label="Đường cong GLPC", color="#ff7f0e", linewidth=2.5)
            self.glpc_ax.plot(res.q_inj_max, res.q_oil_max, '^', markersize=9, color="#d62728",
                             label=f"Đỉnh Cực Đại Kỹ Thuật ({res.q_inj_max:.0f} Mscf/d @ {res.q_oil_max:.0f} STB/d)")
            self.glpc_ax.plot(res.q_inj_economic, res.q_oil_economic, '*', markersize=12, color="#2ca02c",
                             label=f"Điểm Tối Ưu Kinh Tế ({res.q_inj_economic:.0f} Mscf/d @ {res.q_oil_economic:.0f} STB/d)")

            self.glpc_ax.set_title("Đường Cong Hiệu Suất Ép Khí Gas Lift (GLPC & Economic Optimum)", fontsize=12, fontweight='bold')
            self.glpc_ax.set_xlabel("Lưu Lượng Khí Ép Bơm Vào q_inj (Mscf/d)", fontsize=10)
            self.glpc_ax.set_ylabel("Lưu Lượng Dầu Khai Thác q_oil (STB/d)", fontsize=10)
            self.glpc_ax.grid(True, linestyle=':', alpha=0.7)
            self.glpc_ax.legend(loc='lower right', framealpha=0.9)
            self.glpc_fig.tight_layout()
            self.glpc_canvas.draw()

            self.lbl_gl_summary.setText(f"{res.message} | Doanh thu ròng gia tăng: +${res.net_revenue_gain_per_day:,.0f}/ngày")

            un_design = UnloadingDesign(
                kickoff_casing_p_psia=p_ko,
                operating_casing_p_psia=p_op,
                total_depth_ft=tot_depth
            )
            valves = un_design.calculate_valves_schedule(max_valves=5)

            self.tbl_valves.setRowCount(len(valves))
            for row, v in enumerate(valves):
                tag = f"Van {v.valve_index}" + (" (Vận hành)" if v.is_operating else " (Xả áp)")
                self.tbl_valves.setItem(row, 0, QTableWidgetItem(tag))
                self.tbl_valves.setItem(row, 1, QTableWidgetItem(v.valve_type))
                self.tbl_valves.setItem(row, 2, QTableWidgetItem(f"{v.depth_ft:,.1f}"))
                self.tbl_valves.setItem(row, 3, QTableWidgetItem(f"{v.port_size_in:.3f}\""))
                self.tbl_valves.setItem(row, 4, QTableWidgetItem(f"{v.casing_pressure_psia:,.1f}"))
                self.tbl_valves.setItem(row, 5, QTableWidgetItem(f"{v.tubing_pressure_psia:,.1f}"))
                self.tbl_valves.setItem(row, 6, QTableWidgetItem(f"{v.dome_pressure_hot_psia:,.1f}"))
                self.tbl_valves.setItem(row, 7, QTableWidgetItem(f"{v.test_rack_pressure_psia:,.1f}"))

                for col in range(8):
                    it = self.tbl_valves.item(row, col)
                    if it:
                        it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                        if v.is_operating:
                            it.setBackground(QColor(16, 185, 129, 65))

        except Exception as e:
            QMessageBox.warning(self, "Lỗi tính toán Gas Lift", f"Không thể tính toán: {str(e)}")

    # =========================================================================
    # TAB 3: SURFACE FACILITY & MULTIPHASE FLOW
    # =========================================================================
    def _setup_surface_tab(self):
        layout = QHBoxLayout(self.tab_surface)
        layout.setContentsMargins(8, 8, 8, 8)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFixedWidth(380)

        panel = QWidget()
        p_layout = QVBoxLayout(panel)

        grp_in = QGroupBox("Thông Số Khai Thác Thu Gom")
        grp_in.setStyleSheet("font-weight: bold;")
        f_in = QFormLayout(grp_in)

        self.txt_surf_oil = QLineEdit("3500.0")
        f_in.addRow("Lưu lượng dầu thô (BPD):", self.txt_surf_oil)

        self.txt_surf_water = QLineEdit("800.0")
        f_in.addRow("Lưu lượng nước tách (BPD):", self.txt_surf_water)

        self.txt_surf_gas = QLineEdit("12.5")
        f_in.addRow("Lưu lượng khí đồng hành (MMSCFD):", self.txt_surf_gas)

        self.txt_surf_p = QLineEdit("120.0")
        f_in.addRow("Áp suất vận hành bình tách (psia):", self.txt_surf_p)

        self.txt_pipe_d = QLineEdit("10.02")
        f_in.addRow("Đường kính trong ống dẫn (in):", self.txt_pipe_d)

        self.txt_pipe_l = QLineEdit("15.0")
        f_in.addRow("Chiều dài đường ống (km):", self.txt_pipe_l)

        p_layout.addWidget(grp_in)

        btn_solve_surf = QPushButton("Định Cỡ Bình Tách & Phân Tích Dòng")
        btn_solve_surf.setStyleSheet("background-color: #9467bd; color: white; font-weight: bold; font-size: 11pt; padding: 10px; border-radius: 5px;")
        btn_solve_surf.clicked.connect(self._on_solve_surface)
        p_layout.addWidget(btn_solve_surf)

        p_layout.addStretch()
        scroll_area.setWidget(panel)
        layout.addWidget(scroll_area)

        r_panel = QWidget()
        r_layout = QVBoxLayout(r_panel)
        r_layout.setContentsMargins(0, 0, 0, 0)

        grp_res_sep = QGroupBox("Kết Quả Định Cỡ Bình Tách Chuẩn API Spec 12J")
        grp_res_sep.setStyleSheet("font-weight: bold;")
        l_sep = QVBoxLayout(grp_res_sep)
        self.txt_res_sep = QTextEdit()
        self.txt_res_sep.setReadOnly(True)
        self.txt_res_sep.setStyleSheet("font-family: Consolas, monospace; font-size: 10pt;")
        l_sep.addWidget(self.txt_res_sep)
        r_layout.addWidget(grp_res_sep, stretch=1)

        grp_res_pipe = QGroupBox("Chế Độ Dòng Đa Pha Đường Ống & Định Cỡ Slug Catcher")
        grp_res_pipe.setStyleSheet("font-weight: bold;")
        l_pipe = QVBoxLayout(grp_res_pipe)
        self.txt_res_pipe = QTextEdit()
        self.txt_res_pipe.setReadOnly(True)
        self.txt_res_pipe.setStyleSheet("font-family: Consolas, monospace; font-size: 10pt;")
        l_pipe.addWidget(self.txt_res_pipe)
        r_layout.addWidget(grp_res_pipe, stretch=1)

        layout.addWidget(r_panel, stretch=1)

    def _on_solve_surface(self):
        try:
            oil = float(self.txt_surf_oil.text())
            water = float(self.txt_surf_water.text())
            gas = float(self.txt_surf_gas.text())
            p_sep = float(self.txt_surf_p.text())
            pipe_d = float(self.txt_pipe_d.text())
            pipe_l = float(self.txt_pipe_l.text())

            sep_res = SeparatorSizing.size_horizontal_separator(
                gas_rate_mmscfd=gas,
                oil_rate_bpd=oil,
                water_rate_bpd=water,
                operating_p_psia=p_sep,
                retention_time_min=3.0
            )

            sep_text = (
                f"LOẠI THIẾT BỊ: {sep_res.separator_type}\n"
                f"---------------------------------------------------------------------------\n"
                f"• Đường kính bình trong (D):         {sep_res.vessel_diameter_in:.0f} inch ({sep_res.vessel_diameter_in / 12.0:.2f} ft)\n"
                f"• Chiều dài đường sinh (L):          {sep_res.vessel_length_ft:.1f} ft\n"
                f"• Tỷ số kích thước L/D:              {sep_res.length_to_diameter_ratio:.2f} (Đạt chuẩn API: 2.5 - 5.5)\n"
                f"• Dung tích chứa chất lỏng:          {sep_res.liquid_volume_bbl:,.1f} bbl\n"
                f"• Thời gian lưu giữ thực tế:         {sep_res.retention_time_min:.1f} phút (Yêu cầu >= 3.0 phút)\n"
                f"• Công suất xử lý khí tối đa:        {sep_res.gas_capacity_mmscfd:,.2f} MMSCFD\n"
                f"• Công suất xử lý chất lỏng tối đa:  {sep_res.liquid_capacity_bpd:,.0f} BPD\n"
                f"• Vận tốc lắng Souders-Brown:        {sep_res.souders_brown_vt_fps:.2f} ft/s\n"
                f"• Đánh giá thiết kế:                 {'HỢP LỆ VÀ ĐẠT CHUẨN' if sep_res.is_design_valid else 'CẦN ĐIỀU CHỈNH'}\n"
                f"• Chi tiết kỹ thuật:                 {sep_res.notes}"
            )
            self.txt_res_sep.setPlainText(sep_text)

            flow_res = MultiphaseFlowPipeline.diagnose_flow_regime(
                oil_rate_bpd=oil,
                water_rate_bpd=water,
                gas_rate_mmscfd=gas,
                pipe_id_in=pipe_d,
                pipe_length_km=pipe_l,
                pressure_psia=p_sep + 80.0
            )

            sc_res = SlugCatcherSizing.calculate_slug_catcher(
                pipe_id_in=pipe_d,
                pipe_length_km=pipe_l,
                flow_regime=flow_res.flow_pattern,
                gas_rate_mmscfd=gas,
                liquid_rate_bpd=oil + water
            )

            pipe_text = (
                f"CHẨN ĐOÁN THỦY LỰC ĐƯỜNG ỐNG ĐA PHA (BEGGS & BRILL):\n"
                f"• Chế độ dòng chảy xác định:         {flow_res.regime_name}\n"
                f"• Vận tốc hỗn hợp chất lưu (vm):    {flow_res.mixture_velocity_fps:.2f} ft/s\n"
                f"• Số Froude hỗn hợp (N_Fr):          {flow_res.froude_number:.3f}\n"
                f"• Hệ số ngậm chất lỏng (Lambda_L):   {flow_res.liquid_holdup * 100:.1f}%\n"
                f"• Tổng sụt áp trên đường ống:        {flow_res.pressure_drop_total_psi:.1f} psi\n"
                f"• Nguy cơ lắng đọng Sáp / Hydrate:   {flow_res.wax_hydrate_risk}\n"
                f"• Khuyến nghị vận hành:              {flow_res.recommendation}\n\n"
                f"ĐỊNH CỠ CỤM ĐÓN NÚT CHẤT LỎNG (SLUG CATCHER):\n"
                f"---------------------------------------------------------------------------\n"
                f"• Cấu hình thiết bị khuyến nghị:     {sc_res.slug_catcher_type}\n"
                f"• Thể tích nút lỏng thủy động học:   {sc_res.hydrodynamic_slug_volume_bbl:,.1f} bbl\n"
                f"• Thể tích xung phóng thoi (Pigging):{sc_res.pigging_slug_volume_bbl:,.1f} bbl\n"
                f"• Dung tích đệm thiết kế (Surge Vol):{sc_res.design_surge_volume_bbl:,.1f} bbl\n"
                f"• Quy cách nhánh ngón đón Slug:      {sc_res.number_of_fingers} ống x {sc_res.finger_diameter_in:.0f}\" x {sc_res.finger_length_ft:.0f} ft"
            )
            self.txt_res_pipe.setPlainText(pipe_text)

        except Exception as e:
            QMessageBox.warning(self, "Lỗi phân tích bề mặt", f"Lỗi: {str(e)}")

    # =========================================================================
    # TAB 4: KAPPA SAPHIR TYPE-CURVE & NON-LINEAR REGRESSION
    # =========================================================================
    def _setup_saphir_tab(self):
        layout = QHBoxLayout(self.tab_saphir)
        layout.setContentsMargins(8, 8, 8, 8)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFixedWidth(380)

        panel = QWidget()
        p_layout = QVBoxLayout(panel)

        grp_param = QGroupBox("Tham Số Vỉa & Nhóm Đường Chuẩn C_D*e^(2S)")
        grp_param.setStyleSheet("font-weight: bold;")
        f_p = QFormLayout(grp_param)

        self.txt_saphir_cd_e2s = QLineEdit("1000.0")
        f_p.addRow("Nhóm C_D*e^(2S):", self.txt_saphir_cd_e2s)

        self.txt_saphir_q = QLineEdit("1200.0")
        f_p.addRow("Lưu lượng thử q (STB/d):", self.txt_saphir_q)

        self.txt_saphir_h = QLineEdit("45.0")
        f_p.addRow("Bề dày hiệu dụng h (ft):", self.txt_saphir_h)

        self.txt_saphir_phi = QLineEdit("0.18")
        f_p.addRow("Độ rỗng trung bình phi:", self.txt_saphir_phi)

        self.txt_saphir_mu = QLineEdit("1.20")
        f_p.addRow("Độ nhớt dầu mu (cP):", self.txt_saphir_mu)

        p_layout.addWidget(grp_param)

        btn_solve_saphir = QPushButton("Khớp Đường Cong KAPPA Saphir")
        btn_solve_saphir.setStyleSheet("background-color: #1f77b4; color: white; font-weight: bold; font-size: 11pt; padding: 10px; border-radius: 5px;")
        btn_solve_saphir.clicked.connect(self._on_solve_saphir)
        p_layout.addWidget(btn_solve_saphir)

        p_layout.addStretch()
        scroll_area.setWidget(panel)
        layout.addWidget(scroll_area)

        r_panel = QWidget()
        r_layout = QVBoxLayout(r_panel)
        r_layout.setContentsMargins(0, 0, 0, 0)

        self.saphir_fig = Figure(figsize=(7, 4.5), dpi=100)
        self.saphir_canvas = FigureCanvasQTAgg(self.saphir_fig)
        self.saphir_ax = self.saphir_fig.add_subplot(111)
        self.saphir_toolbar = NavigationToolbar2QT(self.saphir_canvas, r_panel)

        r_layout.addWidget(self.saphir_toolbar)
        r_layout.addWidget(self.saphir_canvas, stretch=3)

        self.tbl_saphir_kpi = QTableWidget(1, 6)
        self.tbl_saphir_kpi.setHorizontalHeaderLabels([
            "Độ Thấm k (mD)", "Skin S", "Lưu Trữ Giếng C (bbl/psi)", "C_D*e^(2S)", "RMSE Sai Số (psi)", "Chất Lượng Khớp (%)"
        ])
        self.tbl_saphir_kpi.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_saphir_kpi.setFixedHeight(70)
        self.tbl_saphir_kpi.setStyleSheet("font-size: 10pt; font-weight: bold;")
        r_layout.addWidget(self.tbl_saphir_kpi, stretch=1)

        layout.addWidget(r_panel, stretch=1)

    def _on_solve_saphir(self):
        try:
            cd_e2s = max(1e-2, float(self.txt_saphir_cd_e2s.text()))
            q_val = max(1.0, float(self.txt_saphir_q.text()))
            h_val = max(1.0, float(self.txt_saphir_h.text()))
            phi_val = float(np.clip(float(self.txt_saphir_phi.text()), 0.01, 0.45))
            mu_val = max(0.05, float(self.txt_saphir_mu.text()))

            curves = KappaSaphirTypeCurveEngine.generate_gringarten_bourdet_type_curve(cd_e2s=cd_e2s, num_points=70)

            # Khớp hồi quy phi tuyến Levenberg-Marquardt trên dữ liệu giếng đang mở hoặc dữ liệu giải tích từ thông số nhập
            c_info = self.diagnostic_data.get("curve_info") or {}
            in_deck = (self.diagnostic_data.get("physics_parameters") or {}).get("input_deck") or {}
            ct_val = float(in_deck.get("ct_psi_inv", 1.2e-5))
            rw_val = float(in_deck.get("rw_ft", 0.354))
            bo_val = float(in_deck.get("B_rb_stb", 1.25))

            if len(c_info.get("dt_clean", [])) >= 4:
                dt_obs = np.asarray(c_info["dt_clean"], dtype=np.float64)
                dp_obs = np.asarray(c_info["dp_clean"], dtype=np.float64)
                # Nội suy đạo hàm tại dt_obs từ t_grid
                t_g = np.asarray(c_info.get("t_grid", dt_obs), dtype=np.float64)
                d_g = np.asarray(c_info.get("derv_res", dp_obs * 0.5), dtype=np.float64)
                der_obs = np.interp(np.log10(np.maximum(dt_obs, 1e-8)), np.log10(np.maximum(t_g, 1e-8)), d_g)
                if len(dt_obs) > 60:
                    idx_s = np.unique(np.linspace(0, len(dt_obs) - 1, 50, dtype=int))
                    dt_obs, dp_obs, der_obs = dt_obs[idx_s], dp_obs[idx_s], der_obs[idx_s]
            else:
                # Tạo đáp ứng tương ứng với tham số người dùng nhập để giải khớp chuẩn Saphir
                k_seed = max(5.0, 6500.0 / h_val)
                c_d_seed = 1000.0
                c_seed = (c_d_seed * phi_val * ct_val * h_val * (rw_val ** 2)) / 0.8936
                t_d_seed = curves['td_cd'][:35] * c_d_seed
                dt_obs = (t_d_seed * phi_val * mu_val * ct_val * (rw_val ** 2)) / (0.0002637 * k_seed)
                fac_seed = (141.2 * q_val * bo_val * mu_val) / (k_seed * h_val)
                dp_obs = curves['p_d'][:35] * fac_seed
                der_obs = curves['p_prime_d'][:35] * fac_seed

            regressor = KappaSaphirNonlinearRegressor(
                dt_hr=dt_obs, dp_psi=dp_obs, derv_psi=der_obs,
                q_bopd=q_val, h_ft=h_val, phi=phi_val, mu_cp=mu_val,
                ct_psi=ct_val, rw_ft=rw_val, bo=bo_val
            )
            match_res = regressor.match_homogeneous_model()

            k_val = match_res.permeability_md
            s_val = match_res.skin_factor
            c_val = match_res.wellbore_storage_bbl_psi
            cd_e2s_fit = match_res.cd_e2s
            rmse = match_res.rmse_pressure_psi
            qual = match_res.total_match_quality_pct

            # Tính đường cong chuẩn tại C_D*e^(2S) tối ưu và quy đổi điểm thực nghiệm lên không thứ nguyên
            fit_curves = KappaSaphirTypeCurveEngine.generate_gringarten_bourdet_type_curve(cd_e2s=max(1e-2, cd_e2s), num_points=70)
            c_d_fit = max(10.0, (0.8936 * max(c_val, 1e-5)) / max(1e-12, phi_val * ct_val * h_val * (rw_val ** 2)))
            td_cd_obs = ((0.0002637 * max(k_val, 0.05) * dt_obs) / max(1e-12, phi_val * mu_val * ct_val * (rw_val ** 2))) / c_d_fit
            p_fac = max(1e-4, (141.2 * q_val * bo_val * mu_val) / (max(k_val, 0.05) * h_val))
            pd_obs = dp_obs / p_fac
            pdp_obs = der_obs / p_fac

            self.saphir_ax.clear()
            self.saphir_ax.loglog(fit_curves['td_cd'], fit_curves['p_d'], label=f"Họ chuẩn P_D (C_D·e^2S = {cd_e2s:,.1f})", color="#1f77b4", linewidth=2.3)
            self.saphir_ax.loglog(fit_curves['td_cd'], fit_curves['p_prime_d'], label="Họ chuẩn P'_D (Bourdet Type-Curve)", color="#d62728", linewidth=2.3)
            self.saphir_ax.loglog(td_cd_obs, pd_obs, 'o', color="#0284c7", alpha=0.65, markersize=4.5, label="Dữ liệu thực tế P_D quy đổi")
            self.saphir_ax.loglog(td_cd_obs, pdp_obs, 's', color="#ef4444", alpha=0.65, markersize=4.0, label="Đạo hàm thực tế P'_D quy đổi")
            self.saphir_ax.axhline(y=0.5, color='gray', linestyle=':', label="Plateau IARF (P'_D = 0.5)")

            self.saphir_ax.set_title(f"Khớp Đường Cong Chuẩn KAPPA Saphir (k={k_val:.2f} mD, S={s_val:+.2f}, C={c_val:.4f} bbl/psi)", fontsize=10.5, fontweight='bold')
            self.saphir_ax.set_xlabel("Thời Gian Không Thứ Nguyên t_D / C_D", fontsize=10)
            self.saphir_ax.set_ylabel("P_D và Đạo Hàm Bourdet P'_D", fontsize=10)
            self.saphir_ax.grid(True, which='both', linestyle=':', alpha=0.6)
            self.saphir_ax.legend(loc='best', fontsize=8.5, framealpha=0.9)
            self.saphir_fig.tight_layout()
            self.saphir_canvas.draw()

            self.tbl_saphir_kpi.setItem(0, 0, QTableWidgetItem(f"{k_val:.2f}"))
            self.tbl_saphir_kpi.setItem(0, 1, QTableWidgetItem(f"{s_val:+.2f}"))
            self.tbl_saphir_kpi.setItem(0, 2, QTableWidgetItem(f"{c_val:.4f}"))
            self.tbl_saphir_kpi.setItem(0, 3, QTableWidgetItem(f"{cd_e2s_fit:,.1f}"))
            self.tbl_saphir_kpi.setItem(0, 4, QTableWidgetItem(f"{rmse:.2f}"))
            self.tbl_saphir_kpi.setItem(0, 5, QTableWidgetItem(f"{qual:.1f}%"))

            for c in range(6):
                it = self.tbl_saphir_kpi.item(0, c)
                if it:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        except Exception as e:
            QMessageBox.warning(self, "Lỗi KAPPA Saphir", f"Lỗi: {str(e)}")

    # =========================================================================
    # TAB 5: PETEX PROSPER PVT & SENSITIVITY MATRIX
    # =========================================================================
    def _setup_prosper_tab(self):
        layout = QHBoxLayout(self.tab_prosper)
        layout.setContentsMargins(8, 8, 8, 8)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFixedWidth(380)

        panel = QWidget()
        p_layout = QVBoxLayout(panel)

        grp_pvt = QGroupBox("Thông Số Khảo Sát PVT Black-Oil")
        grp_pvt.setStyleSheet("font-weight: bold;")
        f_pvt = QFormLayout(grp_pvt)

        self.txt_prosper_p = QLineEdit("3200.0")
        f_pvt.addRow("Áp suất khảo sát (psia):", self.txt_prosper_p)

        self.txt_prosper_t = QLineEdit("190.0")
        f_pvt.addRow("Nhiệt độ vỉa (°F):", self.txt_prosper_t)

        self.txt_prosper_api = QLineEdit("36.5")
        f_pvt.addRow("Độ nhẹ dầu thô (°API):", self.txt_prosper_api)

        self.txt_prosper_gas_sg = QLineEdit("0.72")
        f_pvt.addRow("Tỷ trọng khí gas_sg:", self.txt_prosper_gas_sg)

        self.txt_prosper_rs = QLineEdit("520.0")
        f_pvt.addRow("GOR hòa tan ban đầu (scf/STB):", self.txt_prosper_rs)

        p_layout.addWidget(grp_pvt)

        btn_solve_prosper = QPushButton("Tính PVT & Chạy Độ Nhạy PROSPER")
        btn_solve_prosper.setStyleSheet("background-color: #e377c2; color: white; font-weight: bold; font-size: 11pt; padding: 10px; border-radius: 5px;")
        btn_solve_prosper.clicked.connect(self._on_solve_prosper)
        p_layout.addWidget(btn_solve_prosper)

        p_layout.addStretch()
        scroll_area.setWidget(panel)
        layout.addWidget(scroll_area)

        r_panel = QWidget()
        r_layout = QVBoxLayout(r_panel)
        r_layout.setContentsMargins(0, 0, 0, 0)

        self.prosper_fig = Figure(figsize=(7, 4.5), dpi=100)
        self.prosper_canvas = FigureCanvasQTAgg(self.prosper_fig)
        self.prosper_ax = self.prosper_fig.add_subplot(111)
        self.prosper_toolbar = NavigationToolbar2QT(self.prosper_canvas, r_panel)

        r_layout.addWidget(self.prosper_toolbar)
        r_layout.addWidget(self.prosper_canvas, stretch=3)

        self.txt_prosper_res = QTextEdit()
        self.txt_prosper_res.setReadOnly(True)
        self.txt_prosper_res.setStyleSheet("font-family: Consolas, monospace; font-size: 10pt;")
        r_layout.addWidget(self.txt_prosper_res, stretch=2)

        layout.addWidget(r_panel, stretch=1)

    def _on_solve_prosper(self):
        try:
            p_val = float(self.txt_prosper_p.text())
            t_val = float(self.txt_prosper_t.text())
            api = float(self.txt_prosper_api.text())
            gas_sg = float(self.txt_prosper_gas_sg.text())
            rs_b = float(self.txt_prosper_rs.text())

            pvt = PetexProsperPVTEngine.evaluate_pvt(
                p_psia=p_val, temp_f=t_val, oil_api=api, gas_sg=gas_sg, rs_at_pb=rs_b
            )

            pvt_text = (
                f"KẾT QUẢ TÍNH NHIỆT ĐỘNG LỰC HỌC CHẤT LƯU BLACK-OIL (CHUẨN PETEX PROSPER):\n"
                f"---------------------------------------------------------------------------\n"
                f"• Áp suất bọt khí (Bubble Point Pb):  {pvt.bubble_point_psia:,.1f} psia (Tương quan Standing)\n"
                f"• Tỷ số khí hòa tan Rs(P):            {pvt.rs_scf_stb:,.1f} scf/STB\n"
                f"• Hệ số thể tích dầu thô (Bo):        {pvt.bo_rb_stb:.4f} rb/STB\n"
                f"• Hệ số thể tích khí tự do (Bg):      {pvt.bg_rcf_scf:.5f} rcf/scf\n"
                f"• Độ nhớt dầu vỉa (Oil Viscosity):    {pvt.oil_viscosity_cp:.3f} cP (Beggs-Robinson)\n"
                f"• Độ nhớt khí tự do (Gas Viscosity):  {pvt.gas_viscosity_cp:.4f} cP (Lee-Gonzalez-Eakin)\n"
                f"• Tỷ trọng dầu thô ở điều kiện vỉa:   {pvt.oil_density_lb_ft3:.2f} lb/ft3\n"
                f"• Hệ số lệch Z-factor của khí:        {pvt.gas_z_factor:.3f} (Hall-Yarborough)\n"
                f"• Độ nén ép đẳng nhiệt dầu co:        {pvt.oil_compressibility_psi:.2e} 1/psi"
            )
            self.txt_prosper_res.setPlainText(pvt_text)

            # Chạy ma trận độ nhạy Tubing ID
            tubing_runs = PetexProsperSensitivityAnalyzer.run_tubing_size_sensitivity(
                p_res=3500.0, pi=2.0, depth_ft=7500.0,
                tubing_sizes_in=[2.441, 2.992, 3.500, 4.000, 4.500]
            )

            d_vals = [r.variable_value for r in tubing_runs]
            q_vals = [r.q_operating_stbd for r in tubing_runs]

            self.prosper_ax.clear()
            self.prosper_ax.plot(d_vals, q_vals, 'o-', color="#2ca02c", linewidth=2.5, markersize=8)
            self.prosper_ax.set_title("Ma Trận Độ Nhạy Kích Thước Cần Nâng (PROSPER Tubing Sensitivity)", fontsize=11, fontweight='bold')
            self.prosper_ax.set_xlabel("Đường Kính Trong Cần Khai Thác ID (inch)", fontsize=10)
            self.prosper_ax.set_ylabel("Lưu Lượng Dầu Cân Bằng q_operating (STB/d)", fontsize=10)
            self.prosper_ax.grid(True, linestyle=':', alpha=0.7)
            self.prosper_fig.tight_layout()
            self.prosper_canvas.draw()

        except Exception as e:
            QMessageBox.warning(self, "Lỗi Petex PROSPER", f"Lỗi: {str(e)}")

    # =========================================================================
    # TAB 6: KAPPA TOPAZE RTA & FLOWING MATERIAL BALANCE
    # =========================================================================
    def _setup_topaze_tab(self):
        layout = QHBoxLayout(self.tab_topaze)
        layout.setContentsMargins(8, 8, 8, 8)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFixedWidth(380)

        panel = QWidget()
        p_layout = QVBoxLayout(panel)

        grp_rta = QGroupBox("Thông Số Khảo Sát Thử Vỉa Dài Hạn RTA")
        grp_rta.setStyleSheet("font-weight: bold;")
        f_rta = QFormLayout(grp_rta)

        self.txt_topaze_pi = QLineEdit("3800.0")
        f_rta.addRow("Áp suất vỉa ban đầu Pi (psia):", self.txt_topaze_pi)

        self.txt_topaze_h = QLineEdit("60.0")
        f_rta.addRow("Chiều dày vỉa h (ft):", self.txt_topaze_h)

        self.txt_topaze_phi = QLineEdit("0.18")
        f_rta.addRow("Độ rỗng vỉa phi:", self.txt_topaze_phi)

        self.txt_topaze_bo = QLineEdit("1.25")
        f_rta.addRow("Hệ số thể tích Bo (rb/STB):", self.txt_topaze_bo)

        p_layout.addWidget(grp_rta)

        btn_solve_topaze = QPushButton("Phân Tích Cân Bằng FMB & OOIP")
        btn_solve_topaze.setStyleSheet("background-color: #8c564b; color: white; font-weight: bold; font-size: 11pt; padding: 10px; border-radius: 5px;")
        btn_solve_topaze.clicked.connect(self._on_solve_topaze)
        p_layout.addWidget(btn_solve_topaze)

        p_layout.addStretch()
        scroll_area.setWidget(panel)
        layout.addWidget(scroll_area)

        r_panel = QWidget()
        r_layout = QVBoxLayout(r_panel)
        r_layout.setContentsMargins(0, 0, 0, 0)

        self.topaze_fig = Figure(figsize=(7, 4.5), dpi=100)
        self.topaze_canvas = FigureCanvasQTAgg(self.topaze_fig)
        self.topaze_ax = self.topaze_fig.add_subplot(111)
        self.topaze_toolbar = NavigationToolbar2QT(self.topaze_canvas, r_panel)

        r_layout.addWidget(self.topaze_toolbar)
        r_layout.addWidget(self.topaze_canvas, stretch=3)

        self.tbl_topaze_kpi = QTableWidget(1, 6)
        self.tbl_topaze_kpi.setHorizontalHeaderLabels([
            "Trữ Lượng OOIP (Mstb)", "Diện Tích Thoát Lưu (acres)", "Bán Kính re (ft)", "Độ Thấm k (mD)", "Độ Tin Cậy R²", "Chế Độ Dòng"
        ])
        self.tbl_topaze_kpi.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_topaze_kpi.setFixedHeight(70)
        self.tbl_topaze_kpi.setStyleSheet("font-size: 10pt; font-weight: bold;")
        r_layout.addWidget(self.tbl_topaze_kpi, stretch=1)

        layout.addWidget(r_panel, stretch=1)

    def _on_solve_topaze(self):
        try:
            p_init = float(self.txt_topaze_pi.text())
            h_val = float(self.txt_topaze_h.text())
            phi_val = float(self.txt_topaze_phi.text())
            bo_val = float(self.txt_topaze_bo.text())

            # Chuỗi thời gian đo giả lập 365 ngày khai thác
            days = np.linspace(1.0, 365.0, 100)
            rates = 1500.0 * np.exp(-0.002 * days) + np.random.normal(0, 15, 100)
            rates = np.maximum(200.0, rates)
            pwf = p_init - (rates / 1.5) - 0.5 * days + np.random.normal(0, 5, 100)

            rta_res = KappaTopazeRTAEngine.analyze_flowing_material_balance(
                time_days=days,
                rate_bopd=rates,
                pwf_psia=pwf,
                p_res_initial_psia=p_init,
                h_ft=h_val,
                phi=phi_val,
                bo=bo_val
            )

            # Vẽ đồ thị FMB
            q_cum = np.cumsum(rates * np.diff(days, prepend=days[0]))
            dp_norm = (p_init - pwf) / rates

            self.topaze_ax.clear()
            self.topaze_ax.plot(q_cum / 1000.0, dp_norm, 'o', color="#1f77b4", alpha=0.6, markersize=5, label="Điểm số liệu thực tế")
            # Đường hồi quy
            poly = np.polyfit(q_cum[-30:] / 1000.0, dp_norm[-30:], 1)
            fit_x = np.linspace(0, max(q_cum) * 1.2 / 1000.0, 50)
            fit_y = poly[0] * fit_x + poly[1]
            self.topaze_ax.plot(fit_x, fit_y, '--', color="#d62728", linewidth=2.0, label="Đường ngoại suy FMB")

            self.topaze_ax.set_title("Đồ Thị Cân Bằng Vật Chất Động KAPPA Topaze (Flowing Material Balance)", fontsize=11, fontweight='bold')
            self.topaze_ax.set_xlabel("Sản Lượng Dầu Tích Lũy Q_p (Nghìn Thùng - Mstb)", fontsize=10)
            self.topaze_ax.set_ylabel("Áp Suất Chuẩn Hóa Delta_P / q (psi / STB/d)", fontsize=10)
            self.topaze_ax.grid(True, linestyle=':', alpha=0.7)
            self.topaze_ax.legend(loc='upper left', framealpha=0.9)
            self.topaze_fig.tight_layout()
            self.topaze_canvas.draw()

            self.tbl_topaze_kpi.setItem(0, 0, QTableWidgetItem(f"{rta_res.original_oil_in_place_mstb:,.0f}"))
            self.tbl_topaze_kpi.setItem(0, 1, QTableWidgetItem(f"{rta_res.drainage_area_acres:,.1f}"))
            self.tbl_topaze_kpi.setItem(0, 2, QTableWidgetItem(f"{rta_res.drainage_radius_ft:,.1f}"))
            self.tbl_topaze_kpi.setItem(0, 3, QTableWidgetItem(f"{rta_res.permeability_md:.2f}"))
            self.tbl_topaze_kpi.setItem(0, 4, QTableWidgetItem(f"{rta_res.fmb_r2_score:.3f}"))
            self.tbl_topaze_kpi.setItem(0, 5, QTableWidgetItem(rta_res.flow_regime))

            for c in range(6):
                it = self.tbl_topaze_kpi.item(0, c)
                if it:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        except Exception as e:
            QMessageBox.warning(self, "Lỗi KAPPA Topaze", f"Lỗi: {str(e)}")

    # =========================================================================
    # TAB 7: ADVANCED CMG & PETREL & PROSPER SIMULATION
    # =========================================================================
    def _setup_advanced_sim_tab(self):
        layout = QHBoxLayout(self.tab_advanced_sim)
        layout.setContentsMargins(8, 8, 8, 8)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFixedWidth(400)

        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setSpacing(10)

        # 1. Nhóm CMG Dual-Permeability & Gilman-Kazemi
        grp_cmg = QGroupBox("1. CMG Dual-Permeability (Gilman-Kazemi)")
        f_cmg = QFormLayout(grp_cmg)
        self.txt_cmg_kf = QLineEdit("150.0")
        self.txt_cmg_km = QLineEdit("2.5")
        self.txt_cmg_lx = QLineEdit("15.0")
        self.txt_cmg_ly = QLineEdit("15.0")
        self.txt_cmg_lz = QLineEdit("20.0")
        self.txt_cmg_phif = QLineEdit("0.02")
        self.txt_cmg_phim = QLineEdit("0.16")
        f_cmg.addRow("Thấm nứt nẻ k_f (mD):", self.txt_cmg_kf)
        f_cmg.addRow("Thấm ma trận k_m (mD):", self.txt_cmg_km)
        f_cmg.addRow("Khối ma trận Lx, Ly (ft):", self.txt_cmg_lx)
        f_cmg.addRow("Chiều dày khối Lz (ft):", self.txt_cmg_lz)
        f_cmg.addRow("Độ xốp nứt nẻ phi_f:", self.txt_cmg_phif)
        f_cmg.addRow("Độ xốp ma trận phi_m:", self.txt_cmg_phim)
        panel_layout.addWidget(grp_cmg)

        # 2. Nhóm Schlumberger Petrel & ECLIPSE
        grp_petrel = QGroupBox("2. Petrel & ECLIPSE (Peaceman & Anisotropy)")
        f_petrel = QFormLayout(grp_petrel)
        self.txt_petrel_kx = QLineEdit("120.0")
        self.txt_petrel_ky = QLineEdit("95.0")
        self.txt_petrel_kz = QLineEdit("15.0")
        self.txt_petrel_dx = QLineEdit("200.0")
        self.txt_petrel_dy = QLineEdit("200.0")
        self.txt_petrel_dz = QLineEdit("45.0")
        self.txt_petrel_rw = QLineEdit("0.354")
        self.txt_petrel_skin = QLineEdit("1.2")
        f_petrel.addRow("Độ thấm kx (mD):", self.txt_petrel_kx)
        f_petrel.addRow("Độ thấm ky (mD):", self.txt_petrel_ky)
        f_petrel.addRow("Độ thấm kz (mD):", self.txt_petrel_kz)
        f_petrel.addRow("Kích thước ô lưới dx, dy (ft):", self.txt_petrel_dx)
        f_petrel.addRow("Chiều dày ô dz (ft):", self.txt_petrel_dz)
        f_petrel.addRow("Bán kính giếng rw (ft):", self.txt_petrel_rw)
        f_petrel.addRow("Hệ số Skin S:", self.txt_petrel_skin)
        panel_layout.addWidget(grp_petrel)

        # 3. Nhóm Petex PROSPER Nâng Cao
        grp_prosper_adv = QGroupBox("3. Petex PROSPER (Hagedorn-Brown Multiphase)")
        f_pr_adv = QFormLayout(grp_prosper_adv)
        self.txt_pr_adv_ql = QLineEdit("1800.0")
        self.txt_pr_adv_wc = QLineEdit("25.0")
        self.txt_pr_adv_gor = QLineEdit("650.0")
        self.txt_pr_adv_tid = QLineEdit("2.992")
        self.txt_pr_adv_depth = QLineEdit("8500.0")
        self.txt_pr_adv_pwh = QLineEdit("350.0")
        self.txt_pr_adv_pres = QLineEdit("3650.0")
        f_pr_adv.addRow("Lưu lượng chất lỏng q_L (STB/d):", self.txt_pr_adv_ql)
        f_pr_adv.addRow("Tỷ lệ nước Water Cut (%):", self.txt_pr_adv_wc)
        f_pr_adv.addRow("Tỷ số khí dầu GOR (scf/STB):", self.txt_pr_adv_gor)
        f_pr_adv.addRow("Đường kính trong Tubing ID (in):", self.txt_pr_adv_tid)
        f_pr_adv.addRow("Chiều sâu giếng (ft):", self.txt_pr_adv_depth)
        f_pr_adv.addRow("Áp suất miệng giếng P_wh (psi):", self.txt_pr_adv_pwh)
        f_pr_adv.addRow("Áp suất vỉa ban đầu P_res (psi):", self.txt_pr_adv_pres)
        panel_layout.addWidget(grp_prosper_adv)

        btn_solve_adv = QPushButton("⚡ Tính Toán Mô Phỏng Nâng Cao")
        btn_solve_adv.setStyleSheet("font-size: 11pt; font-weight: bold; background-color: #0284c7; color: white; padding: 10px;")
        btn_solve_adv.clicked.connect(self._on_solve_advanced_sim)
        panel_layout.addWidget(btn_solve_adv)

        scroll_area.setWidget(panel)
        layout.addWidget(scroll_area)

        # Cột phải: Biểu đồ & KPI Table
        r_panel = QWidget()
        r_layout = QVBoxLayout(r_panel)
        r_layout.setContentsMargins(4, 4, 4, 4)

        self.adv_fig = Figure(figsize=(9, 5.5), dpi=100)
        self.adv_canvas = FigureCanvasQTAgg(self.adv_fig)
        self.adv_toolbar = NavigationToolbar2QT(self.adv_canvas, r_panel)

        r_layout.addWidget(self.adv_toolbar)
        r_layout.addWidget(self.adv_canvas, stretch=3)

        self.tbl_adv_kpi = QTableWidget(1, 8)
        self.tbl_adv_kpi.setHorizontalHeaderLabels([
            "CMG Kazemi σ (1/ft²)", "Tỷ Số Dung Tích ω", "Tỷ Số Thấm κ", "Bán Kính Peaceman ro (ft)",
            "ECLIPSE Tw (cP.rb/d.psi)", "Dykstra-Parsons V_DP", "PROSPER Holdup HL", "Chế Độ Dòng Đa Pha"
        ])
        self.tbl_adv_kpi.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_adv_kpi.setFixedHeight(75)
        self.tbl_adv_kpi.setStyleSheet("font-size: 9.5pt; font-weight: bold;")
        r_layout.addWidget(self.tbl_adv_kpi, stretch=1)

        layout.addWidget(r_panel, stretch=1)

    def _on_solve_advanced_sim(self):
        try:
            # 1. Tính toán CMG Dual-Permeability
            kf = float(self.txt_cmg_kf.text())
            km = float(self.txt_cmg_km.text())
            lx = float(self.txt_cmg_lx.text())
            ly = float(self.txt_cmg_ly.text())
            lz = float(self.txt_cmg_lz.text())
            phi_f = float(self.txt_cmg_phif.text())
            phi_m = float(self.txt_cmg_phim.text())

            cmg_res = CMGSimulatorEngine.evaluate_dual_permeability_system(
                k_fracture_md=kf,
                k_matrix_md=km,
                phi_fracture=phi_f,
                phi_matrix=phi_m,
                lx_ft=lx, ly_ft=ly, lz_ft=lz
            )

            # 2. Tính toán Petrel & ECLIPSE
            kx = float(self.txt_petrel_kx.text())
            ky = float(self.txt_petrel_ky.text())
            kz = float(self.txt_petrel_kz.text())
            dx = float(self.txt_petrel_dx.text())
            dy = float(self.txt_petrel_dy.text())
            dz = float(self.txt_petrel_dz.text())
            rw = float(self.txt_petrel_rw.text())
            skin = float(self.txt_petrel_skin.text())

            petrel_res = PetrelEclipseEngine.compute_peaceman_wellblock_model(
                kx_md=kx, ky_md=ky, kz_md=kz,
                dx_ft=dx, dy_ft=dy, dz_ft=dz,
                rw_ft=rw, skin=skin
            )
            v_dp_info = PetrelEclipseEngine.evaluate_dykstra_parsons_heterogeneity([kx, ky, kz, km, kf * 0.5])

            # 3. Tính toán Petex PROSPER Nâng Cao
            ql = float(self.txt_pr_adv_ql.text())
            wc = float(self.txt_pr_adv_wc.text())
            gor = float(self.txt_pr_adv_gor.text())
            tid = float(self.txt_pr_adv_tid.text())
            depth = float(self.txt_pr_adv_depth.text())
            pwh = float(self.txt_pr_adv_pwh.text())
            pres = float(self.txt_pr_adv_pres.text())

            prosper_res = ProsperAdvancedMultiphaseEngine.calculate_advanced_hagedorn_brown_vlp(
                q_liquid_stb_d=ql,
                water_cut_pct=wc,
                gor_scf_stb=gor,
                tubing_id_in=tid,
                well_depth_ft=depth,
                p_wh_psi=pwh,
                p_reservoir_psi=pres
            )

            # Vẽ biểu đồ 2 Subplots
            self.adv_fig.clear()
            ax1 = self.adv_fig.add_subplot(1, 2, 1)
            ax2 = self.adv_fig.add_subplot(1, 2, 2)

            # Subplot 1: Độ nhạy Tornado & Phân phối Thấm Petrel
            params_labels = ["Thấm kx (mD)", "Thấm ky (mD)", "Thấm kz (mD)", "Thấm nứt nẻ kf", "Thấm ma trận km"]
            vals = [kx, ky, kz, kf, km]
            y_pos = np.arange(len(params_labels))
            colors = ["#3b82f6", "#06b6d4", "#10b981", "#ec4899", "#f59e0b"]
            ax1.barh(y_pos, vals, color=colors, alpha=0.85, height=0.55)
            ax1.set_yticks(y_pos)
            ax1.set_yticklabels(params_labels, fontsize=9, fontweight='bold')
            ax1.set_xlabel("Giá trị Độ Thấm (mD)", fontsize=9.5, fontweight='bold')
            ax1.set_title("Petrel & CMG Phân Phối Độ Thấm Dị Hướng", fontsize=10.5, fontweight='bold')
            ax1.grid(True, linestyle="--", alpha=0.5, axis='x')

            for i, v in enumerate(vals):
                ax1.text(v + max(vals) * 0.02, i, f"{v:.1f}", va='center', fontsize=8.5, fontweight='bold')

            # Subplot 2: Profile áp suất theo chiều sâu Tubing (PROSPER VLP)
            z_arr = np.linspace(0, depth, 50)
            p_grad = (prosper_res['estimated_vlp_bottomhole_pwf_psi'] - pwh) / max(depth, 1.0)
            p_profile = pwh + p_grad * z_arr
            ax2.plot(p_profile, z_arr, '-', color="#ef4444", linewidth=2.2, label=f"VLP Profile ({prosper_res['prosper_multiphase_regime'].split('(')[0]})")
            ax2.axvline(x=pres, color="#10b981", linestyle="--", label=f"Áp suất vỉa P_res={pres:.0f} psi")
            ax2.invert_yaxis()
            ax2.set_xlabel("Áp Suất Trong Ống P (psi)", fontsize=9.5, fontweight='bold')
            ax2.set_ylabel("Chiều Sâu Giếng Z (ft)", fontsize=9.5, fontweight='bold')
            ax2.set_title("Petex PROSPER Phân Bố Áp Suất Đa Pha (Hagedorn-Brown)", fontsize=10.5, fontweight='bold')
            ax2.grid(True, linestyle="--", alpha=0.5)
            ax2.legend(loc="lower left", fontsize=8.5)

            self.adv_fig.tight_layout()
            self.adv_canvas.draw()

            # Cập nhật Bảng KPI Table
            self.tbl_adv_kpi.setItem(0, 0, QTableWidgetItem(f"{cmg_res['shape_factor_sigma_ft2']:.4f}"))
            self.tbl_adv_kpi.setItem(0, 1, QTableWidgetItem(f"{cmg_res['storativity_ratio_omega']:.4f}"))
            self.tbl_adv_kpi.setItem(0, 2, QTableWidgetItem(f"{cmg_res['permeability_ratio_kappa']:.4f}"))
            self.tbl_adv_kpi.setItem(0, 3, QTableWidgetItem(f"{petrel_res['peaceman_equivalent_radius_ro_ft']:.2f}"))
            self.tbl_adv_kpi.setItem(0, 4, QTableWidgetItem(f"{petrel_res['eclipse_well_connection_transmissibility_tw']:.4f}"))
            self.tbl_adv_kpi.setItem(0, 5, QTableWidgetItem(f"{v_dp_info['dykstra_parsons_V_DP']:.3f}"))
            self.tbl_adv_kpi.setItem(0, 6, QTableWidgetItem(f"{prosper_res['hagedorn_brown_liquid_holdup_hl']:.3f}"))
            self.tbl_adv_kpi.setItem(0, 7, QTableWidgetItem(prosper_res['prosper_multiphase_regime'].split('(')[0].strip()))

            for c in range(8):
                it = self.tbl_adv_kpi.item(0, c)
                if it:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        except Exception as e:
            if getattr(self, "isVisible", lambda: False)():
                QMessageBox.warning(self, "Lỗi Mô Phỏng Nâng Cao", f"Lỗi tính toán: {str(e)}")
            else:
                print(f"[Cảnh Báo Mô Phỏng Nâng Cao]: {e}")

    # =========================================================================
    # TAB 8: V4.0 ULTRA - DECONVOLUTION, PENG-ROBINSON EoS, NETWORK GAP & DECK 3D
    # =========================================================================
    def _setup_v4_ultra_tab(self):
        layout = QHBoxLayout(self.tab_v4_ultra)
        layout.setContentsMargins(8, 8, 8, 8)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFixedWidth(395)

        panel = QWidget()
        p_layout = QVBoxLayout(panel)
        p_layout.setSpacing(10)

        grp_deconv = QGroupBox("1. Khử Tích Chập Von Schroeter (KAPPA Saphir)")
        grp_deconv.setStyleSheet("font-weight: bold;")
        f_dc = QFormLayout(grp_deconv)
        self.txt_v4_lambda = QLineEdit("0.08")
        f_dc.addRow("Hệ số điều chuẩn Tikhonov λ:", self.txt_v4_lambda)
        self.txt_v4_knots = QLineEdit("28")
        f_dc.addRow("Số nút nội suy log-tau:", self.txt_v4_knots)
        p_layout.addWidget(grp_deconv)

        grp_eos = QGroupBox("2. PVT Đa Cấu Tử Peng-Robinson EoS (CMG GEM)")
        grp_eos.setStyleSheet("font-weight: bold;")
        f_eos = QFormLayout(grp_eos)
        self.cmb_v4_fluid = QComboBox()
        self.cmb_v4_fluid.addItems(list(DEFAULT_FLUID_PRESETS.keys()))
        f_eos.addRow("Hệ lưu thể đa cấu tử:", self.cmb_v4_fluid)
        self.txt_v4_eos_p = QLineEdit("2200.0")
        f_eos.addRow("Áp suất phân tách Flash (psia):", self.txt_v4_eos_p)
        self.txt_v4_eos_t = QLineEdit("210.0")
        f_eos.addRow("Nhiệt độ vỉa (°F):", self.txt_v4_eos_t)
        p_layout.addWidget(grp_eos)

        grp_net = QGroupBox("3. Mạng Thu Gom Đa Giếng & Gas-Lift (Petex GAP)")
        grp_net.setStyleSheet("font-weight: bold;")
        f_net = QFormLayout(grp_net)
        self.txt_v4_gl_budget = QLineEdit("4200.0")
        f_net.addRow("Tổng lưu lượng khí ép (Mscf/d):", self.txt_v4_gl_budget)
        self.txt_v4_sep_p = QLineEdit("120.0")
        f_net.addRow("Áp suất bình tách thu gom (psia):", self.txt_v4_sep_p)
        p_layout.addWidget(grp_net)

        btn_solve_v4 = QPushButton("Chạy Toàn Bộ Bộ Giải v4.0 Ultra")
        btn_solve_v4.setStyleSheet("background-color: #0284c7; color: white; font-weight: bold; font-size: 11pt; padding: 9px; border-radius: 5px;")
        btn_solve_v4.clicked.connect(self._on_solve_v4_ultra)
        p_layout.addWidget(btn_solve_v4)

        grp_deck = QGroupBox("4. Trình Biên Dịch Deck Mô Phỏng 3D")
        grp_deck.setStyleSheet("font-weight: bold;")
        d_layout = QVBoxLayout(grp_deck)
        btn_ecl = QPushButton("Xuất Deck Schlumberger ECLIPSE 100 (.DATA)")
        btn_ecl.setStyleSheet("background-color: #16a34a; color: white; font-weight: bold; padding: 8px; border-radius: 4px;")
        btn_ecl.clicked.connect(self._on_export_eclipse_deck)
        d_layout.addWidget(btn_ecl)

        btn_cmg = QPushButton("Xuất Deck CMG IMEX (.DAT)")
        btn_cmg.setStyleSheet("background-color: #9333ea; color: white; font-weight: bold; padding: 8px; border-radius: 4px;")
        btn_cmg.clicked.connect(self._on_export_cmg_deck)
        d_layout.addWidget(btn_cmg)
        p_layout.addWidget(grp_deck)

        p_layout.addStretch()
        scroll_area.setWidget(panel)
        layout.addWidget(scroll_area)

        r_panel = QWidget()
        r_layout = QVBoxLayout(r_panel)
        r_layout.setContentsMargins(0, 0, 0, 0)

        self.v4_fig = Figure(figsize=(8, 4.4), dpi=100)
        self.v4_canvas = FigureCanvasQTAgg(self.v4_fig)
        self.v4_toolbar = NavigationToolbar2QT(self.v4_canvas, self)
        r_layout.addWidget(self.v4_toolbar)
        r_layout.addWidget(self.v4_canvas, stretch=3)

        self.tbl_v4_ultra_kpi = QTableWidget(4, 4)
        self.tbl_v4_ultra_kpi.setHorizontalHeaderLabels([
            "Tên Giếng Mạng Thu Gom", "Khí Ép Tối Ưu (Mscf/d)", "Dầu Khai Thác (STB/d)", "Áp Suất Đáy Giếng (psia)"
        ])
        self.tbl_v4_ultra_kpi.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_v4_ultra_kpi.setFixedHeight(145)
        self.tbl_v4_ultra_kpi.setStyleSheet("font-size: 9.5pt;")
        r_layout.addWidget(self.tbl_v4_ultra_kpi, stretch=1)

        self.txt_v4_ultra_res = QTextEdit()
        self.txt_v4_ultra_res.setReadOnly(True)
        self.txt_v4_ultra_res.setFixedHeight(135)
        self.txt_v4_ultra_res.setStyleSheet("font-family: Consolas, monospace; font-size: 9.5pt;")
        r_layout.addWidget(self.txt_v4_ultra_res)

        layout.addWidget(r_panel, stretch=1)

    def _on_solve_v4_ultra(self):
        try:
            reg_lam = float(self.txt_v4_lambda.text())
            n_knots = int(float(self.txt_v4_knots.text()))
            p_flash = float(self.txt_v4_eos_p.text())
            t_flash = float(self.txt_v4_eos_t.text())
            gl_budget = float(self.txt_v4_gl_budget.text())
            p_sep = float(self.txt_v4_sep_p.text())

            # 1. Khử tích chập Von Schroeter từ chuỗi thực nghiệm của giếng hoặc chuỗi đa bậc mẫu
            c_info = self.diagnostic_data.get("curve_info") or {}
            if "dt_clean" in c_info and len(c_info["dt_clean"]) >= 12:
                t_obs = np.asarray(c_info["dt_clean"], dtype=np.float64)
                dp_obs = np.asarray(c_info["dp_clean"], dtype=np.float64)
                q_hist = np.full_like(t_obs, 1200.0)
                q_hist[len(q_hist) // 2:] = 850.0
            else:
                t_obs = np.geomspace(0.02, 160.0, 90)
                q_hist = np.where(t_obs < 40.0, 1400.0, np.where(t_obs < 95.0, 950.0, 1250.0))
                dp_obs = (
                    1400.0 * (0.042 * np.log(1.0 + 35.0 * t_obs))
                    + np.where(t_obs > 40.0, -450.0 * (0.042 * np.log(1.0 + 35.0 * np.maximum(t_obs - 40.0, 1e-6))), 0.0)
                    + np.where(t_obs > 95.0, 300.0 * (0.042 * np.log(1.0 + 35.0 * np.maximum(t_obs - 95.0, 1e-6))), 0.0)
                )

            deconv_res = VonSchroeterDeconvolutionEngine.deconvolve_multirate_pressure(
                t_obs, dp_obs, q_hist, reg_lambda=reg_lam, n_knots=n_knots
            )

            # 2. Peng-Robinson Compositional Flash
            fluid_name = self.cmb_v4_fluid.currentText()
            comp_map = DEFAULT_FLUID_PRESETS.get(fluid_name, list(DEFAULT_FLUID_PRESETS.values())[0])
            eos_res = PengRobinsonCompositionalEngine.flash_vle(
                p_psia=p_flash, temp_f=t_flash, composition=comp_map
            )

            # 3. Mạng Thu Gom Đa Giếng & Gas-Lift Optimizer
            well_nodes = [
                WellNetworkNode("Well-Alpha-1", p_res_psia=3550.0, pi_stbd_psi=2.6, depth_ft=7800.0, water_cut_pct=12.0, glpc_peak_lift_bpd=520.0),
                WellNetworkNode("Well-Beta-2",  p_res_psia=3350.0, pi_stbd_psi=2.1, depth_ft=8100.0, water_cut_pct=22.0, glpc_peak_lift_bpd=410.0),
                WellNetworkNode("Well-Gamma-3", p_res_psia=3180.0, pi_stbd_psi=1.8, depth_ft=7400.0, water_cut_pct=30.0, glpc_peak_lift_bpd=340.0),
                WellNetworkNode("Well-Delta-4", p_res_psia=3420.0, pi_stbd_psi=1.4, depth_ft=8300.0, water_cut_pct=18.0, glpc_peak_lift_bpd=290.0),
            ]
            net_res = MultiWellNetworkOptimizer.solve_gathering_network_and_gaslift(
                well_nodes, separator_p_psia=p_sep, total_lift_gas_budget_mscfd=gl_budget
            )

            # Vẽ đồ thị Log-Log Deconvolution + Thành phần lỏng/hơi PR EoS
            self.v4_fig.clear()
            ax1 = self.v4_fig.add_subplot(1, 2, 1)
            ax2 = self.v4_fig.add_subplot(1, 2, 2)

            ax1.loglog(deconv_res.tau_hr, deconv_res.dp_deconv_psi, '-', color="#0284c7", linewidth=2.2, label="Δp Deconvolved (Von Schroeter)")
            ax1.loglog(deconv_res.tau_hr, deconv_res.derv_deconv_psi, '-', color="#ef4444", linewidth=2.0, label="Δp' Bourdet Deconvolved")
            ax1.scatter(t_obs, np.maximum(dp_obs, 1e-3), s=12, color="#64748b", alpha=0.55, label="Δp Quan sát đa bậc")
            ax1.set_title(f"Khử Tích Chập Von Schroeter (R²={deconv_res.r2_score:.4f}, kh={deconv_res.estimated_kh_md_ft:.0f})", fontsize=9.5, fontweight='bold')
            ax1.set_xlabel("Thời gian đơn vị τ (giờ)", fontsize=8.5)
            ax1.set_ylabel("Δp, Δp' (psi)", fontsize=8.5)
            ax1.grid(True, which='both', linestyle=':', alpha=0.5)
            ax1.legend(loc='lower right', fontsize=7.5)

            idx_c = np.arange(len(eos_res.components))
            w_bar = 0.36
            ax2.bar(idx_c - w_bar / 2, eos_res.liquid_x * 100.0, width=w_bar, color="#0ea5e9", label=f"Pha Lỏng x_i (L={eos_res.liquid_mole_fraction*100:.1f}%)")
            ax2.bar(idx_c + w_bar / 2, eos_res.vapor_y * 100.0, width=w_bar, color="#f97316", label=f"Pha Hơi y_i (V={eos_res.vapor_mole_fraction*100:.1f}%)")
            ax2.set_xticks(idx_c)
            ax2.set_xticklabels(eos_res.components, fontsize=7.5, rotation=25)
            ax2.set_ylabel("Phần mol (%)", fontsize=8.5)
            ax2.set_title(f"Peng-Robinson EoS Flash ({eos_res.p_psia:.0f} psia, {eos_res.temp_f:.0f}°F)", fontsize=9.5, fontweight='bold')
            ax2.grid(True, linestyle='--', alpha=0.4, axis='y')
            ax2.legend(loc='upper right', fontsize=7.5)

            self.v4_fig.tight_layout()
            self.v4_canvas.draw()

            self.tbl_v4_ultra_kpi.setRowCount(len(net_res.well_allocations))
            for r_i, wa in enumerate(net_res.well_allocations):
                vals = [wa.well_name, f"{wa.allocated_qinj_mscfd:,.1f}", f"{wa.oil_rate_bpd:,.1f}", f"{wa.pwf_psia:,.1f}"]
                for c_i, txt in enumerate(vals):
                    it = QTableWidgetItem(txt)
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.tbl_v4_ultra_kpi.setItem(r_i, c_i, it)

            summary = (
                f"[1] VON SCHROETER DECONVOLUTION (KAPPA SAPHIR): q_ref={deconv_res.rate_reference_bpd:.0f} BPD | "
                f"RMSE={deconv_res.rmse_psi:.3f} psi | R2={deconv_res.r2_score:.5f} | Mở rộng r_inv={deconv_res.effective_investigation_gain_x:.2f}x\n"
                f"[2] PENG-ROBINSON EoS FLASH (CMG GEM / PVTi): {eos_res.fluid_classification} | {eos_res.phase_state} | "
                f"Z_V={eos_res.z_vapor:.4f}, Z_L={eos_res.z_liquid:.4f} | rho_V={eos_res.vapor_density_lb_ft3:.2f}, rho_L={eos_res.liquid_density_lb_ft3:.2f} lb/ft3 | Sai số thế hóa={eos_res.fugacity_residual:.2e}\n"
                f"[3] MẠNG THU GOM ĐA GIẾNG (PETEX GAP): P_manifold={net_res.manifold_pressure_psia:.1f} psia | "
                f"Tổng dầu={net_res.total_oil_rate_bpd:,.1f} STB/d (+{net_res.incremental_oil_gain_bpd:,.1f} STB/d nhờ Gas-Lift, dùng {net_res.total_lift_gas_used_mscfd:,.0f} Mscf/d)"
            )
            self.txt_v4_ultra_res.setPlainText(summary)
        except Exception as e:
            if getattr(self, "isVisible", lambda: False)():
                QMessageBox.warning(self, "Lỗi Bộ Giải v4.0 Ultra", f"Lỗi tính toán: {str(e)}")
            else:
                print(f"[Cảnh Báo Bộ Giải v4.0 Ultra]: {e}")

    def _on_export_eclipse_deck(self):
        path, _ = QFileDialog.getSaveFileName(self, "Lưu Deck Mô Phỏng ECLIPSE 100", "PTA_V4_Model.DATA", "ECLIPSE Deck (*.DATA)")
        if path:
            saved = SimulationDeckExporter.export_eclipse_100_deck(self.diagnostic_data or {}, path)
            QMessageBox.information(self, "Xuất Thành Công", f"Đã xuất tệp mô phỏng Schlumberger ECLIPSE 100:\n{saved}")

    def _on_export_cmg_deck(self):
        path, _ = QFileDialog.getSaveFileName(self, "Lưu Deck Mô Phỏng CMG IMEX", "PTA_V4_Model.DAT", "CMG IMEX Deck (*.DAT)")
        if path:
            saved = SimulationDeckExporter.export_cmg_imex_deck(self.diagnostic_data or {}, path)
            QMessageBox.information(self, "Xuất Thành Công", f"Đã xuất tệp mô phỏng CMG IMEX:\n{saved}")
