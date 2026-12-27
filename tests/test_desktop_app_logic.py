"""
Unit & Integration Tests cho Ứng Dụng Desktop Native PTA FlowRegime Studio (PyQt6).
Kiểm tra:
1. AnalysisWorker: luồng tính toán ngầm trả về kết quả đầy đủ không gây lỗi.
2. PTAFlowRegimeStudio: khởi tạo giao diện, menu, thanh trạng thái, và danh sách tệp.
3. PreferencesDialog & AboutDialog: nạp và lưu cấu hình hệ thống.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PyQt6.QtWidgets import QApplication

app = QApplication.instance()
if app is None:
    app = QApplication(sys.argv)

from src.ui.desktop_app import PTAFlowRegimeStudio, AnalysisWorker
from src.ui.preferences_dialog import PreferencesDialog, load_config, save_config
from src.ui.about_dialog import AboutDialog

def test_preferences_dialog_and_config(tmp_path):
    cfg = load_config()
    assert 'hardware_device' in cfg
    assert 'bourdet_smoothing_L' in cfg
    assert 'export_dpi' in cfg
    
    # Test dialog
    dlg = PreferencesDialog()
    assert dlg.windowTitle() == "Cài Đặt Ứng Dụng (Preferences)"
    assert dlg.spin_L.value() >= 0.05
    dlg.close()

def test_about_dialog():
    dlg = AboutDialog()
    assert "PTA FlowRegime Studio" in dlg.windowTitle()
    dlg.close()

def test_desktop_app_window_initialization():
    win = PTAFlowRegimeStudio()
    assert "PTA FlowRegime Studio" in win.windowTitle()
    assert win.canvas is not None
    assert win.file_list_widget is not None
    assert len(win.prob_bars) == 8
    
    # Test Recent files
    win.add_recent_file("e:/project/data/raw/benchmarks/spe_synthetic_channel.csv")
    assert len(win.recent_files) >= 1
    
    # Test toggle theme
    curr = win.current_theme
    win.toggle_theme()
    assert win.current_theme != curr
    win.toggle_theme()
    assert win.current_theme == curr
    
    win.close()

def test_analysis_worker_execution():
    test_csv = "e:/project/data/raw/benchmarks/spe_case1_homogeneous_wbs.csv"
    if not os.path.exists(test_csv):
        pytest.skip("Test file not found")
        
    worker = AnalysisWorker(test_csv, L_factor=0.25)
    
    result_holder = []
    error_holder = []
    
    worker.finished_signal.connect(lambda res: result_holder.append(res))
    worker.error_signal.connect(lambda err: error_holder.append(err))
    
    # Chạy trực tiếp run() để kiểm thử đồng bộ
    worker.run()
    
    assert len(error_holder) == 0
    assert len(result_holder) == 1
    res = result_holder[0]
    assert 'curve_info' in res
    assert 'dominant_regime' in res
    assert 'consensus_probs' in res
    assert 'comp_info' in res
    assert res['comp_info']['status_code'] in ['FULL', 'HIGH', 'PARTIAL', 'MISMATCH', 'UNVERIFIED']
    # Kiểm chứng trực tiếp nhãn đúng của SPE Case 1 (Homogeneous + WBS); bộ suy diễn
    # độ dốc rời rạc không lọc nhiễu trên dp sớm có thể báo giả Dual_Porosity.
    assert set(res['detected_regimes']) == {'WBS', 'IARF'}

def test_production_studio_dialog():
    from src.ui.production_studio import ProductionStudioDialog
    dlg = ProductionStudioDialog()
    assert "Studio" in dlg.windowTitle()
    assert dlg.tab_widget.count() in [6, 7, 8]
    # Kiểm tra các tab đã được nạp dữ liệu thành công
    assert dlg.tbl_nodal_kpi.item(0, 0) is not None
    assert dlg.tbl_valves.rowCount() >= 2
    assert len(dlg.txt_res_sep.toPlainText()) > 50
    if dlg.tab_widget.count() >= 7:
        assert dlg.tbl_adv_kpi.item(0, 0) is not None
    if dlg.tab_widget.count() == 8:
        assert dlg.tbl_v4_ultra_kpi.rowCount() >= 4
    dlg.close()


def test_manual_override_dialog_and_attention_heatmap():
    from src.ui.desktop_app import ManualOverrideDialog
    dlg = ManualOverrideDialog(['WBS', 'IARF'])
    assert "Ghi Đè Nhãn" in dlg.windowTitle()
    selected = dlg.get_selected_regimes()
    assert 'WBS' in selected
    assert 'IARF' in selected
    dlg.close()

    # Kiểm tra cửa sổ Studio với Attention Heatmap
    win = PTAFlowRegimeStudio()
    assert win.show_attention_heatmap is True
    assert win.chk_attention.isChecked()
    win.chk_attention.setChecked(False)
    assert win.show_attention_heatmap is False
    win.chk_attention.setChecked(True)
    assert win.show_attention_heatmap is True
    win.close()


def test_active_learning_step_coordinator(tmp_path):
    from src.agents.coordinator_agent import PTACoordinatorAgent
    t = np.logspace(-1, 2, 40)
    p = 50.0 * np.log(1.0 + 5.0 * t)
    
    coordinator = PTACoordinatorAgent()
    coordinator.resnet_agent.model_path = str(tmp_path / "r.pth")
    coordinator.transformer_agent.model_path = str(tmp_path / "t.pth")
    if getattr(coordinator, "mamba_agent", None) is not None:
        coordinator.mamba_agent.model_path = str(tmp_path / "m.pth")
    if getattr(coordinator, "kan_agent", None) is not None:
        coordinator.kan_agent.model_path = str(tmp_path / "k.pth")
    feedback_file = str(tmp_path / "test_feedback.json")
    
    updated = coordinator.active_learning_step(
        t, p, ['WBS', 'IARF'], feedback_file=feedback_file, epochs=2, lr=1e-5
    )
    
    assert 'dominant_regime' in updated
    assert 'consensus_predictions' in updated
    assert os.path.exists(feedback_file)
    assert 'attention_weights' in updated


def test_reservoir_input_dialog_and_slider_debounce_thread_safety():
    from src.ui.desktop_app import ReservoirInputDialog, BatchSummaryDialog
    dlg_in = ReservoirInputDialog({'q_bpd': 1850.0, 'h_ft': 65.0})
    out_in = dlg_in.get_inputs()
    assert out_in['q_bpd'] == 1850.0
    assert out_in['h_ft'] == 65.0
    dlg_in.close()

    # Kiểm tra BatchSummaryDialog hiển thị bảng tổng hợp nhiều giếng
    sample_rec = [{
        'file_name': 'well_a.csv',
        'file_path': 'well_a.csv',
        'curve_info': {'dt_clean': [0.1, 1.0, 10.0]},
        'dominant_regime': 'IARF',
        'detected_regimes': ['WBS', 'IARF'],
        'agreement_score': 94.5,
        'physics_parameters': {'k': 42.5, 'skin': 1.2, 'radius_of_investigation_m': 210.0},
        'comp_info': {'jaccard_similarity_pct': 100.0},
        'latency_ms': 18.2,
    }]
    b_dlg = BatchSummaryDialog(sample_rec, ".")
    assert b_dlg.table.rowCount() == 1
    assert b_dlg.table.item(0, 1).text() == 'well_a.csv'
    b_dlg.close()

    # Kiểm tra kéo thanh trượt liên tục không gây xung đột QThread
    win = PTAFlowRegimeStudio()
    for v in [15, 20, 25, 30, 35]:
        win.slider_L.setValue(v)
    assert win.lbl_L_val.text() == "0.35"
    win.close()

