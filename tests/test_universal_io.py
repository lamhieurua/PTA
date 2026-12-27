"""
Unit Tests cho Trình Xem Tệp Phổ Quát (Universal File Viewer) và Hộp Thoại Xuất Đa Định Dạng (Universal Export Dialog).
Kiểm tra:
1. UniversalFileViewerWidget: nạp được CSV, TSV, TXT, JSON, và tệp nhị phân hex inspector.
2. UniversalExportDialog: xuất kết quả sang Excel (.xlsx), CSV (.csv), TSV (.tsv), JSON (.json), Markdown (.md), HTML (.html).
"""

import os
import sys
import json
import pytest
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PyQt6.QtWidgets import QApplication

# Đảm bảo có QApplication instance
app = QApplication.instance()
if app is None:
    app = QApplication(sys.argv)

from src.ui.universal_viewer import UniversalFileViewerWidget
from src.ui.export_dialog import UniversalExportDialog
from src.data.generator import FLOW_REGIMES

@pytest.fixture
def sample_diagnostic_data():
    t_grid = np.logspace(-2, 3, 50)
    dp_res = 20.0 * np.sqrt(t_grid)
    derv_res = 10.0 * np.sqrt(t_grid)
    
    fig = Figure()
    ax = fig.add_subplot(111)
    ax.loglog(t_grid, dp_res)
    
    return {
        'file_name': 'test_well_sample.csv',
        'file_path': 'e:/project/data/raw/benchmarks/spe_synthetic_channel.csv',
        'curve_info': {
            'dt_clean': t_grid,
            'dp_clean': dp_res,
            't_grid': t_grid,
            'dp_res': dp_res,
            'derv_res': derv_res
        },
        'dominant_regime': 'IARF',
        'detected_regimes': ['WBS', 'IARF'],
        'consensus_probs': {r: (0.9 if r in ['WBS', 'IARF'] else 0.05) for r in FLOW_REGIMES},
        'resnet_probs': {r: (0.95 if r in ['WBS', 'IARF'] else 0.02) for r in FLOW_REGIMES},
        'trans_probs': {r: (0.85 if r in ['WBS', 'IARF'] else 0.08) for r in FLOW_REGIMES},
        'weight_info': {'resnet': 0.45, 'transformer': 0.55, 'entropy_resnet': 0.2, 'entropy_transformer': 0.3},
        'agreement_score': 92.5,
        'conf_level': 'HIGH CONFIDENCE',
        'eng_regimes': ['WBS', 'IARF'],
        'eng_model': 'Vỉa Vô Hạn Đồng Nhất',
        'eng_notes': 'Hiệu ứng trữ giếng ban đầu chuyển tiếp sang dòng hướng tâm.',
        'comp_info': {
            'jaccard_similarity_pct': 100.0,
            'precision_pct': 100.0,
            'recall_pct': 100.0,
            'f1_score': 1.0,
            'match_status': 'FULL MATCH (100% Khớp hoàn toàn)',
            'status_code': 'FULL',
            'common_regimes': ['WBS', 'IARF'],
            'engineer_only': [],
            'ai_only': []
        },
        'figure': fig
    }

def test_universal_viewer_load_csv_and_text(tmp_path):
    viewer = UniversalFileViewerWidget()
    
    # 1. Tạo file CSV tạm
    csv_file = str(tmp_path / "sample.csv")
    df = pd.DataFrame({'time': [1, 2, 3], 'pressure': [100, 200, 300]})
    df.to_csv(csv_file, index=False)
    
    ok = viewer.load_file(csv_file)
    assert ok is True
    assert viewer.current_dataframe is not None
    assert viewer.btn_analyze.isEnabled() is True
    assert viewer.tab_widget.currentIndex() == 0  # Tab bảng
    
    # 2. Tạo file text / log tạm
    txt_file = str(tmp_path / "sample.log")
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write("Line 1: Log info\nLine 2: Ready\n")
        
    ok_txt = viewer.load_file(txt_file)
    assert ok_txt is True
    assert "Log info" in viewer.text_editor.toPlainText()

def test_universal_viewer_load_binary_hex(tmp_path):
    viewer = UniversalFileViewerWidget()
    bin_file = str(tmp_path / "sample.bin")
    with open(bin_file, 'wb') as f:
        f.write(bytes([0x00, 0x01, 0x02, 0xFF, 0xFE, 0x41, 0x42, 0x43]))
        
    ok = viewer.load_file(bin_file)
    assert ok is True
    hex_content = viewer.hex_editor.toPlainText()
    assert "00 01 02 FF FE 41 42 43" in hex_content

def test_export_dialog_excel_export(sample_diagnostic_data, tmp_path):
    dlg = UniversalExportDialog(sample_diagnostic_data)
    out_xlsx = str(tmp_path / "output_test.xlsx")
    
    dlg.export_excel(out_xlsx)
    assert os.path.exists(out_xlsx)
    assert os.path.getsize(out_xlsx) > 1000
    
    # Kiểm tra các Sheet trong Excel kiểm thử kỹ sư
    excel_file = pd.ExcelFile(out_xlsx)
    assert 'Du_Lieu_Va_Tinh_Toan' in excel_file.sheet_names
    assert 'Ket_Qua_Thong_So_Via' in excel_file.sheet_names
    assert 'Xac_Suat_Dong_Chay' in excel_file.sheet_names

def test_export_dialog_csv_tsv_json_md_html(sample_diagnostic_data, tmp_path):
    dlg = UniversalExportDialog(sample_diagnostic_data)
    
    # CSV & TSV
    out_csv = str(tmp_path / "test.csv")
    out_tsv = str(tmp_path / "test.tsv")
    dlg.export_csv(out_csv, sep=',')
    dlg.export_csv(out_tsv, sep='\t')
    assert os.path.exists(out_csv)
    assert os.path.exists(out_tsv)
    
    # JSON
    out_json = str(tmp_path / "test.json")
    dlg.export_json(out_json)
    assert os.path.exists(out_json)
    with open(out_json, 'r', encoding='utf-8') as jf:
        data = json.load(jf)
        assert data['dominant_regime'] == 'IARF'
        assert data['comp_info']['status_code'] == 'FULL'
        
    # Markdown
    out_md = str(tmp_path / "test.md")
    dlg.export_markdown(out_md)
    assert os.path.exists(out_md)
    with open(out_md, 'r', encoding='utf-8') as mf:
        content = mf.read()
        assert "FULL MATCH" in content
        assert "WBS" in content
        
    # HTML
    out_html = str(tmp_path / "test.html")
    dlg.export_html(out_html)
    assert os.path.exists(out_html)
    with open(out_html, 'r', encoding='utf-8') as hf:
        h_content = hf.read()
        assert "PTA FLOW REGIME DIAGNOSTIC REPORT" in h_content
