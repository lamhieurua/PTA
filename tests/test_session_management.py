"""
Unit Tests cho Trình Quản Lý Phiên Làm Việc (Session Management) & Bộ Thu Thập Dữ Liệu Thử Vỉa.
Kiểm tra:
1. get_next_session_dir: tự động tăng số thứ tự phiên test_run_time_1, test_run_time_2, ...
2. collect_all_100_datasets: thu thập danh sách không trùng lặp từ các thư mục data.
3. determine_file_category: phân loại chuẩn xác 9 nhóm dữ liệu thử vỉa.
"""

import os
import pytest
from src.utils.session_manager import (
    get_next_session_dir,
    collect_all_100_datasets,
    determine_file_category
)

def test_get_next_session_dir_auto_increment(tmp_path):
    """
    Kiểm tra logic tự động tăng số thứ tự thư mục test_run_time_X.
    """
    base_dir = str(tmp_path / "reports")
    
    # Lần 1: Chưa có gì -> test_run_time_1
    s_dir1, idx1 = get_next_session_dir(base_dir)
    assert idx1 == 1
    assert os.path.basename(s_dir1) == "test_run_time_1"
    assert os.path.exists(s_dir1)
    
    # Lần 2: Đã có test_run_time_1 -> test_run_time_2
    s_dir2, idx2 = get_next_session_dir(base_dir)
    assert idx2 == 2
    assert os.path.basename(s_dir2) == "test_run_time_2"
    assert os.path.exists(s_dir2)
    
    # Lần 3: Đã có 1, 2 -> test_run_time_3
    s_dir3, idx3 = get_next_session_dir(base_dir)
    assert idx3 == 3
    assert os.path.basename(s_dir3) == "test_run_time_3"
    assert os.path.exists(s_dir3)

def test_collect_all_100_datasets():
    """
    Kiểm tra việc thu thập toàn bộ các tệp CSV trong thư mục data của project.
    """
    files = collect_all_100_datasets()
    assert len(files) == 100
    assert len(files) == len(set(files))  # Không có tệp nào bị trùng lặp
    for f in files:
        assert f.endswith('.csv')
        assert os.path.exists(f)

def test_determine_file_category_all_patterns():
    """
    Kiểm tra hàm phân loại nguồn gốc file.
    """
    assert determine_file_category("spe_towler_prob7_1.csv") == "SPE Towler Vol. 8"
    assert determine_file_category("gringarten_wd100.csv") == "Gringarten Type Curve"
    assert determine_file_category("petrobras_field_well4.csv") == "Petrobras Benchmark"
    assert determine_file_category("volve_well_15_9_f1b.csv") == "Equinor Volve Offshore"
    assert determine_file_category("downhole_electronic_gauge_survey.csv") == "Electronic Gauge"
    assert determine_file_category("dst_cycle_test_10md.csv") == "DST Cycle Benchmark"
    assert determine_file_category("spe_synthetic_channel.csv") == "SPE Synthetic Benchmark"
    assert determine_file_category("spe_case1_homogeneous.csv") == "SPE Classic Benchmark"
    assert determine_file_category("field_vietsovpetro_fractured_basement.csv") == "Extracted Real Field"
    assert determine_file_category("carry_city_well_29.csv") == "Extracted Real Field"
    assert determine_file_category("alpha_a1_buildup.csv") == "Extracted Real Field"
    assert determine_file_category("unknown_sample.csv") == "Field Sample"
