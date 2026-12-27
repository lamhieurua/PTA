"""
Session Management & Dataset Aggregator for PTA Testing Pipeline.
Quản lý các phiên chạy kiểm thử (test_run_time_1, test_run_time_2, ...),
thu thập bộ dữ liệu CSV và phân loại nguồn dữ liệu bằng đường dẫn động an toàn.
"""

import os
from typing import List, Optional, Tuple
from src.utils.paths import get_project_root, get_reports_dir


def get_next_session_dir(base_reports_dir: Optional[str] = None) -> Tuple[str, int]:
    """
    Tự động xác định thư mục phiên kiểm thử tiếp theo dưới thư mục báo cáo hiện hành.
    """
    reports_dir = base_reports_dir if base_reports_dir is not None else get_reports_dir()
    os.makedirs(reports_dir, exist_ok=True)
    idx = 1
    while True:
        candidate = os.path.join(reports_dir, f"test_run_time_{idx}")
        if not os.path.exists(candidate):
            os.makedirs(candidate, exist_ok=True)
            return candidate, idx
        idx += 1


def collect_all_100_datasets(project_root: Optional[str] = None) -> List[str]:
    """Thu thập danh sách các tệp CSV nền (data/raw/public_data, extracted, benchmarks, raw)."""
    root = project_root if project_root is not None else get_project_root()
    dirs = [
        os.path.join(root, 'data', 'raw', 'public_data'),
        os.path.join(root, 'data', 'raw', 'extracted'),
        os.path.join(root, 'data', 'raw', 'benchmarks'),
        os.path.join(root, 'data', 'raw'),
    ]
    all_files: List[str] = []
    seen = set()
    for d in dirs:
        if not os.path.exists(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith('.csv'):
                p = os.path.abspath(os.path.join(d, f))
                if p not in seen:
                    seen.add(p)
                    all_files.append(p)
    return all_files


def collect_all_1000_datasets(project_root: Optional[str] = None) -> List[str]:
    """Thu thập toàn bộ 1.000 tệp CSV thử vỉa trong data/raw/ và data/raw/expanded_900/."""
    root = project_root if project_root is not None else get_project_root()
    base_100 = collect_all_100_datasets(project_root=root)
    seen = set(base_100)
    all_files = list(base_100)

    exp_dir = os.path.join(root, 'data', 'raw', 'expanded_900')
    if os.path.exists(exp_dir):
        for f in sorted(os.listdir(exp_dir)):
            if f.endswith('.csv'):
                p = os.path.abspath(os.path.join(exp_dir, f))
                if p not in seen:
                    seen.add(p)
                    all_files.append(p)
    return all_files


def determine_file_category(fpath: str) -> str:
    """Phân loại nguồn gốc hiển thị của tệp dữ liệu thử vỉa dựa trên tên tệp."""
    fn = os.path.basename(fpath).lower()
    if 'spe_towler' in fn:
        return "SPE Towler Vol. 8"
    elif 'gringarten' in fn:
        return "Gringarten Type Curve"
    elif 'petrobras_cenpes' in fn:
        return "Petrobras CENPES Official"
    elif 'petrobras' in fn:
        return "Petrobras Benchmark"
    elif 'volve_official' in fn or 'volve' in fn:
        return "Equinor Volve Offshore"
    elif 'dtu_andrianov' in fn or 'gauge' in fn or 'virtual_flow' in fn:
        return "Electronic Gauge"
    elif 'welltesting_jl' in fn or 'pyreservoir' in fn:
        return "University / SPE Official"
    elif 'dst' in fn:
        return "DST Cycle Benchmark"
    elif 'spe_synthetic' in fn:
        return "SPE Synthetic Benchmark"
    elif 'spe_case' in fn:
        return "SPE Classic Benchmark"
    elif 'field_' in fn or 'vietsovpetro' in fn or 'carry_city' in fn or 'alpha_a1' in fn:
        return "Extracted Real Field"
    else:
        return "Field Sample"
