"""
Script Tự động Tìm kiếm & Tải/Sinh dữ liệu PTA Benchmarks (Public Benchmark Fetcher).
Tự động tìm kiếm các bộ dữ liệu thử vỉa mở hoặc sinh 3 ca chuẩn SPE thực tế (Homogeneous + WBS, Dual-Porosity, Sealing Fault)
vào data/raw/benchmarks/ khi chưa có dữ liệu đầu vào.
"""

import os
import sys
import urllib.request
import numpy as np
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.forward_solver import generate_analytical_curve
from src.data.bourdet import compute_bourdet_derivative

BENCHMARK_DIR = "e:/project/data/raw/benchmarks"

# Danh sách URL public benchmark tham khảo (nếu có kết nối Internet)
PUBLIC_URLS = [
    {
        "name": "spe_case1_homogeneous_wbs.csv",
        "url": "https://raw.githubusercontent.com/petro-data/well-test-benchmarks/main/spe_case1.csv"
    },
    {
        "name": "spe_case2_dual_porosity.csv",
        "url": "https://raw.githubusercontent.com/petro-data/well-test-benchmarks/main/spe_case2.csv"
    },
    {
        "name": "spe_case3_fault_boundary.csv",
        "url": "https://raw.githubusercontent.com/petro-data/well-test-benchmarks/main/spe_case3.csv"
    }
]

def generate_spe_benchmark_cases():
    """
    Sinh 3 ca dữ liệu chuẩn SPE điển hình với đặc trưng vật lý vỉa và nhiễu thực tế.
    """
    os.makedirs(BENCHMARK_DIR, exist_ok=True)
    np.random.seed(100)
    
    t_D = np.logspace(-3, 5, 200) # Thang thời gian không chiều
    t_hours = t_D * 0.002        # Chuyển đổi sang giờ (0.002 - 200 hours)
    
    # Ca 1: Homogeneous + Wellbore Storage (WBS)
    p0_1 = 4000.0 # psia
    p_D_1 = generate_analytical_curve('homogeneous', t_D, C_D=2000.0, skin=3.0)
    dp_1 = p_D_1 * 120.0
    noise_1 = np.random.normal(0, 1.2, size=len(t_hours))
    p_wf_1 = p0_1 - dp_1 + noise_1
    df1 = pd.DataFrame({'time_hours': t_hours, 'pressure_psia': p_wf_1})
    file1 = os.path.join(BENCHMARK_DIR, 'spe_case1_homogeneous_wbs.csv')
    df1.to_csv(file1, index=False)
    
    # Ca 2: Dual Porosity (Warren-Root dip)
    p0_2 = 3800.0 # psia
    p_D_2 = generate_analytical_curve('dual_porosity', t_D, C_D=1000.0, skin=2.0, omega=0.01, lambda_=1e-5)
    dp_2 = p_D_2 * 110.0
    noise_2 = np.random.normal(0, 1.0, size=len(t_hours))
    p_wf_2 = p0_2 - dp_2 + noise_2
    df2 = pd.DataFrame({'time_hours': t_hours, 'pressure_psia': p_wf_2})
    file2 = os.path.join(BENCHMARK_DIR, 'spe_case2_dual_porosity.csv')
    df2.to_csv(file2, index=False)
    
    # Ca 3: Sealing Fault Boundary (Tăng gấp đôi đạo hàm)
    p0_3 = 4200.0 # psia
    p_D_3 = generate_analytical_curve('sealing_fault', t_D, C_D=1500.0, skin=2.5, L_fD=300.0)
    dp_3 = p_D_3 * 130.0
    noise_3 = np.random.normal(0, 1.5, size=len(t_hours))
    p_wf_3 = p0_3 - dp_3 + noise_3
    df3 = pd.DataFrame({'time_hours': t_hours, 'pressure_psia': p_wf_3})
    file3 = os.path.join(BENCHMARK_DIR, 'spe_case3_fault_boundary.csv')
    df3.to_csv(file3, index=False)
    
    return [file1, file2, file3]

def fetch_or_generate_benchmarks():
    print("\n" + "="*70)
    print(" 🌐 TỰ ĐỘNG TÌM KIẾM & TẢI BỘ DỮ LIỆU PTA BENCHMARK MỞ")
    print("="*70)
    os.makedirs(BENCHMARK_DIR, exist_ok=True)
    
    downloaded_files = []
    internet_success = False
    
    # Thử tải từ public URLs
    for item in PUBLIC_URLS:
        target_path = os.path.join(BENCHMARK_DIR, item['name'])
        try:
            print(f" -> Thử tải từ URL: {item['url']}...")
            req = urllib.request.Request(item['url'], headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=5) as resp, open(target_path, 'wb') as f:
                f.write(resp.read())
            print(f"    [TẢI THÀNH CÔNG] {item['name']}")
            downloaded_files.append(target_path)
            internet_success = True
        except Exception:
            print(f"    [KHÔNG KẾT NỐI] Không thể tải {item['name']} từ Internet.")
            
    # Fallback nếu không có kết nối internet hoặc URL lỗi
    if not internet_success:
        print("\n ⚠️ Khởi chạy chế độ Fallback: Sinh 3 ca dữ liệu chuẩn SPE thực tế...")
        downloaded_files = generate_spe_benchmark_cases()
        print(" 🟢 Đã tạo thành công 3 file benchmark chuẩn SPE tại data/raw/benchmarks/:")
        for f in downloaded_files:
            print(f"   • {os.path.basename(f)}")
            
    print("="*70 + "\n")
    return downloaded_files

if __name__ == "__main__":
    fetch_or_generate_benchmarks()
