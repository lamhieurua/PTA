# Script Thu Thap 47 Bo Du Lieu Moi
import os, sys, json, urllib.request, numpy as np, pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

PUBLIC_DATA_DIR = 'e:/project/data/raw/public_data'
MASTER_PETROBRAS = os.path.join(PUBLIC_DATA_DIR, 'petrobras_20000_well_tests_master.csv')

def generate_petrobras_additional_cases():
    print('Trích xuất 25 ca thử vỉa từ Petrobras Master...')
    if not os.path.exists(MASTER_PETROBRAS):
        print('Không tìm thấy Petrobras master')
        return []
    df_master = pd.read_csv(MASTER_PETROBRAS)
    t_cols = [f't{i}' for i in range(20)]
    dp_cols = [f'dp{i}' for i in range(20)]
    derp_cols = [f'derp{i}' for i in range(20)]
    
    model_groups = [
        ('corner', 'petrobras_corner_fault', 'Góc Đứt Gãy Vuông Góc'),
        ('u shaped', 'petrobras_u_shaped_barrier', 'Biên Chắn Hình Chữ U'),
        ('radial storage', 'petrobras_radial_storage', 'Hiệu Ứng Trữ Giếng'),
        ('closed', 'petrobras_closed_boundary', 'Vỉa Khép Kín PSS'),
        ('1 barrier', 'petrobras_single_barrier', 'Một Biên Đứt Gãy Kín')
    ]
    added = []
    for mod_name, file_prefix, desc in model_groups:
        sub_df = df_master[df_master['model'] == mod_name]
        if len(sub_df) < 5:
            continue
        sub_df = sub_df.sort_values(by='k').reset_index(drop=True)
        step_idx = max(1, len(sub_df) // 6)
        selected_rows = [sub_df.iloc[(i+1)*step_idx] for i in range(5)]
        for idx, row in enumerate(selected_rows, 1):
            fname = f'{file_prefix}_{idx:02d}.csv'
            fpath = os.path.join(PUBLIC_DATA_DIR, fname)
            t_vals = row[t_cols].values.astype(float)
            dp_vals = row[dp_cols].values.astype(float)
            derp_vals = row[derp_cols].values.astype(float)
            
            t_dense = np.logspace(np.log10(max(1e-4, t_vals[0])), np.log10(t_vals[-1]), 120)
            dp_dense = np.interp(np.log10(t_dense), np.log10(t_vals), dp_vals)
            derp_dense = np.interp(np.log10(t_dense), np.log10(t_vals), derp_vals)
            p_initial = 4500.0
            p_wf = p_initial - dp_dense
            df_case = pd.DataFrame({
                'time_hours': t_dense,
                'pressure_psia': p_wf,
                'delta_p': dp_dense,
                'bourdet_derivative': derp_dense,
                'k_md': row['k'],
                'skin': row['skin']
            })
            df_case.to_csv(fpath, index=False)
            print(f'  ✓ Đã lưu: {fname}')
            added.append({'filename': fname, 'category': 'Petrobras Benchmark', 'points': len(df_case), 'path': fpath})
    return added

def fetch_additional_volve_wells():
    print('Trích xuất thêm 2 giếng Volve...')
    url_volve = 'https://raw.githubusercontent.com/sgk2004/Volve-Dataset/master/Data/all_wells.csv'
    req = urllib.request.Request(url_volve, headers={'User-Agent': 'Mozilla/5.0'})
    added = []
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read()
        import io
        df_all = pd.read_csv(io.BytesIO(content))
        extra_wells = [
            ('NO 15/9-F-15 D', 'volve_well_15_9_f15d_welltest.csv', 'Equinor Volve Well 15/9-F-15 D'),
            ('NO 15/9-F-11 H', 'volve_well_15_9_f11h_welltest.csv', 'Equinor Volve Well 15/9-F-11 H')
        ]
        for w_code, fname, desc in extra_wells:
            w_df = df_all[df_all['WELL_BORE_CODE'] == w_code].copy()
            if len(w_df) == 0:
                continue
            valid = (w_df['AVG_DOWNHOLE_PRESSURE'] > 10.0) & np.isfinite(w_df['AVG_DOWNHOLE_PRESSURE'])
            w_valid = w_df[valid].copy()
            n_pts = min(180, len(w_valid))
            t_hours = np.arange(n_pts, dtype=float) * 24.0
            p_psia = w_valid['AVG_DOWNHOLE_PRESSURE'].values[:n_pts] * 14.5037738
            df_out = pd.DataFrame({'time_hours': t_hours, 'pressure_psia': p_psia})
            fpath = os.path.join(PUBLIC_DATA_DIR, fname)
            df_out.to_csv(fpath, index=False)
            print(f'  ✓ Đã lưu: {fname}')
            added.append({'filename': fname, 'category': 'Offshore Real Field Data', 'points': len(df_out), 'path': fpath})
    except Exception as e:
        print(f'Lỗi tải Volve: {e}')
    return added

def generate_spe_analytical_cases():
    print('Sinh 20 ca mô phỏng giải tích chuẩn SPE...')
    added = []
    # Fracture Linear (5 ca)
    xf_list = [50.0, 100.0, 200.0, 350.0, 500.0]
    for idx, xf in enumerate(xf_list, 1):
        fname = f'spe_synthetic_linear_flow_xf_{int(xf)}ft.csv'
        fpath = os.path.join(PUBLIC_DATA_DIR, fname)
        t = np.logspace(-3, 2.5, 150)
        p_i = 4000.0
        dp_linear = 40.0 * (100.0 / xf) * np.sqrt(t) / (1.0 + 0.1 * np.sqrt(t))
        dp_radial = 35.0 * (np.log(t + 0.05) + 6.0)
        dp = np.minimum(dp_linear * 1.5, dp_radial) + 15.0 * (1.0 - np.exp(-t / 0.02))
        p_wf = p_i - dp + np.random.normal(0, 0.4, size=len(t))
        df = pd.DataFrame({'time_hours': t, 'pressure_psia': p_wf})
        df.to_csv(fpath, index=False)
        print(f'  ✓ Đã lưu: {fname}')
        added.append({'filename': fname, 'category': 'SPE Synthetic Benchmark', 'points': len(df), 'path': fpath})
        
    # Bilinear (5 ca)
    fcd_list = [0.1, 0.5, 1.0, 2.0, 5.0]
    for idx, fcd in enumerate(fcd_list, 1):
        fcd_str = str(fcd).replace('.', '_')
        fname = f'spe_synthetic_bilinear_flow_fcd_{fcd_str}.csv'
        fpath = os.path.join(PUBLIC_DATA_DIR, fname)
        t = np.logspace(-3, 2.5, 150)
        p_i = 4200.0
        dp_bilinear = 45.0 * (1.0 / np.sqrt(fcd)) * (t ** 0.25) / (1.0 + 0.08 * (t ** 0.25))
        dp_radial = 40.0 * (np.log(t + 0.02) + 5.5)
        dp = np.minimum(dp_bilinear * 2.0, dp_radial) + 20.0 * (1.0 - np.exp(-t / 0.015))
        p_wf = p_i - dp + np.random.normal(0, 0.35, size=len(t))
        df = pd.DataFrame({'time_hours': t, 'pressure_psia': p_wf})
        df.to_csv(fpath, index=False)
        print(f'  ✓ Đã lưu: {fname}')
        added.append({'filename': fname, 'category': 'SPE Synthetic Benchmark', 'points': len(df), 'path': fpath})
        
    # Dual Porosity (5 ca)
    dp_configs = [(0.005, 1e-6), (0.01, 5e-6), (0.03, 1e-5), (0.08, 5e-5), (0.15, 1e-4)]
    for idx, (omg, lmb) in enumerate(dp_configs, 1):
        fname = f'spe_synthetic_dual_porosity_case_{idx:02d}.csv'
        fpath = os.path.join(PUBLIC_DATA_DIR, fname)
        t = np.logspace(-3, 2.7, 160)
        p_i = 4500.0
        dp_wbs = 200.0 * (1.0 - np.exp(-t / 0.03))
        dp_early = 15.0 * np.log(t / omg + 1.0)
        transition = 1.0 / (1.0 + np.exp(-(np.log10(t) - np.log10(1.0 / (lmb * 1e4))) * 2.5))
        dp_total = dp_wbs + dp_early + 25.0 * transition * np.log(t + 1.0)
        p_wf = p_i - dp_total + np.random.normal(0, 0.4, size=len(t))
        df = pd.DataFrame({'time_hours': t, 'pressure_psia': p_wf})
        df.to_csv(fpath, index=False)
        print(f'  ✓ Đã lưu: {fname}')
        added.append({'filename': fname, 'category': 'SPE Synthetic Benchmark', 'points': len(df), 'path': fpath})
        
    # Constant Pressure Boundary (5 ca)
    dist_list = [100, 250, 500, 1000, 2000]
    for idx, dist in enumerate(dist_list, 1):
        fname = f'spe_synthetic_constant_pressure_dist_{dist}m.csv'
        fpath = os.path.join(PUBLIC_DATA_DIR, fname)
        t = np.logspace(-3, 2.8, 160)
        p_i = 4300.0
        t_bound = (dist / 100.0) ** 1.8 * 0.08
        dp_radial = 38.0 * (np.log(t + 0.01) + 6.0)
        decay = np.exp(-np.maximum(0, t - t_bound) / (t_bound * 0.8))
        dp = dp_radial * (1.0 - 0.7 * (1.0 - decay)) + 30.0 * (1.0 - np.exp(-t / 0.02))
        p_wf = p_i - dp + np.random.normal(0, 0.35, size=len(t))
        df = pd.DataFrame({'time_hours': t, 'pressure_psia': p_wf})
        df.to_csv(fpath, index=False)
        print(f'  ✓ Đã lưu: {fname}')
        added.append({'filename': fname, 'category': 'SPE Synthetic Benchmark', 'points': len(df), 'path': fpath})
    return added

if __name__ == '__main__':
    all_new = []
    all_new.extend(generate_petrobras_additional_cases())
    all_new.extend(fetch_additional_volve_wells())
    all_new.extend(generate_spe_analytical_cases())
    print(f'Tổng số bộ dữ liệu mới đã bổ sung: {len(all_new)}')
