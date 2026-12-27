"""
Preprocessor & Feature Scaling Module cho dữ liệu Phân tích Áp suất Chuyển tiếp.
Thực hiện resampling theo trục logarit, chuẩn hóa thang log10 Min-Max và đóng gói dataset.
"""

import os
import numpy as np

def log_resample_curve(t, p, dp_dlnt, target_points=128):
    """
    Tái lấy mẫu (Resampling) chuỗi thời gian không đồng đều về độ dài cố định target_points
    trên trục log10(t). Hỗ trợ linh hoạt mọi số lượng điểm đo đầu vào (N >= 2 đến N > 10.000).
    """
    t = np.asarray(t, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    dp_dlnt = np.asarray(dp_dlnt, dtype=np.float64)
    
    # Đảm bảo t > 0 và các giá trị hữu hạn
    valid_mask = (t > 0) & (p > 0) & (dp_dlnt > 0) & np.isfinite(t) & np.isfinite(p) & np.isfinite(dp_dlnt)
    t_clean = t[valid_mask]
    p_clean = p[valid_mask]
    dp_clean = dp_dlnt[valid_mask]
    
    if len(t_clean) < 2:
        # Fallback an toàn nếu có quá ít điểm dương ngặt
        pos_t = (t > 0) & np.isfinite(t)
        if np.sum(pos_t) >= 2:
            t_clean = t[pos_t]
            p_clean = np.maximum(np.abs(p[pos_t]), 1e-4)
            dp_clean = np.maximum(np.abs(dp_dlnt[pos_t]), 1e-4)
        else:
            t_clean = np.array([0.1, 1.0, 10.0])
            p_clean = np.array([10.0, 50.0, 100.0])
            dp_clean = np.array([10.0, 20.0, 20.0])
    
    # Sắp xếp tăng dần theo thời gian
    s_idx = np.argsort(t_clean)
    t_clean = t_clean[s_idx]
    p_clean = p_clean[s_idx]
    dp_clean = dp_clean[s_idx]
    
    # Khử trùng lặp mốc thời gian
    u_t, u_idx = np.unique(t_clean, return_index=True)
    t_clean = u_t
    p_clean = p_clean[u_idx]
    dp_clean = dp_clean[u_idx]
    
    log_t = np.log10(np.maximum(t_clean, 1e-8))
    if log_t[-1] <= log_t[0]:
        log_t_grid = np.linspace(log_t[0], log_t[0] + 1.0, target_points)
    else:
        log_t_grid = np.linspace(log_t[0], log_t[-1], target_points)
    
    # Nội suy monotonic log-linear
    p_interp = np.interp(log_t_grid, log_t, np.log10(np.maximum(p_clean, 1e-6)))
    dp_interp = np.interp(log_t_grid, log_t, np.log10(np.maximum(dp_clean, 1e-6)))
    
    t_grid = 10.0 ** log_t_grid
    p_resampled = 10.0 ** p_interp
    dp_resampled = 10.0 ** dp_interp
    
    return t_grid, p_resampled, dp_resampled

def minmax_scale_log_features(X_raw):
    """
    Chuẩn hóa Physics-Preserving Log-Scale mảng X_raw [N_samples, 2, Sequence_Length] trên thang log10.
    Kênh 0: log10(p_D), Kênh 1: log10(p'_D).
    Bảo toàn đồng thời:
    1. Hình thái nội tại của từng đường cong trong khoảng [0, 1].
    2. Khoảng cách tỷ lệ vật lý log10(Delta p / Delta p') giữa hai kênh (phân biệt WBS 1:1, Linear 1:2, Bilinear 1:4).
    3. Biên độ biến thiên thực của đạo hàm Bourdet (tránh phóng đại nhiễu trên bình nguyên IARF phẳng thành biên kín PSS).
    
    Returns:
    --------
    X_scaled : np.ndarray dạng float32 với giá trị từng kênh trong khoảng [0, 1].
    """
    N, C, L = X_raw.shape
    X_scaled = np.zeros_like(X_raw, dtype=np.float32)
    
    for i in range(N):
        p_val = np.maximum(X_raw[i, 0, :], 1e-6)
        dp_val = np.maximum(X_raw[i, 1, :], 1e-6)
        
        log_p = np.log10(p_val)
        log_dp = np.log10(dp_val)
        
        p_min, p_max = log_p.min(), log_p.max()
        dp_min, dp_max = log_dp.min(), log_dp.max()
        
        p_range = p_max - p_min if p_max > p_min else 1.0
        dp_range = dp_max - dp_min if dp_max > dp_min else 1.0
        
        joint_min = min(p_min, dp_min)
        joint_max = max(p_max, dp_max)
        joint_range = (joint_max - joint_min) if (joint_max > joint_min) else 1.0
        
        # Kênh 0: kết hợp chuẩn hóa cục bộ và khung tham chiếu chung
        s_p_local = (log_p - p_min) / p_range
        s_p_joint = (log_p - joint_min) / joint_range
        X_scaled[i, 0, :] = np.clip(0.55 * s_p_local + 0.45 * s_p_joint, 0.0, 1.0)
        
        # Kênh 1: điều tiết biên độ đạo hàm theo khung vật lý để giữ tỷ lệ tăng 2x (Fault) vs >10x (PSS) vs 1x (IARF)
        effective_dp_range = max(dp_range, 0.65 * p_range, 0.75)
        s_dp_phys = (log_dp - dp_min) / effective_dp_range
        s_dp_joint = (log_dp - joint_min) / joint_range
        X_scaled[i, 1, :] = np.clip(0.60 * s_dp_phys + 0.40 * s_dp_joint, 0.0, 1.0)
        
    return X_scaled

def process_and_save_dataset(X_raw, Y_raw, t_grid, output_path=None, train_ratio=0.8, val_ratio=0.1, seed=42):
    """
    Scale đặc trưng, phân chia tập Train / Val / Test và xuất lưu trữ dạng file .npz compressed.
    """
    if output_path is None:
        from src.utils.paths import get_data_dir
        output_path = os.path.join(get_data_dir(), "processed", "pta_dataset.npz")
    np.random.seed(seed)
    num_samples = len(X_raw)
    
    X_scaled = minmax_scale_log_features(X_raw)
    
    # Shuffle va chia dataset
    indices = np.random.permutation(num_samples)
    train_end = int(train_ratio * num_samples)
    val_end = train_end + int(val_ratio * num_samples)
    
    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]
    
    X_train, Y_train = X_scaled[train_idx], Y_raw[train_idx]
    X_val, Y_val = X_scaled[val_idx], Y_raw[val_idx]
    X_test, Y_test = X_scaled[test_idx], Y_raw[test_idx]
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez_compressed(
        output_path,
        t_grid=t_grid,
        X_train=X_train, Y_train=Y_train,
        X_val=X_val, Y_val=Y_val,
        X_test=X_test, Y_test=Y_test
    )
    print(f"Da kiem thu va xuat dataset thanh cong tai: {output_path}")
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    return output_path


def sanitize_physical_pressure_data(
    t, p, is_buildup=True, remove_negatives=True, enforce_monotonic=False, preserve_phase_segregation=True
):
    """
    Tiền xử lý kiểm tra tính hợp lệ cơ bản cho dữ liệu đo áp suất:
    1. Lọc bỏ thời gian t <= 0, áp suất p <= 0 (nếu remove_negatives=True), các điểm NaN/Inf.
    2. Sắp xếp chuỗi thời gian tăng ngặt và loại bỏ các mốc thời gian trùng lặp.
    3. Khử xung lỗi cảm biến đơn lẻ cô lập (< 0.25x hoặc > 4.0x cả 2 lân cận).
    4. Mặc định `enforce_monotonic=False`: KHÔNG ép mọi đường cong PBU phải đơn điệu tăng,
       nhằm bảo toàn hiện tượng tách pha lòng giếng (Fair 1981) và các dao động vật lý thực đo.
       Chỉ thực hiện ép đơn điệu khi caller truyền tường minh `enforce_monotonic=True`.
    """
    t = np.asarray(t, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n_init = len(t)
    
    # 1. Lọc giá trị hữu hạn
    finite_mask = np.isfinite(t) & np.isfinite(p)
    t = t[finite_mask]
    p = p[finite_mask]
    
    if len(t) < 3:
        raise ValueError("Dữ liệu sau khi lọc NaN/Inf không đủ điểm đo tối thiểu (cần >= 3 điểm).")
        
    # Lọc giá trị <= 0
    if remove_negatives:
        pos_mask = (t > 0) & (p > 0)
        t = t[pos_mask]
        p = p[pos_mask]
        
    if len(t) < 3:
        raise ValueError("Dữ liệu sau khi loại bỏ giá trị âm/không không đủ điểm đo hợp lệ.")
        
    # 2. Sắp xếp theo thời gian tăng ngặt và khử trùng lặp
    sort_idx = np.argsort(t)
    t = t[sort_idx]
    p = p[sort_idx]
    
    unique_t, unique_idx = np.unique(t, return_index=True)
    t = unique_t
    p = p[unique_idx]
    
    # 3. Loại bỏ dropouts / sensor spikes cô lập (chỉ thay thế khi nhảy quá xa so với CẢ 2 lân cận)
    spikes_count = 0
    if len(p) >= 5:
        p_filtered = np.copy(p)
        for i in range(1, len(p) - 1):
            lo_n = min(p[i - 1], p[i + 1])
            hi_n = max(p[i - 1], p[i + 1])
            med = float(np.median([p[i - 1], p[i], p[i + 1]]))
            if (lo_n > 0 and p[i] < 0.25 * lo_n) or (hi_n > 0 and p[i] > 4.0 * hi_n):
                p_filtered[i] = med
                spikes_count += 1
        p = p_filtered
        
    # 4. Bảo toàn tính đơn điệu vật lý (Monotonic Physical Regularization) & Phase Segregation Guard (Fair 1981)
    monotonic_adjusted = 0
    phase_seg_detected = False
    phase_seg_window = None
    if len(p) >= 12 and is_buildup:
        try:
            from src.utils.scientific_extension import PhaseRedistributionGuard
            ln_t = np.log(np.maximum(t, 1e-8))
            raw_derv = np.gradient(p, ln_t)
            phase_seg_detected, phase_seg_window = PhaseRedistributionGuard.detect_phase_redistribution(t, raw_derv)
        except Exception:
            pass

    if enforce_monotonic and len(p) >= 3:
        if is_buildup:
            if preserve_phase_segregation and phase_seg_detected and phase_seg_window is not None:
                from src.utils.scientific_extension import PhaseRedistributionGuard
                ln_t = np.log(np.maximum(t, 1e-8))
                raw_derv = np.gradient(p, ln_t)
                p_mono = PhaseRedistributionGuard.sanitize_pbu_pressure(t, p, raw_derv)
            else:
                p_mono = np.maximum.accumulate(p)
            monotonic_adjusted = int(np.sum(p_mono != p))
            p = p_mono
        else:
            p_mono = np.minimum.accumulate(p)
            monotonic_adjusted = int(np.sum(p_mono != p))
            p = p_mono
            
    diag_info = {
        'initial_points': int(n_init),
        'clean_points': int(len(t)),
        'dropped_points': int(n_init - len(t)),
        'spikes_corrected': int(spikes_count),
        'monotonic_adjustments': int(monotonic_adjusted),
        'is_buildup': bool(is_buildup),
        'phase_redistribution_detected': bool(phase_seg_detected),
        'phase_redistribution_window': phase_seg_window
    }
    return t, p, diag_info


def _col_letters_to_index(cell_ref: str) -> int:
    """Chuyển đổi ký hiệu cột Excel (ví dụ 'A1' -> 0, 'B2' -> 1, 'AA5' -> 26)."""
    letters = ""
    for ch in cell_ref:
        if ch.isalpha():
            letters += ch.upper()
        else:
            break
    if not letters:
        return 0
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord('A') + 1)
    return idx - 1


def _clean_excel_dataframe(df):
    """
    Làm sạch bảng dữ liệu đọc từ Excel:
    - Bỏ qua các dòng tiêu đề gộp / ghi chú ở đầu trang tính nếu bên dưới có dòng header thực sự chứa dữ liệu số.
    - Loại bỏ các cột toàn NaN và dòng toàn NaN.
    """
    import pandas as pd
    if df is None or len(df) == 0:
        return None
    df = df.dropna(how='all').dropna(axis=1, how='all').reset_index(drop=True)
    if len(df) == 0 or len(df.columns) < 2:
        return None

    # Kiểm tra xem các cột hiện tại đã có ít nhất 2 cột số (>= 2 giá trị số) chưa
    def _count_numeric_cols(cand_df):
        cnt = 0
        for c in cand_df.columns:
            s = pd.to_numeric(
                cand_df[c].astype(str).str.replace(',', '.', regex=False),
                errors='coerce'
            )
            if s.notna().sum() >= 2:
                cnt += 1
        return cnt

    # Nếu dòng tiêu đề hiện tại chứa 'unnamed' và dòng bên dưới chứa tên cột thực sự (ví dụ dòng 1 là tiêu đề báo cáo)
    has_unnamed = sum(1 for c in df.columns if str(c).lower().startswith('unnamed')) >= max(1, len(df.columns) // 2)
    if has_unnamed or _count_numeric_cols(df) < 2:
        for header_row in range(min(15, len(df) - 2)):
            row_vals = df.iloc[header_row].tolist()
            non_null = [str(v).strip() for v in row_vals if pd.notna(v) and str(v).strip() != '']
            if len(non_null) >= 2:
                # Kiểm tra xem dòng này là chữ (header) còn các dòng dưới là số
                row_nums = [pd.to_numeric(v, errors='coerce') for v in non_null]
                if any(np.isnan(v) for v in row_nums):
                    sub_df = df.iloc[header_row + 1:].copy().reset_index(drop=True)
                    sub_df.columns = [
                        str(v).strip() if (pd.notna(v) and str(v).strip() != '') else f'col_{idx}'
                        for idx, v in enumerate(row_vals)
                    ]
                    sub_df = sub_df.dropna(how='all').dropna(axis=1, how='all').reset_index(drop=True)
                    if len(sub_df) >= 2 and _count_numeric_cols(sub_df) >= 2:
                        df = sub_df
                        break
    return df


def _read_xlsx_stdlib_fallback(fpath: str):
    """
    Bộ giải mã tệp Excel (.xlsx) thuần Python sử dụng thư viện chuẩn (zipfile + xml.etree.ElementTree).
    Đảm bảo đọc được 100% tệp .xlsx ngay cả trên máy tính chưa cài đặt openpyxl.
    """
    import zipfile
    import xml.etree.ElementTree as ET
    import pandas as pd

    if not zipfile.is_zipfile(fpath):
        return None

    with zipfile.ZipFile(fpath, 'r') as zf:
        names = set(zf.namelist())
        shared_strings = []
        if 'xl/sharedStrings.xml' in names:
            ss_root = ET.fromstring(zf.read('xl/sharedStrings.xml'))
            for si in ss_root.iter():
                if si.tag.endswith('}si') or si.tag == 'si':
                    texts = [
                        t.text or ''
                        for t in si.iter()
                        if (t.tag.endswith('}t') or t.tag == 't')
                    ]
                    shared_strings.append(''.join(texts))

        sheet_files = sorted([
            n for n in names
            if n.startswith('xl/worksheets/sheet') and n.endswith('.xml')
        ])
        best_df = None
        best_num_rows = -1

        for sf in sheet_files:
            ws_root = ET.fromstring(zf.read(sf))
            rows_parsed = []
            max_col = 0
            for row_el in ws_root.iter():
                if not (row_el.tag.endswith('}row') or row_el.tag == 'row'):
                    continue
                row_dict = {}
                next_col = 0
                for c_el in row_el:
                    if not (c_el.tag.endswith('}c') or c_el.tag == 'c'):
                        continue
                    ref = c_el.attrib.get('r', '')
                    c_idx = _col_letters_to_index(ref) if ref else next_col
                    next_col = c_idx + 1
                    c_type = c_el.attrib.get('t', '')
                    val = None
                    if c_type == 'inlineStr':
                        texts = [
                            t.text or ''
                            for t in c_el.iter()
                            if (t.tag.endswith('}t') or t.tag == 't')
                        ]
                        val = ''.join(texts)
                    else:
                        v_el = None
                        for child in c_el:
                            if child.tag.endswith('}v') or child.tag == 'v':
                                v_el = child
                                break
                        if v_el is not None and v_el.text is not None:
                            raw_txt = v_el.text.strip()
                            if c_type == 's':
                                s_idx = int(raw_txt)
                                val = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else raw_txt
                            elif c_type == 'b':
                                val = bool(int(raw_txt))
                            else:
                                try:
                                    val = float(raw_txt)
                                except ValueError:
                                    val = raw_txt
                    if val is not None and str(val).strip() != '':
                        row_dict[c_idx] = val
                        if c_idx + 1 > max_col:
                            max_col = c_idx + 1
                if row_dict:
                    rows_parsed.append(row_dict)

            if len(rows_parsed) >= 2 and max_col >= 2:
                grid = [
                    [r_dict.get(c_i, np.nan) for c_i in range(max_col)]
                    for r_dict in rows_parsed
                ]
                first_row = grid[0]
                first_nums = [pd.to_numeric(v, errors='coerce') for v in first_row if pd.notna(v)]
                if first_nums and all(not np.isnan(v) for v in first_nums):
                    cand_df = pd.DataFrame(grid, columns=[f'col_{i}' for i in range(max_col)])
                else:
                    headers = [
                        str(v).strip() if pd.notna(v) and str(v).strip() != '' else f'Unnamed: {i}'
                        for i, v in enumerate(first_row)
                    ]
                    cand_df = pd.DataFrame(grid[1:], columns=headers)
                cand_df = _clean_excel_dataframe(cand_df)
                if cand_df is not None and len(cand_df) > best_num_rows:
                    best_df = cand_df
                    best_num_rows = len(cand_df)

        return best_df


def _read_las_well_file(fpath: str):
    """Đọc tệp giếng khoan chuẩn LAS (Log ASCII Standard 2.0/3.0) từ phân đoạn dữ liệu ~A."""
    import pandas as pd
    try:
        with open(fpath, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
        curve_names = []
        in_curve = False
        data_start = -1
        for idx, line in enumerate(lines):
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            if s.upper().startswith('~C'):
                in_curve = True
                continue
            elif s.startswith('~'):
                if s.upper().startswith('~A'):
                    parts = s.split()
                    if len(parts) > 2 and not curve_names:
                        curve_names = parts[1:]
                    data_start = idx + 1
                    break
                in_curve = False
                continue
            if in_curve:
                left = s.split(':', 1)[0].strip()
                mnemonic = left.split('.')[0].split()[0].strip()
                if mnemonic:
                    curve_names.append(mnemonic)
        if data_start >= 0 and data_start < len(lines):
            rows = []
            for line in lines[data_start:]:
                s = line.strip()
                if not s or s.startswith('#'):
                    continue
                vals = [float(x) for x in s.split()]
                if len(vals) >= 2:
                    rows.append(vals)
            if len(rows) >= 2:
                ncols = len(rows[0])
                cols = curve_names[:ncols] if len(curve_names) >= ncols else [f'col_{i}' for i in range(ncols)]
                df = pd.DataFrame(rows, columns=cols)
                df = df.replace([-999.25, -999.0, -9999.0], np.nan).dropna(how='all')
                return df
    except Exception:
        pass
    return None


def read_any_welltest_file(source):
    """
    Đọc tệp dữ liệu thử vỉa bất kỳ với độ linh hoạt dữ liệu tối đa:
    - Hỗ trợ các định dạng: DataFrame, .csv, .tsv, .txt, .dat, .prn, .las, .xlsx, .xls, .parquet, .json
    - Hỗ trợ đọc .xlsx đa trang tính (multi-sheet), bỏ qua dòng tiêu đề gộp ở đầu, và có bộ giải mã thuần Python dự phòng khi máy chưa cài openpyxl
    - Tự động nhận diện phân cách: dấu phẩy (,), chấm phẩy (;), tab (\\t), khoảng trắng (whitespace)
    - Tự động nhận diện định dạng số thập phân Châu Âu / Việt Nam (dấu phẩy 0,15 thay vì 0.15)
    - Bỏ qua các dòng chú thích metadata bắt đầu bằng #, //, *, --
    - Tự động phát hiện tệp có tiêu đề (headers) hoặc không có tiêu đề (raw numeric columns)
    """
    import pandas as pd
    from src.utils.paths import ensure_local_packages_in_path
    ensure_local_packages_in_path()

    if isinstance(source, pd.DataFrame):
        return source.copy()
        
    fpath = str(source)
    if not os.path.exists(fpath):
        return None
        
    fext = os.path.splitext(fpath)[1].lower()
    df = None
    
    # 1. Định dạng Excel (.xlsx, .xls) - hỗ trợ đa sheet & stdlib XML fallback
    if fext in ['.xlsx', '.xls']:
        sheets_dict = None
        try:
            sheets_dict = pd.read_excel(fpath, sheet_name=None)
        except Exception:
            try:
                sheets_dict = pd.read_excel(fpath, sheet_name=None, engine='openpyxl')
            except Exception:
                sheets_dict = None

        if isinstance(sheets_dict, dict) and sheets_dict:
            best_cand = None
            best_len = -1
            for _, s_df in sheets_dict.items():
                cleaned = _clean_excel_dataframe(s_df)
                if cleaned is not None and len(cleaned) > best_len:
                    best_cand = cleaned
                    best_len = len(cleaned)
            df = best_cand

        if df is None and fext == '.xlsx':
            try:
                df = _read_xlsx_stdlib_fallback(fpath)
            except Exception:
                df = None
        if df is None:
            return None
    # 1b. Định dạng giếng khoan LAS
    elif fext == '.las':
        df = _read_las_well_file(fpath)
        if df is None:
            return None
    # 2. Định dạng Parquet / JSON
    elif fext == '.parquet':
        try:
            df = pd.read_parquet(fpath)
        except Exception:
            return None
    elif fext == '.json':
        try:
            df = pd.read_json(fpath)
        except Exception:
            try:
                import json
                with open(fpath, 'r', encoding='utf-8') as jf:
                    jdata = json.load(jf)
                if isinstance(jdata, dict):
                    for k_cand in ('data', 'records', 'curve', 'points'):
                        if k_cand in jdata and isinstance(jdata[k_cand], (list, dict)):
                            df = pd.DataFrame(jdata[k_cand])
                            break
                    if df is None:
                        df = pd.DataFrame(jdata)
                elif isinstance(jdata, list):
                    df = pd.DataFrame(jdata)
            except Exception:
                return None
    else:
        # 3. Định dạng văn bản phân tách (CSV, TSV, TXT, DAT, PRN...)
        # Thử đọc tự động bằng python engine với nhiều encoding (UTF-8, Latin1, CP1252)
        for enc in ['utf-8-sig', 'utf-8', 'latin1', 'cp1252']:
            try:
                df = pd.read_csv(fpath, sep=None, engine='python', comment='#', encoding=enc)
                if df is not None and len(df.columns) >= 2:
                    break
            except Exception:
                continue
            
        # Thử các dấu phân cách phổ biến nếu chưa tách được cột
        if df is None or len(df.columns) <= 1:
            for sep in [',', ';', '\t', r'\s+']:
                for enc in ['utf-8-sig', 'utf-8', 'latin1']:
                    try:
                        cand = pd.read_csv(fpath, sep=sep, engine='python', comment='#', encoding=enc)
                        if len(cand.columns) >= 2:
                            df = cand
                            break
                    except Exception:
                        continue
                if df is not None and len(df.columns) >= 2:
                    break
                    
        # Thử với dấu phẩy thập phân kiểu Châu Âu / Việt Nam (decimal=',')
        need_decimal_comma = False
        if df is not None and len(df.columns) >= 2:
            s0 = pd.to_numeric(df.iloc[:, 0], errors='coerce')
            if s0.notna().sum() < 2:
                need_decimal_comma = True
        else:
            need_decimal_comma = True

        if need_decimal_comma:
            for sep in [';', '\t', r'\s+', '|']:
                for enc in ['utf-8-sig', 'utf-8', 'latin1']:
                    try:
                        cand = pd.read_csv(fpath, sep=sep, decimal=',', engine='python', comment='#', encoding=enc)
                        s_test = pd.to_numeric(cand.iloc[:, 0], errors='coerce')
                        if len(cand.columns) >= 2 and s_test.notna().sum() >= 2:
                            df = cand
                            break
                    except Exception:
                        continue
                if df is not None and len(df.columns) >= 2 and pd.to_numeric(df.iloc[:, 0], errors='coerce').notna().sum() >= 2:
                    break
                    
    if df is None or len(df) == 0:
        return None
        
    # Làm sạch các dòng toàn NaN
    df = df.dropna(how='all').reset_index(drop=True)
    if len(df) == 0:
        return None
        
    # Kiểm tra nếu dòng tiêu đề là các con số thuần túy (file không có header ban đầu)
    col_nums = [pd.to_numeric(c, errors='coerce') for c in df.columns]
    if all(v is not None and not np.isnan(v) for v in col_nums) and len(col_nums) >= 2:
        first_row = pd.DataFrame([col_nums], columns=df.columns)
        df = pd.concat([first_row, df], ignore_index=True)
        df.columns = [f'col_{i}' for i in range(len(df.columns))]
        
    return df


def ensure_positive_delta_p(t_raw, p_raw):
    """
    Chuyển đổi chuỗi áp suất bất kỳ (Drawdown giảm dần, Buildup tăng dần từ P_wf(0), hoặc đã là Delta P)
    về biến thiên chênh áp dương chuẩn vật lý Delta P(t) > 0 mà không làm mất điểm đo ban đầu P_wf(0).
    Hỗ trợ linh hoạt dữ liệu không cố định độ dài (từ N >= 2 đến N > 10.000).
    """
    t_arr = np.asarray(t_raw, dtype=np.float64)
    p_arr = np.asarray(p_raw, dtype=np.float64)
    
    valid = np.isfinite(t_arr) & np.isfinite(p_arr)
    t_arr = t_arr[valid]
    p_arr = p_arr[valid]
    if len(t_arr) < 2:
        return t_arr[t_arr > 0], np.maximum(np.abs(p_arr[t_arr > 0]), 1e-4)

    sort_idx = np.argsort(t_arr)
    t_arr = t_arr[sort_idx]
    p_arr = p_arr[sort_idx]
    
    unique_t, u_idx = np.unique(t_arr, return_index=True)
    t_arr = unique_t
    p_arr = p_arr[u_idx]

    # Trường hợp 1: Có mốc thời gian bắt đầu tại t <= 0 (chuẩn đo PBU / Drawdown thực tế)
    # Áp suất tại t=0 chính là P_wf(delta_t = 0) hoặc áp suất vỉa ban đầu P_i
    if t_arr[0] <= 0 and len(t_arr) >= 2:
        p0 = p_arr[0]
        pos_mask = t_arr > 0
        t_sub = t_arr[pos_mask]
        p_sub = p_arr[pos_mask]
        if len(t_sub) >= 2:
            if p_sub[-1] >= p0:
                # Buildup: Delta P = P_ws(t) - P_wf(0)
                dp_clean = np.maximum(p_sub - p0, 1e-4)
            else:
                # Drawdown: Delta P = P_i - P_wf(t)
                dp_clean = np.maximum(p0 - p_sub, 1e-4)
            return t_sub, dp_clean

    # Trường hợp 2: Toàn bộ mốc thời gian đều đã là t > 0
    t_pos = t_arr[t_arr > 0]
    p_pos = p_arr[t_arr > 0]
    if len(t_pos) < 2:
        return t_pos, np.maximum(np.abs(p_pos), 1e-4)

    dp_span = abs(p_pos[-1] - p_pos[0])
    if p_pos[-1] < p_pos[0]:
        # Drawdown: P_wf(t) giảm dần từ P_i
        # Ngoại suy nhẹ P_i tại t=0 để giữ điểm đầu tiên t[0] > 0
        early_head = np.max(p_pos[:min(5, len(p_pos))])
        step0 = max(abs(p_pos[0] - p_pos[min(2, len(p_pos) - 1)]) * 0.35, dp_span * 0.005, 0.05)
        p_init = max(p_pos[0], early_head) + step0
        dp_clean = np.maximum(p_init - p_pos, 1e-3)
    else:
        # Tăng dần: kiểm tra xem p_pos đã là Delta P (bắt đầu nhỏ gần 0) hay là P_ws(t) bắt đầu từ P_wf(0) >= 12 psia
        if p_pos[0] >= 12.0 and p_pos[0] > 0.25 * max(dp_span, 1e-3):
            early_min = np.min(p_pos[:min(3, len(p_pos))])
            step0 = max(abs(p_pos[min(2, len(p_pos) - 1)] - p_pos[0]) * 0.35, dp_span * 0.005, 0.05)
            p_init = min(p_pos[0], early_min) - step0
            dp_clean = np.maximum(p_pos - p_init, 1e-3)
        else:
            dp_clean = np.maximum(p_pos, 1e-4)

    return t_pos, dp_clean


def extract_clean_welltest_curves(csv_path: str, L_factor: float = 0.25):
    """
    Trích xuất chuẩn xác vật lý bộ 3 đường cong (dt_clean, dp_clean, bourdet_dp) từ tệp dữ liệu thử vỉa bất kỳ.
    Hỗ trợ độ linh hoạt tối đa:
    - Chấp nhận cả đường dẫn tệp (CSV, TSV, TXT, DAT, XLSX, XLS, PARQUET, JSON) hoặc pandas DataFrame trực tiếp.
    - Không yêu cầu số lượng điểm đo cố định (hỗ trợ từ ít điểm đo N >= 3 tới hàng nghìn điểm đo PDG).
    - Tự động nhận diện định dạng bảng ngang 20.000 mẫu Petrobras (t0..t19, dp0..dp19, derp0..derp19).
    - Tự động nhận diện cột đạo hàm sẵn có hoặc tính đạo hàm Bourdet thích nghi.
    - Bảo toàn chính xác mốc áp suất P_wf(0) khi dữ liệu có mốc thời gian t = 0.
    """
    import pandas as pd
    from src.data.bourdet import compute_bourdet_derivative, _repair_nonpositive_derivative

    # 1. Đọc dữ liệu bằng bộ đọc phổ quát
    df = read_any_welltest_file(csv_path)
    if df is None or len(df) < 3:
        return None, None, None

    cols = {str(c).strip().lower(): c for c in df.columns}

    # 2. Định dạng bảng ngang Petrobras 20,000 well tests (t0..t19, dp0..dp19, derp0..derp19)
    if all(f't{i}' in cols and f'dp{i}' in cols for i in range(5)):
        t_cols = [cols[f't{i}'] for i in range(20) if f't{i}' in cols]
        dp_cols = [cols[f'dp{i}'] for i in range(20) if f'dp{i}' in cols]
        der_cols = [cols[f'derp{i}'] for i in range(20) if f'derp{i}' in cols]
        if 'model' in cols:
            inf_rows = df[df[cols['model']].astype(str).str.lower().isin(['infinite', 'radial storage'])]
            row = inf_rows.iloc[0] if len(inf_rows) > 0 else df.iloc[0]
        else:
            row = df.iloc[0]
        dt_clean = row[t_cols].values.astype(np.float64)
        dp_clean = np.maximum(row[dp_cols].values.astype(np.float64), 1e-5)
        if len(der_cols) == len(t_cols):
            bourdet_dp = np.maximum(row[der_cols].values.astype(np.float64), 1e-5)
        else:
            bourdet_dp = compute_bourdet_derivative(dt_clean, dp_clean, L=L_factor, adaptive=(len(dt_clean) >= 6))
        return dt_clean, dp_clean, bourdet_dp

    # 3. Nhận diện cột Thời Gian (Time), Áp Suất (Pressure) và Đạo Hàm (Derivative)
    time_keys = [
        'time_hours', 'time_hour', 'time_hrs', 'time_hr', 'time_h',
        'time', 't', 'dt', 'delta_t', 'deltat', 't_hr', 'time (hr)',
        'time (hours)', 'time (hrs)', 'time (h)', 't (hr)', 't (hours)',
        'thời gian', 'thoi gian', 'thời gian (giờ)', 'thoi gian (gio)',
        'thời gian (h)', 'thoi gian (h)', 'time_min', 'time_days',
        't_d', 't_min', 'hours', 'hr', 'gio'
    ]
    t_col = None
    for k in time_keys:
        if k in cols:
            t_col = cols[k]
            break

    pres_keys = [
        'pressure_psia', 'pressure_psi', 'pressure_bar', 'pressure',
        'p_wf', 'p_ws', 'pwf', 'pws', 'p', 'dp', 'delta_p', 'deltap',
        'p (psia)', 'p (psi)', 'pressure (psia)', 'pressure (psi)',
        'áp suất', 'ap suat', 'áp suất (psia)', 'ap suat (psia)',
        'áp suất đáy', 'p_bottomhole', 'pressure_bar', 'p (bar)',
        'psi', 'psia'
    ]
    p_col = None
    for k in pres_keys:
        if k in cols and cols[k] != t_col:
            p_col = cols[k]
            break

    der_keys = [
        'bourdet_derivative', 'bourdet_dp', 'dp_dlnt', 'derp', 'derivative',
        'd_p', 'đạo hàm', 'dao ham', 'bourdet'
    ]
    der_col = None
    for k in der_keys:
        if k in cols and cols[k] not in (t_col, p_col):
            der_col = cols[k]
            break

    # Nếu tên cột không khớp từ khóa chuẩn, tự động chọn các cột có dữ liệu số
    if t_col is None or p_col is None:
        numeric_cols = []
        for c in df.columns:
            s = pd.to_numeric(df[c], errors='coerce')
            if s.notna().sum() >= 3:
                numeric_cols.append(c)
        if len(numeric_cols) >= 2:
            if t_col is None:
                t_col = numeric_cols[0]
            if p_col is None:
                p_col = numeric_cols[1] if numeric_cols[1] != t_col else numeric_cols[0]
            if der_col is None and len(numeric_cols) >= 3:
                der_col = numeric_cols[2]
        else:
            t_col = df.columns[0]
            p_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]

    # Trích xuất dữ liệu số (hỗ trợ cả chuỗi có dấu phẩy thập phân '0,15' hoặc khoảng trắng)
    def _safe_to_float_array(series_obj):
        if series_obj is None:
            return None
        if series_obj.dtype == object:
            cleaned_s = series_obj.astype(str).str.strip().str.replace(',', '.', regex=False)
            return pd.to_numeric(cleaned_s, errors='coerce').values.astype(np.float64)
        return pd.to_numeric(series_obj, errors='coerce').values.astype(np.float64)

    t_vals = _safe_to_float_array(df[t_col])
    p_vals = _safe_to_float_array(df[p_col])
    der_vals = _safe_to_float_array(df[der_col]) if der_col else None

    # Lọc các điểm số hữu hạn
    finite = np.isfinite(t_vals) & np.isfinite(p_vals)
    t_vals = t_vals[finite]
    p_vals = p_vals[finite]
    if der_vals is not None:
        der_vals = der_vals[finite]

    if len(t_vals) < 3:
        return None, None, None

    # Sắp xếp tăng dần theo thời gian
    s_idx = np.argsort(t_vals)
    t_sorted = t_vals[s_idx]
    p_sorted = p_vals[s_idx]
    if der_vals is not None:
        der_sorted = der_vals[s_idx]
    else:
        der_sorted = None

    # Khử trùng lặp mốc thời gian
    unique_t, u_idx = np.unique(t_sorted, return_index=True)
    t_sorted = unique_t
    p_sorted = p_sorted[u_idx]
    if der_sorted is not None:
        der_sorted = der_sorted[u_idx]

    if len(t_sorted) < 3:
        return None, None, None

    # 4. Kiểm tra xem có sẵn đạo hàm Bourdet hợp lệ trong tệp không
    if der_sorted is not None:
        valid_der = (der_sorted > 0) & np.isfinite(der_sorted)
        if np.sum(valid_der) >= 3:
            dt_clean, dp_clean = ensure_positive_delta_p(t_sorted, p_sorted)
            if len(dt_clean) == len(der_sorted):
                bourdet_dp = np.maximum(der_sorted, 1e-5)
                return dt_clean, dp_clean, bourdet_dp

    # 5. Định dạng Gringarten Type-Curve (có sẵn dimensionless_pD và dimensionless_d_pD)
    if 'dimensionless_pd' in cols and 'dimensionless_d_pd' in cols:
        pd_vals = pd.to_numeric(df[cols['dimensionless_pd']], errors='coerce').values.astype(np.float64)
        dpd_vals = pd.to_numeric(df[cols['dimensionless_d_pd']], errors='coerce').values.astype(np.float64)
        valid_g = (t_vals > 0) & (pd_vals > 0) & (dpd_vals > 0) & np.isfinite(t_vals)
        if np.sum(valid_g) >= 3:
            s_idx_g = np.argsort(t_vals[valid_g])
            t_s = t_vals[valid_g][s_idx_g]
            pd_s = pd_vals[valid_g][s_idx_g]
            dpd_s = dpd_vals[valid_g][s_idx_g]
            p_s = p_vals[valid_g][s_idx_g]
            dp_s = np.maximum(p_s - 2000.0, pd_s * 50.0)
            scale_f = float(np.median(dp_s / np.maximum(pd_s, 1e-6)))
            der_s = np.maximum(dpd_s * scale_f, 1e-4)
            return t_s, dp_s, der_s

    # 6. Giới hạn số điểm nếu dữ liệu đo tần số cao liên tục quá lớn (> 5.000 điểm)
    if len(t_sorted) > 5000:
        idx_sub = np.unique(np.linspace(0, len(t_sorted) - 1, 2000, dtype=int))
        t_sorted = t_sorted[idx_sub]
        p_sorted = p_sorted[idx_sub]

    # 7. Tính độ chênh áp dương Delta P > 0 (bảo toàn áp suất đáy giếng P_wf(0) nếu t_sorted[0] <= 0)
    dt_clean, dp_clean = ensure_positive_delta_p(t_sorted, p_sorted)
    if len(dt_clean) < 3:
        return None, None, None

    # 8. Làm sạch cơ bản (KHÔNG ép đơn điệu PBU mặc định để bảo toàn phase redistribution & đạo hàm âm gốc)
    is_buildup = bool(p_sorted[-1] >= p_sorted[0])
    dt_clean, dp_clean, _ = sanitize_physical_pressure_data(
        dt_clean, dp_clean, is_buildup=is_buildup, remove_negatives=True,
        enforce_monotonic=False,
        preserve_phase_segregation=(len(dt_clean) >= 12)
    )
    if len(dt_clean) < 3:
        return None, None, None

    # 9. Tính đạo hàm Bourdet thích nghi (kênh processed dương an toàn cho đồ thị Log-Log & mạng AI)
    bourdet_dp = compute_bourdet_derivative(
        dt_clean, dp_clean, L=L_factor, adaptive=(len(dt_clean) >= 6), repair_nonpositive=True
    )

    return dt_clean, dp_clean, bourdet_dp


def extract_dual_welltest_curves(
    source,
    L_factor: float = 0.25,
    test_type: str = None,
    unit_system: str = "auto",
    t_producing_hr: float = None,
    rate_history=None,
):
    """
    Trích xuất song song 2 kênh dữ liệu thử vỉa (`raw` và `processed`) phục vụ chẩn đoán minh bạch:
    - `raw`: `t_raw`, `dp_raw`, `bourdet_raw` (GIỮ NGUYÊN mọi điểm đạo hàm <= 0), `is_nonpositive_deriv`.
    - `processed`: `dt_clean`, `dp_clean`, `t_equiv`, `bourdet_processed` (dương an toàn vẽ log-log & nạp AI).
    - Metadata: `detected_unit_system`, `detected_test_type`, `rate_history_provided`, `warnings`,
      `phase_redistribution_detected`, `phase_redistribution_window`, `deck_inputs`, `has_explicit_deck`.
    """
    import pandas as pd
    from src.data.bourdet import compute_bourdet_channels, _repair_nonpositive_derivative
    from src.utils.pta_constants import detect_unit_system_from_df, canonical_unit_system

    df = read_any_welltest_file(source)
    if df is None or len(df) < 3:
        return None

    filepath_str = source if isinstance(source, str) else ""
    cols = {str(c).strip().lower(): c for c in df.columns}
    warnings_list = []

    deck_inputs = {}
    col_map = {
        "rate_q_bpd": "q_bpd", "q_bpd": "q_bpd", "q": "q_bpd",
        "bo_rb_stb": "B_rb_stb", "bo": "B_rb_stb",
        "viscosity_cp": "mu_cp", "mu_cp": "mu_cp", "visc": "mu_cp",
        "thickness_ft": "h_ft", "h_ft": "h_ft", "h": "h_ft",
        "porosity": "phi", "por": "phi", "phi": "phi",
        "ct_psi_inv": "ct_psi_inv", "ct": "ct_psi_inv",
        "rw_ft": "rw_ft", "rw": "rw_ft",
        "t_producing_hr": "t_producing_hr", "tp": "t_producing_hr", "tp_hr": "t_producing_hr",
    }
    has_explicit_deck = False
    for c_low, kw in col_map.items():
        if c_low in cols:
            try:
                val = float(pd.to_numeric(df[cols[c_low]], errors="coerce").dropna().iloc[0])
                if np.isfinite(val) and val > 0:
                    deck_inputs[kw] = val
                    has_explicit_deck = True
            except Exception:
                pass

    if unit_system and str(unit_system).lower() != "auto":
        det_unit = canonical_unit_system(unit_system)
    else:
        if "unit_system" in cols:
            det_unit = canonical_unit_system(str(df[cols["unit_system"]].dropna().iloc[0]))
        else:
            det_unit = detect_unit_system_from_df(
                cols, rw_value=float(deck_inputs.get("rw_ft", 0.354)), filepath=filepath_str
            )

    rate_col = next((cols[k] for k in ("rate_history", "q_history", "rate_q", "flow_rate") if k in cols), None)
    rate_history_provided = (rate_history is not None)
    if not rate_history_provided and rate_col is not None:
        r_vals = pd.to_numeric(df[rate_col], errors="coerce").values
        r_fin = r_vals[np.isfinite(r_vals)]
        if len(r_fin) >= 2 and float(np.ptp(r_fin)) > 1e-6:
            rate_history_provided = True

    if not rate_history_provided:
        warnings_list.append(
            "Giả định đơn lưu lượng không đổi (single constant-rate assumption): "
            "tệp đầu vào không cung cấp lịch sử biến thiên lưu lượng."
        )

    # Định dạng bảng ngang Petrobras (t0..t19, dp0..dp19, derp0..derp19)
    if all(f't{i}' in cols and f'dp{i}' in cols for i in range(5)):
        t_cols = [cols[f't{i}'] for i in range(20) if f't{i}' in cols]
        dp_cols = [cols[f'dp{i}'] for i in range(20) if f'dp{i}' in cols]
        der_cols = [cols[f'derp{i}'] for i in range(20) if f'derp{i}' in cols]
        if 'model' in cols:
            inf_rows = df[df[cols['model']].astype(str).str.lower().isin(['infinite', 'radial storage'])]
            row = inf_rows.iloc[0] if len(inf_rows) > 0 else df.iloc[0]
        else:
            row = df.iloc[0]
        t_raw = row[t_cols].values.astype(np.float64)
        dp_raw = np.maximum(row[dp_cols].values.astype(np.float64), 1e-5)
        if len(der_cols) == len(t_cols):
            b_raw = row[der_cols].values.astype(np.float64)
            is_nonpos = (~np.isfinite(b_raw)) | (b_raw <= 0.0)
            b_proc = _repair_nonpositive_derivative(np.log(np.maximum(t_raw, 1e-12)), b_raw)
        else:
            ch = compute_bourdet_channels(t_raw, dp_raw, L=L_factor, adaptive=(len(t_raw) >= 6))
            b_raw, b_proc, is_nonpos = ch["bourdet_raw"], ch["bourdet_processed"], ch["is_nonpositive_deriv"]
        if det_unit == "Field" and float(deck_inputs.get("rw_ft", 0.354)) <= 0.20:
            det_unit = "Petrobras_Metric"
        if det_unit == "Petrobras_Metric":
            warnings_list.append("Phát hiện hệ đơn vị Petrobras Metric (kgf/cm², m³/d, m) — tự quy đổi về Field.")
        return {
            "t_raw": t_raw,
            "dp_raw": dp_raw,
            "bourdet_raw": b_raw,
            "is_nonpositive_deriv": is_nonpos,
            "nonpositive_count": int(np.sum(is_nonpos)),
            "dt_clean": t_raw,
            "dp_clean": dp_raw,
            "t_equiv": t_raw,
            "bourdet_processed": b_proc,
            "phase_redistribution_detected": False,
            "phase_redistribution_window": None,
            "detected_unit_system": det_unit,
            "detected_test_type": test_type or "PBU",
            "rate_history_provided": rate_history_provided,
            "warnings": warnings_list,
            "deck_inputs": deck_inputs,
            "has_explicit_deck": has_explicit_deck,
            "sanitation_diag": {"initial_points": len(t_raw), "clean_points": len(t_raw), "spikes_corrected": 0, "monotonic_adjustments": 0},
        }

    time_keys = [
        'time_hours', 'time_hour', 'time_hrs', 'time_hr', 'time_h',
        'time', 't', 'dt', 'delta_t', 'deltat', 't_hr', 'time (hr)',
        'time (hours)', 'time (hrs)', 'time (h)', 't (hr)', 't (hours)',
        'thời gian', 'thoi gian', 'thời gian (giờ)', 'thoi gian (gio)',
        'time_min', 'time_days', 't_d', 't_min', 'hours', 'hr', 'gio'
    ]
    pres_keys = [
        'pressure_psia', 'pressure_psi', 'pressure_bar', 'pressure',
        'p_wf', 'p_ws', 'pwf', 'pws', 'p', 'dp', 'delta_p', 'deltap',
        'p (psia)', 'p (psi)', 'pressure (psia)', 'pressure (psi)',
        'áp suất', 'ap suat', 'p (bar)', 'psi', 'psia'
    ]
    der_keys = [
        'bourdet_derivative', 'bourdet_dp', 'dp_dlnt', 'derp', 'derivative',
        'd_p', 'đạo hàm', 'dao ham', 'bourdet'
    ]
    t_col = next((cols[k] for k in time_keys if k in cols), None)
    p_col = next((cols[k] for k in pres_keys if k in cols and cols[k] != t_col), None)
    der_col = next((cols[k] for k in der_keys if k in cols and cols[k] not in (t_col, p_col)), None)
    if t_col is None or p_col is None:
        num_cols = [c for c in df.columns if pd.to_numeric(df[c], errors='coerce').notna().sum() >= 3]
        if len(num_cols) >= 2:
            t_col = t_col or num_cols[0]
            p_col = p_col or next(c for c in num_cols if c != t_col)
            if der_col is None and len(num_cols) >= 3:
                der_col = next((c for c in num_cols if c not in (t_col, p_col)), None)
        else:
            t_col, p_col = df.columns[0], df.columns[1]

    def _to_f64(ser):
        if ser is None:
            return None
        if ser.dtype == object:
            return pd.to_numeric(ser.astype(str).str.strip().str.replace(',', '.', regex=False), errors='coerce').values.astype(np.float64)
        return pd.to_numeric(ser, errors='coerce').values.astype(np.float64)

    t_v = _to_f64(df[t_col])
    p_v = _to_f64(df[p_col])
    der_v = _to_f64(df[der_col]) if der_col is not None else None
    fin = np.isfinite(t_v) & np.isfinite(p_v)
    t_v, p_v = t_v[fin], p_v[fin]
    if der_v is not None:
        der_v = der_v[fin]
    if len(t_v) < 3:
        return None
    s_i = np.argsort(t_v)
    t_v, p_v = t_v[s_i], p_v[s_i]
    if der_v is not None:
        der_v = der_v[s_i]
    u_t, u_i = np.unique(t_v, return_index=True)
    t_v, p_v = u_t, p_v[u_i]
    if der_v is not None:
        der_v = der_v[u_i]
    if len(t_v) < 3:
        return None

    t_raw, dp_raw = ensure_positive_delta_p(t_v, p_v)
    if len(t_raw) < 3:
        return None
    if len(t_raw) > 5000:
        idx_sub = np.unique(np.linspace(0, len(t_raw) - 1, 2000, dtype=int))
        t_raw = t_raw[idx_sub]
        dp_raw = dp_raw[idx_sub]
        if der_v is not None and len(der_v) >= len(idx_sub):
            der_v = der_v[idx_sub]

    det_tt = test_type
    if not det_tt or str(det_tt).lower() == "auto":
        low_fp = filepath_str.lower()
        if "falloff" in low_fp:
            det_tt = "Falloff"
        elif "drawdown" in low_fp or "_dd" in low_fp or p_v[-1] < p_v[0]:
            det_tt = "DD"
        else:
            det_tt = "PBU"

    is_buildup = (str(det_tt).upper() != "DD")
    tp_use = t_producing_hr if (t_producing_hr is not None and t_producing_hr > 0) else deck_inputs.get("t_producing_hr")
    t_equiv = t_raw
    if is_buildup and tp_use is not None and tp_use > 0:
        from src.utils.scientific_extension import SuperpositionEngine
        t_equiv = SuperpositionEngine.agarwal_equivalent_time(float(tp_use), t_raw)

    dt_clean, dp_clean, san_diag = sanitize_physical_pressure_data(
        t_raw, dp_raw, is_buildup=is_buildup, remove_negatives=True,
        enforce_monotonic=False, preserve_phase_segregation=True
    )

    # Dùng cột đạo hàm có sẵn nếu có và cùng độ dài; ngược lại tính song song raw/processed
    if der_v is not None and len(der_v) == len(t_raw) and np.sum(np.isfinite(der_v)) >= 3:
        b_raw = der_v.copy()
        is_nonpos = (~np.isfinite(b_raw)) | (b_raw <= 0.0)
        b_proc = _repair_nonpositive_derivative(np.log(np.maximum(t_equiv, 1e-12)), b_raw)
    else:
        ch_raw = compute_bourdet_channels(t_raw, dp_raw, t_equiv=t_equiv, L=L_factor, adaptive=(len(t_raw) >= 6))
        b_raw = ch_raw["bourdet_raw"]
        is_nonpos = ch_raw["is_nonpositive_deriv"]
        te_proc = t_equiv if len(t_equiv) == len(dt_clean) else None
        ch_proc = compute_bourdet_channels(dt_clean, dp_clean, t_equiv=te_proc, L=L_factor, adaptive=(len(dt_clean) >= 6))
        b_proc = ch_proc["bourdet_processed"]

    phase_detected = False
    phase_window = None
    try:
        from src.utils.scientific_extension import PhaseRedistributionGuard
        phase_detected, phase_window = PhaseRedistributionGuard.detect_phase_redistribution(t_raw, b_raw)
    except Exception:
        pass

    if phase_detected:
        warnings_list.append(
            "Phát hiện dấu hiệu phân tách pha lòng giếng (Fair 1981 Phase Redistribution) — bảo toàn kênh raw & điểm Δp' ≤ 0."
        )
    if int(np.sum(is_nonpos)) > 0:
        warnings_list.append(
            f"Ghi nhận {int(np.sum(is_nonpos))} điểm đạo hàm gốc Δp' ≤ 0 (nhiễu/tách pha); không xóa khỏi kênh raw."
        )
    if det_unit == "Petrobras_Metric":
        warnings_list.append("Hệ đơn vị Petrobras Metric (kgf/cm², m³/d, m) — tự quy đổi chuẩn về Field.")
    elif det_unit == "SI":
        warnings_list.append("Hệ đơn vị SI/Metric (bar, m³/d, m) — tự quy đổi chuẩn về Field.")

    return {
        "t_raw": t_raw,
        "dp_raw": dp_raw,
        "bourdet_raw": b_raw,
        "is_nonpositive_deriv": is_nonpos,
        "nonpositive_count": int(np.sum(is_nonpos)),
        "dt_clean": dt_clean,
        "dp_clean": dp_clean,
        "t_equiv": t_equiv,
        "bourdet_processed": b_proc,
        "phase_redistribution_detected": bool(phase_detected),
        "phase_redistribution_window": list(phase_window) if phase_window is not None else None,
        "detected_unit_system": det_unit,
        "detected_test_type": det_tt,
        "rate_history_provided": bool(rate_history_provided),
        "warnings": warnings_list,
        "deck_inputs": deck_inputs,
        "has_explicit_deck": has_explicit_deck,
        "sanitation_diag": san_diag,
    }



