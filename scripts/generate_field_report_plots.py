"""
Script Vẽ Báo cáo Đồ thị Trực quan hóa Dữ liệu Thử vỉa Thực tế (Field Data Visual Report Generator).
Tạo các đồ thị Log-Log Diagnostic Plots chất lượng cao (300 DPI), bản đồ trọng số Integrated Gradients,
và biểu đồ so sánh đồng thuận Multi-Agent AI cho dữ liệu thực tế bo_so_lieu_thuc_te.md.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Đảm bảo UTF-8 encoding
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.verify_raw_field_data import preprocess_field_data
from src.agents.coordinator import PTACoordinatorAgent
from src.data.generator import FLOW_REGIMES

REPORTS_DIR = "e:/project/reports"
EXTRACTED_DIR = "e:/project/data/raw/extracted"

def setup_matplotlib_style():
    plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Segoe UI', 'Arial']
    plt.rcParams['axes.edgecolor'] = '#cbd5e1'
    plt.rcParams['axes.linewidth'] = 1.2

def generate_visual_report_plots():
    setup_matplotlib_style()
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    print("\n" + "="*75)
    print(" 🎨 ĐANG KHỞI TẠO BỘ ĐỒ THỊ BÁO CÁO TRỰC QUAN HÓA DỮ LIỆU THỰC TẾ")
    print("="*75)
    
    coordinator = PTACoordinatorAgent()
    
    cases = [
        {
            'id': 1,
            'name': 'Carry City Well 29 (Hunton Lime, Oklahoma)',
            'file': os.path.join(EXTRACTED_DIR, 'field_carry_city_well29.csv'),
            'fig_name': 'report_fig1_carry_city_well29.png',
            'desc': 'Thử nghiệm đa lưu lượng mỏ Hunton Lime (P_r = 1600 psia)'
        },
        {
            'id': 2,
            'name': 'Vietsovpetro Beluga Field (Oligocene Fracture Buildup Test)',
            'file': os.path.join(EXTRACTED_DIR, 'field_vietsovpetro_oligo.csv'),
            'fig_name': 'report_fig2_vietsovpetro_oligo.png',
            'desc': 'Thử nghiệm hồi phục áp suất giếng nứt vỉa mỏ Beluga (Bể Cửu Long)'
        },
        {
            'id': 3,
            'name': 'Alpha A-1 PROSPER Gas Lift Well Test',
            'file': os.path.join(EXTRACTED_DIR, 'field_spe_alpha_a1.csv'),
            'fig_name': 'report_fig3_spe_alpha_a1.png',
            'desc': 'Khảo sát thử giếng khai thác Gas Lift Alpha A-1 (P_res = 2498 psig)'
        }
    ]
    
    all_res = []
    
    for case in cases:
        print(f"\n 📸 Vẽ Đồ thị Báo cáo Case {case['id']}: {case['name']}...")
        df = pd.read_csv(case['file'])
        
        # Preprocessing & Multi-Agent Inference
        dt_clean, dp_clean, bourdet_dp, t_grid, dp_resample, bourdet_resample, X_scaled = preprocess_field_data(
            df, 'time_hours', 'pressure_psia', L_factor=0.25, target_points=128
        )
        
        consensus_res = coordinator.diagnose_consensus(t_grid, dp_resample, threshold=0.5)
        explanation = coordinator.explain_consensus(t_grid, dp_resample)
        
        c_probs = consensus_res['consensus_predictions']
        r_probs = consensus_res['agent_details']['resnet_expert']['predictions']
        t_probs = consensus_res['agent_details']['transformer_expert']['predictions']
        agree_score = consensus_res['agreement_score']
        detected = consensus_res['consensus_regimes']
        
        all_res.append({
            'case': case,
            'c_probs': c_probs,
            'r_probs': r_probs,
            't_probs': t_probs,
            'agree_score': agree_score,
            'detected': detected
        })
        
        # --- Tạo Đồ thị Dashboard 3-Panels chất lượng cao ---
        fig = plt.figure(figsize=(13, 10))
        gs = gridspec.GridSpec(2, 2, height_ratios=[1.2, 1.0], width_ratios=[1.4, 1.0])
        
        # Panel 1: Log-Log Diagnostic Plot
        ax1 = fig.add_subplot(gs[0, :])
        ax1.loglog(dt_clean, dp_clean, 'ko', alpha=0.35, markersize=4, label=r'Dữ liệu Áp suất Thô $\Delta p$')
        ax1.loglog(t_grid, dp_resample, 'b.-', linewidth=1.8, label=r'Áp suất Tái lấy mẫu $\Delta p$')
        ax1.loglog(t_grid, bourdet_resample, 'r.-', linewidth=2.2, label=r'Đạo hàm Bourdet $\Delta p^\prime$ ($L=0.25$)')
        
        ax1.set_ylabel(r'Biến thiên Áp suất $\Delta p$ & Đạo hàm $\Delta p^\prime$ (psi)', fontsize=11, fontweight='bold')
        ax1.set_title(f"BÁO CÁO PHÂN TÍCH THỬ VỈA: {case['name'].upper()}\nMulti-Agent Agreement Score: {agree_score*100:.1f}% | Detected Regimes: {', '.join(detected)}", 
                      fontsize=12, fontweight='bold', color='#1e1b4b', pad=12)
        ax1.grid(True, which="both", ls="--", alpha=0.5)
        ax1.legend(loc='upper left', fontsize=10, frameon=True, facecolor='white', framealpha=0.9)
        
        # Panel 2: Integrated Gradients Feature Importance Map
        ax2 = fig.add_subplot(gs[1, 0])
        attr_dp = np.array(explanation['consensus_attributions_dp'])
        log_t = np.log10(t_grid)
        
        ax2.bar(log_t, attr_dp, width=0.035, color='#dc2626', alpha=0.8, label='Attribution Importance')
        ax2.set_xlabel(r'Thang Thời gian Log10($\Delta t$ hours)', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Trọng số Đóng góp Đặc trưng', fontsize=11, fontweight='bold')
        ax2.set_title('Bản đồ Trọng số Đặc trưng Integrated Gradients 1D', fontsize=11, fontweight='bold', color='#1e1b4b')
        ax2.grid(True, ls="--", alpha=0.5)
        ax2.legend(loc='upper right', fontsize=10)
        
        # Panel 3: Probability Breakdown Bar Chart
        ax3 = fig.add_subplot(gs[1, 1])
        y_pos = np.arange(len(FLOW_REGIMES))
        probs_val = [c_probs[r] * 100 for r in FLOW_REGIMES]
        colors = ['#4f46e5' if p >= 50.0 else '#94a3b8' for p in probs_val]
        
        bars = ax3.barh(y_pos, probs_val, color=colors, height=0.6, alpha=0.85)
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(FLOW_REGIMES, fontsize=9.5)
        ax3.invert_yaxis()
        ax3.set_xlabel('Xác suất Nhận diện (%)', fontsize=11, fontweight='bold')
        ax3.set_xlim(0, 105)
        ax3.set_title('Xác suất Nhận diện Chế độ Dòng chảy', fontsize=11, fontweight='bold', color='#1e1b4b')
        
        for bar in bars:
            w = bar.get_width()
            if w > 1.0:
                ax3.text(w + 1.5, bar.get_y() + bar.get_height()/2, f'{w:.1f}%', 
                         va='center', ha='left', fontsize=8.5, fontweight='bold', color='#1e293b')
                         
        plt.tight_layout()
        out_fig_path = os.path.join(REPORTS_DIR, case['fig_name'])
        plt.savefig(out_fig_path, dpi=300)
        plt.close()
        print(f"    [XUẤT THÀNH CÔNG] Đồ thị đã lưu tại: {out_fig_path}")

    # --- 4. Tạo Đồ thị Tổng hợp So sánh Multi-Agent Expert Comparison (Fig 4) ---
    print("\n 📸 Vẽ Đồ thị So sánh Đồng thuận Multi-Agent Expert (Figure 4)...")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
    
    for idx, item in enumerate(all_res):
        ax = axes[idx]
        regimes = FLOW_REGIMES
        r_val = [item['r_probs'][r] * 100 for r in regimes]
        t_val = [item['t_probs'][r] * 100 for r in regimes]
        
        x = np.arange(len(regimes))
        width = 0.38
        
        ax.bar(x - width/2, r_val, width, label='ResNet Expert', color='#3b82f6', alpha=0.85)
        ax.bar(x + width/2, t_val, width, label='Transformer Expert', color='#8b5cf6', alpha=0.85)
        
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, rotation=45, ha='right', fontsize=8.5)
        ax.set_title(f"Case {idx+1}: {item['case']['name'][:25]}...\nAgreement: {item['agree_score']*100:.1f}%", 
                     fontsize=10, fontweight='bold', color='#1e1b4b')
        ax.set_ylim(0, 110)
        ax.grid(True, ls="--", alpha=0.5)
        if idx == 0:
            ax.set_ylabel('Xác suất Chẩn đoán (%)', fontsize=11, fontweight='bold')
            ax.legend(loc='upper right', fontsize=9)
            
    plt.tight_layout()
    fig4_path = os.path.join(REPORTS_DIR, 'report_fig4_multi_agent_comparison.png')
    plt.savefig(fig4_path, dpi=300)
    plt.close()
    print(f"    [XUẤT THÀNH CÔNG] Đồ thị so sánh đã lưu tại: {fig4_path}")
    
    print("="*75 + "\n")
    return all_res

if __name__ == "__main__":
    generate_visual_report_plots()
