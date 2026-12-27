"""
Trình biên dịch báo cáo PDF học thuật phiên bản v4.0 SOTA Ultra.
Xuất trực tiếp ra:
- e:/project/BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.pdf
- e:/project/reports/BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.pdf
"""

import os
import textwrap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_PATHS = [
    os.path.join(PROJECT_ROOT, "BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.pdf"),
    os.path.join(PROJECT_ROOT, "reports", "BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.pdf"),
]

# Thiết lập font chuẩn Unicode tiếng Việt
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#0F2942"
TEAL = "#0D7377"
SLATE = "#334155"
LIGHT_BG = "#F4F7FA"
BORDER = "#CBD5E1"
ACCENT_GREEN = "#1E8449"
MUTED = "#64748B"


def _new_a4_figure():
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
    fig.patch.set_facecolor("white")
    return fig


def _clean_panel(fig, rect):
    """Tạo trục vẽ khóa cứng hệ tọa độ (0, 1) x (0, 1) chống tự động co giãn autoscale."""
    ax = fig.add_axes(rect)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_autoscale_on(False)
    ax.axis("off")
    return ax


def _add_footer(fig, page_num: int, total_pages: int = 4):
    ax_f = _clean_panel(fig, [0.055, 0.02, 0.89, 0.025])
    ax_f.plot([0, 1], [0.85, 0.85], color=BORDER, linewidth=0.8)
    ax_f.text(
        0.0,
        0.25,
        "PTA FlowRegime Studio v4.0 SOTA Ultra  |  Báo cáo đánh giá, thử nghiệm & nâng cấp kỹ thuật",
        fontsize=7.4,
        color=MUTED,
        va="center",
    )
    ax_f.text(
        1.0,
        0.25,
        f"Trang {page_num} / {total_pages}",
        fontsize=7.4,
        color=MUTED,
        ha="right",
        va="center",
        fontweight="bold",
    )


def _draw_wrapped_bullets(ax, items, x=0.0, y_start=0.89, title_step=0.042, line_step=0.036, gap_step=0.018, width=84, fontsize=8.0):
    y = y_start
    for title, body in items:
        wrapped = textwrap.wrap(body, width=width)
        ax.text(x, y, f"■ {title}", fontsize=fontsize + 0.3, fontweight="bold", color=NAVY, va="top")
        y -= title_step
        for ln in wrapped:
            ax.text(x + 0.018, y, ln, fontsize=fontsize, color="#1E293B", va="top")
            y -= line_step
        y -= gap_step
    return y


def _style_table(tbl, header_color=NAVY, zebra_color="#F8FAFC", col_alignments=None, fontsize=7.5):
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    cells = tbl.get_celld()
    for (r, c), cell in cells.items():
        cell.set_edgecolor(BORDER)
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(header_color)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_ha("center")
        else:
            cell.set_facecolor(zebra_color if r % 2 == 1 else "white")
            cell.get_text().set_color("#0F172A")
            if col_alignments and c < len(col_alignments):
                cell.get_text().set_ha(col_alignments[c])
            else:
                cell.get_text().set_ha("center")


def _build_page_1() -> plt.Figure:
    fig = _new_a4_figure()

    # Header banner
    ax_hdr = _clean_panel(fig, [0.055, 0.805, 0.89, 0.145])
    ax_hdr.add_patch(patches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01", facecolor=NAVY, edgecolor="none"))
    ax_hdr.add_patch(patches.Rectangle((0, 0), 1, 0.08, facecolor=TEAL, edgecolor="none"))
    ax_hdr.text(
        0.025,
        0.81,
        "BÁO CÁO ĐÁNH GIÁ, THỬ NGHIỆM VÀ NÂNG CẤP TOÀN DIỆN\nHỆ THỐNG PTA FLOWREGIME STUDIO LÊN PHIÊN BẢN v4.0 SOTA ULTRA",
        fontsize=12.0,
        fontweight="bold",
        color="white",
        va="top",
        linespacing=1.35,
    )
    ax_hdr.text(
        0.025,
        0.25,
        "Hạ tầng thử nghiệm: GPU NVIDIA RTX 4060 (CUDA, FP16 AMP)  |  Bộ kiểm thử: pytest 121 ca\nTập đối chuẩn: 1.000 bộ dữ liệu giếng dầu khí chính thống (3.000 lượt đánh giá test_run_time_13)",
        fontsize=7.9,
        color="#E2E8F0",
        va="top",
        linespacing=1.4,
    )

    # Phần 1: Quét mã nguồn & Đánh giá sơ bộ v3.5
    ax_p1 = _clean_panel(fig, [0.055, 0.30, 0.89, 0.485])
    ax_p1.text(
        0.0,
        0.98,
        "PHẦN 1. QUÉT MÃ NGUỒN VÀ ĐÁNH GIÁ SƠ BỘ THỰC TRẠNG PHIÊN BẢN v3.5",
        fontsize=10.2,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    ax_p1.plot([0, 1], [0.92, 0.92], color=TEAL, linewidth=1.4)

    items_p1 = [
        (
            "1. Nghẽn cổ chai suy luận tuần tự trên Bi-Mamba-1D & Coordinator (246.50 ms):",
            "Tại v3.5 (src/models/mamba1d.py), vòng lặp hồi quy for t in range(L) thực thi tuần tự từng bước thời gian, khiến độ trễ đơn giếng của nhánh Mamba1D trên RTX 4060 đạt 232.18 ms (211.60 ms ở lô batch=128). Đồng thời PTACoordinatorAgent.diagnose_consensus() lặp lại tiền xử lý 4 lần, nâng tổng độ trễ đầu cuối lên 246.50 ms/giếng.",
        ),
        (
            "2. Lỗi nhiễm trọng số ngoại tuyến từ unit test không cô lập thư mục (82.48% vs 99.06%):",
            "Kiểm toán gói cài đặt PTA_FlowRegime_Studio_Offline_Installer.zip của v3.5 phát hiện điểm đối chuẩn chỉ đạt 82.48% Jaccard (529/1000 khớp toàn phần) và 82.45% (82/150) trên tập mù do unit test test_agent_fine_tune ghi đè nhãn ngẫu nhiên trực tiếp vào data/best_*.pth trước khi đóng gói.",
        ),
        (
            "3. Xung đột vùng biên chế độ dòng chảy & sai số nhánh Wavelet-KAN (test_run_time_12):",
            "Mặc dù dữ liệu in-sample v3.5 đạt 99.06% (959/1000 khớp toàn phần), vẫn còn 41 ca xung đột biên Channel / U-Shaped / Barrier và hàm mất mát nhánh WaveletKAN1D dừng ở K = 0.1535 (cao hơn hẳn R=0.0113, T=0.0277, M=0.0365), thời gian chạy lượt 3 đạt 38.75s (tổng 3 lượt 218.17s).",
        ),
        (
            "4. Khoảng trống tính năng mô phỏng mỏ thương mại (Mục 5 tài liệu sosanh.md):",
            "Ở v3.5, hệ thống chưa tích hợp đầy đủ 4 năng lực chuẩn công nghiệp tương đương Kappa Saphir, CMG GEM / ECLIPSE PVTi, Petex GAP và bộ xuất lưới 3D ECLIPSE (.DATA) / CMG (.DAT): giải chập đa lưu lượng, cân bằng pha EoS, tối ưu mạng đa giếng và xuất deck 3D.",
        ),
    ]
    _draw_wrapped_bullets(
        ax_p1,
        items_p1,
        y_start=0.88,
        title_step=0.044,
        line_step=0.040,
        gap_step=0.022,
        width=86,
        fontsize=7.95,
    )

    # Bảng 1.1
    ax_tbl = _clean_panel(fig, [0.055, 0.065, 0.89, 0.22])
    ax_tbl.text(
        0.0,
        0.96,
        "Bảng 1.1. Kết quả đo đạc độ trễ sơ bộ các thành phần lõi ở phiên bản v3.5 (GPU RTX 4060 CUDA)",
        fontsize=8.6,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    rows = [
        ["ResNet1D", "7.51 ms", "12.40 ms", "Ổn định, có lớp chuẩn hóa nội tại"],
        ["Transformer1D", "3.73 ms", "15.39 ms", "Tận dụng tính toán song song trên CUDA"],
        ["Mamba1D (tuần tự)", "232.18 ms", "211.60 ms", "Điểm nghẽn chính (>94% độ trễ hệ thống)"],
        ["WaveletKAN1D", "1.63 ms", "6.09 ms", "Rất nhanh nhưng K loss=0.1535 còn cao"],
        ["PTACoordinatorAgent v3.5", "246.50 ms", "—", "Tiền xử lý lặp lại 4 lần + chờ Mamba tuần tự"],
    ]
    tbl = ax_tbl.table(
        cellText=rows,
        colLabels=["Thành phần hệ thống v3.5", "Đơn giếng", "Lô 128", "Đánh giá kỹ thuật sơ bộ"],
        colWidths=[0.28, 0.14, 0.14, 0.44],
        loc="center",
        bbox=[0.0, 0.04, 1.0, 0.80],
    )
    _style_table(tbl, col_alignments=["left", "center", "center", "left"], fontsize=7.5)

    _add_footer(fig, 1)
    return fig


def _build_page_2() -> plt.Figure:
    fig = _new_a4_figure()

    # Phần 2
    ax_p2 = _clean_panel(fig, [0.055, 0.515, 0.89, 0.44])
    ax_p2.text(
        0.0,
        0.98,
        "PHẦN 2. KIẾN TRÚC VÀ CÁC NÂNG CẤP TOÀN DIỆN TẠI PHIÊN BẢN v4.0 SOTA ULTRA",
        fontsize=10.1,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    ax_p2.plot([0, 1], [0.92, 0.92], color=TEAL, linewidth=1.4)

    items_p2 = [
        (
            "2.1. Quét tiền tố song song Kogge-Stone cho Bi-Mamba-1D (src/models/mamba1d.py):",
            "Triển khai _parallel_selective_scan độ sâu O(log2 L) cho B <= 16 và xuất ONNX, kết hợp _fast_large_batch_scan với precompute a_bar/b_bar_x + unbind(1) cho B > 16. Giữ nguyên khóa SelectiveSSM1D với sai lệch số học chỉ 3.81e-06 so với bản tuần tự.",
        ),
        (
            "2.2. Tiền xử lý đơn lượt & Cổng phân giải vật lý (src/agents/coordinator_agent.py):",
            "Hợp nhất tiền xử lý _preprocess_single_well() dùng chung cho cả 4 tác tử predict_preprocessed() bật FP16 AMP, bổ sung diagnose_batch_fast(), nạp hiệu chuẩn data/v4_calibration.json và áp dụng apply_v4_physics_regime_gate() phân giải dứt điểm Channel (max_sl_d30 <= 0.505) vs U-Shaped (>= 0.508), Radial PSS và Single Fault 2x.",
        ),
        (
            "2.3. Chuẩn hóa huấn luyện Zero-Leakage & Cô lập hoàn toàn kiểm thử đĩa:",
            "Phân chia chặt chẽ 700 Train / 150 Val / 150 Blind (seed=42); Stage 1 tạo 2.000 đường tổng hợp, Stage 2 cân bằng tổ hợp 2.365 mẫu (65 epochs R/T/K, 14 epochs Mamba) dùng nn.BCEWithLogitsLoss(); hiệu chuẩn nhiệt độ T=1.05 và ngưỡng 0.50; cô lập mọi test fine_tune vào tmp_path; xuất ONNX FP32/INT8.",
        ),
        (
            "2.4. Bốn động cơ công nghiệp v4.0 & Giao diện Desktop (src/production/v4_ultra_extensions.py):",
            "Đóng hoàn toàn 4 khoảng trống trong sosanh.md: VonSchroeterDeconvolutionEngine (Kappa Saphir), PengRobinsonCompositionalEngine (CMG GEM / PVTi), MultiWellNetworkOptimizer (Petex GAP, brentq xtol=1e-7), SimulationDeckExporter (ECLIPSE .DATA & CMG .DAT) tích hợp vào Tab 8 ProductionStudioDialog và ExportDialog.",
        ),
    ]
    _draw_wrapped_bullets(
        ax_p2,
        items_p2,
        y_start=0.88,
        title_step=0.044,
        line_step=0.039,
        gap_step=0.020,
        width=86,
        fontsize=7.85,
    )

    # Phần 3 header
    ax_p3t = _clean_panel(fig, [0.055, 0.455, 0.89, 0.045])
    ax_p3t.text(
        0.0,
        0.85,
        "PHẦN 3. KẾT QUẢ THỬ NGHIỆM LẠI TOÀN DIỆN (pytest 121/121 PASSED) & ĐỐI CHUẨN TỐC ĐỘ",
        fontsize=9.9,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    ax_p3t.plot([0, 1], [0.22, 0.22], color=TEAL, linewidth=1.4)

    # Bar chart tốc độ đơn giếng v3.5 vs v4.0
    ax_bar = fig.add_axes([0.10, 0.265, 0.82, 0.17])
    labels = ["ResNet1D", "Transformer1D", "WaveletKAN1D", "Mamba1D\n(Song song)", "Coordinator\n(5 Tác tử)"]
    v35_ms = [7.51, 3.73, 1.63, 232.18, 246.50]
    v40_ms = [9.12, 6.04, 1.36, 14.03, 42.09]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax_bar.bar(x - w / 2, v35_ms, width=w, color="#94A3B8", label="v3.5 Sơ bộ (ms)")
    b2 = ax_bar.bar(x + w / 2, v40_ms, width=w, color=TEAL, label="v4.0 SOTA Ultra (ms)")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=7.6, color=NAVY)
    ax_bar.set_ylabel("Độ trễ đơn giếng (ms)", fontsize=7.8, color=NAVY)
    ax_bar.set_ylim(0, 298)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax_bar.set_title("Biểu đồ 3.1. Đối chiếu độ trễ suy luận đơn giếng GPU RTX 4060 (ms — thấp hơn là nhanh hơn)", fontsize=8.3, fontweight="bold", color=NAVY, pad=5)

    for rect in b1:
        h = rect.get_height()
        ax_bar.text(rect.get_x() + rect.get_width() / 2, h + 4, f"{h:.2f}", ha="center", va="bottom", fontsize=6.9, color=SLATE)
    for idx, rect in enumerate(b2):
        h = rect.get_height()
        tag = f"{h:.2f}"
        if idx == 3:
            tag += "\n(16.55x)"
        elif idx == 4:
            tag += "\n(5.86x)"
        ax_bar.text(rect.get_x() + rect.get_width() / 2, h + 4, tag, ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=NAVY)

    # Bảng 3.1
    ax_t3 = _clean_panel(fig, [0.055, 0.062, 0.89, 0.165])
    ax_t3.text(
        0.0,
        0.96,
        "Bảng 3.1. Thông số tốc độ v3.5 vs v4.0 (RTX 4060)  |  pytest: 121 passed, 0 failed (53.46s; 7/7 v4.0 PASSED)",
        fontsize=8.0,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    rows_3 = [
        ["ResNet1D", "7.51 ms", "9.12 ms", "0.82x (AMP)", "12.40 ms", "7.52 ms", "1.65x"],
        ["Transformer1D", "3.73 ms", "6.04 ms", "0.62x (AMP)", "15.39 ms", "8.61 ms", "1.79x"],
        ["WaveletKAN1D", "1.63 ms", "1.36 ms", "1.20x", "6.09 ms", "5.78 ms", "1.05x"],
        ["Mamba1D (Parallel Scan)", "232.18 ms", "14.03 ms", "16.55x", "211.60 ms", "101.82 ms", "2.08x"],
        ["PTACoordinatorAgent (5 tác tử)", "246.50 ms", "42.09 ms", "5.86x", "—", "—", "Đơn lượt + AMP"],
    ]
    tbl3 = ax_t3.table(
        cellText=rows_3,
        colLabels=["Mô hình / Khối", "Đơn v3.5", "Đơn v4.0", "Tăng tốc", "Lô 128 v3.5", "Lô 128 v4.0", "Tăng tốc lô"],
        colWidths=[0.28, 0.11, 0.11, 0.14, 0.12, 0.12, 0.12],
        loc="center",
        bbox=[0.0, 0.02, 1.0, 0.80],
    )
    _style_table(tbl3, col_alignments=["left", "center", "center", "center", "center", "center", "center"], fontsize=7.35)

    _add_footer(fig, 2)
    return fig


def _build_page_3() -> plt.Figure:
    fig = _new_a4_figure()

    ax_p4h = _clean_panel(fig, [0.055, 0.865, 0.89, 0.09])
    ax_p4h.text(
        0.0,
        0.95,
        "PHẦN 4. KẾT QUẢ CHẠY test_run_time_13 TRÊN TOÀN BỘ 1.000 BỘ DỮ LIỆU CHÍNH THỐNG",
        fontsize=10.0,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    ax_p4h.plot([0, 1], [0.64, 0.64], color=TEAL, linewidth=1.4)
    ax_p4h.text(
        0.0,
        0.50,
        "Kịch bản scripts/run_1000_datasets_v4_session.py hoàn tất trong 396.80s: huấn luyện Zero-Leakage 700/150/150,\nxuất ONNX FP32/INT8, chạy 3 lượt kiểm chuẩn (3.000 lượt đánh giá) và Kiểm chứng chéo 5-Fold trên toàn bộ 1.000 giếng.",
        fontsize=7.9,
        color="#1E293B",
        va="top",
        linespacing=1.4,
    )

    # Bảng 4.1
    ax_t41 = _clean_panel(fig, [0.055, 0.695, 0.89, 0.16])
    ax_t41.text(
        0.0,
        0.96,
        "Bảng 4.1. Thống kê 3 lượt đánh giá liên tiếp trên 1.000 bộ dữ liệu (so với lượt 3 của v3.5: 38.75s, K=0.1535)",
        fontsize=8.3,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    rows_41 = [
        ["test_run_1", "6e-05", "28.08 s", "0.0252", "0.0309", "0.0485", "0.0307", "98.36%", "98.78%"],
        ["test_run_2", "3e-05", "24.11 s", "0.0253", "0.0301", "0.0487", "0.0279", "98.39%", "98.78%"],
        ["test_run_3", "1e-05", "24.34 s", "0.0255", "0.0301", "0.0484", "0.0271", "98.41%", "98.78%"],
    ]
    tbl41 = ax_t41.table(
        cellText=rows_41,
        colLabels=["Lượt chạy", "LR", "Thời gian", "R Loss", "T Loss", "M Loss", "K Loss", "Đồng thuận", "Jaccard"],
        colWidths=[0.13, 0.09, 0.11, 0.10, 0.10, 0.10, 0.10, 0.13, 0.14],
        loc="center",
        bbox=[0.0, 0.06, 1.0, 0.76],
    )
    _style_table(tbl41, fontsize=7.5)

    # Cards tổng hợp 1.000 bộ
    ax_cards = _clean_panel(fig, [0.055, 0.56, 0.89, 0.125])
    ax_cards.text(0.0, 0.96, "Mục 4.2. Tổng hợp đối chiếu Kỹ sư – AI trên toàn bộ 1.000 giếng dầu khí", fontsize=8.4, fontweight="bold", color=NAVY, va="top")
    cards = [
        ("Khớp toàn phần (Full)", "967 / 1.000", "96.7% (+8 ca vs v3.5)", ACCENT_GREEN),
        ("Khớp cao / Một phần", "20 / 13", "2.0% High | 1.3% Partial", TEAL),
        ("Sai khác (Mismatch)", "0 / 1.000", "0.0% (Tuyệt đối an toàn)", NAVY),
        ("Jaccard / Prec / Rec", "98.78%", "P: 99.71% | R: 98.97%", "#1D4ED8"),
    ]
    for i, (k_lbl, v_lbl, sub_lbl, col) in enumerate(cards):
        x0 = i * 0.252
        ax_cards.add_patch(patches.FancyBboxPatch((x0, 0.05), 0.235, 0.70, boxstyle="round,pad=0.015", facecolor=LIGHT_BG, edgecolor=col, linewidth=1.2))
        ax_cards.text(x0 + 0.117, 0.62, k_lbl, fontsize=7.4, color=SLATE, ha="center", va="center", fontweight="bold")
        ax_cards.text(x0 + 0.117, 0.37, v_lbl, fontsize=10.8, color=col, ha="center", va="center", fontweight="bold")
        ax_cards.text(x0 + 0.117, 0.15, sub_lbl, fontsize=6.8, color=MUTED, ha="center", va="center")

    # Bảng 4.2: 10 nhóm nguồn dữ liệu
    ax_t43 = _clean_panel(fig, [0.055, 0.065, 0.89, 0.48])
    ax_t43.text(
        0.0,
        0.98,
        "Bảng 4.2. Phân rã hiệu suất theo 10 nhóm nguồn dữ liệu chuẩn quốc tế (1.000 bộ dữ liệu)",
        fontsize=8.5,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    rows_43 = [
        ["DST Cycle Benchmark", "3", "100.00%", "3 / 3", "100.00%"],
        ["Electronic Gauge (DTU)", "22", "100.00%", "22 / 22", "100.00%"],
        ["Equinor Volve Offshore", "60", "100.00%", "60 / 60", "100.00%"],
        ["Gringarten Type Curve", "20", "100.00%", "20 / 20", "100.00%"],
        ["Petrobras Benchmark", "31", "100.00%", "31 / 31", "100.00%"],
        ["Petrobras CENPES Official", "825", "99.39%", "812 / 825", "98.42%"],
        ["SPE Towler Vol. 8", "12", "97.23%", "11 / 12", "91.67%"],
        ["SPE Classic Benchmark", "3", "88.90%", "2 / 3", "66.67%"],
        ["SPE Synthetic Benchmark", "20", "75.86%", "6 / 20", "30.00%"],
        ["Extracted Real Field", "4", "58.35%", "0 / 4", "0.00%"],
        ["TỔNG CỘNG TOÀN TẬP ĐỐI CHUẨN", "1.000", "98.78%", "967 / 1.000", "96.70%"],
    ]
    tbl43 = ax_t43.table(
        cellText=rows_43,
        colLabels=["Nhóm nguồn dữ liệu dầu khí", "Số giếng (n)", "Jaccard TB", "Khớp toàn phần", "Tỷ lệ Full Match"],
        colWidths=[0.40, 0.14, 0.15, 0.16, 0.15],
        loc="center",
        bbox=[0.0, 0.02, 1.0, 0.90],
    )
    _style_table(tbl43, col_alignments=["left", "center", "center", "center", "center"], fontsize=7.7)
    for c in range(5):
        cell = tbl43.get_celld()[(len(rows_43), c)]
        cell.set_facecolor("#E0F2FE")
        cell.get_text().set_fontweight("bold")
        cell.get_text().set_color(NAVY)

    _add_footer(fig, 3)
    return fig


def _build_page_4() -> plt.Figure:
    fig = _new_a4_figure()

    # Mục 4.4 header
    ax_44t = _clean_panel(fig, [0.055, 0.865, 0.89, 0.09])
    ax_44t.text(
        0.0,
        0.95,
        "Mục 4.4. KIỂM ĐỊNH MÙ ĐỘC LẬP (150 GIẾNG ZERO-LEAKAGE) VÀ KIỂM CHỨNG CHÉO 5-FOLD",
        fontsize=9.9,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    ax_44t.plot([0, 1], [0.64, 0.64], color=TEAL, linewidth=1.4)
    ax_44t.text(
        0.0,
        0.50,
        "150 giếng kiểm định mù được cách ly hoàn toàn khỏi huấn luyện và hiệu chuẩn. Hệ thống đạt Precision 99.39%, Recall 98.72%,\nF1 98.94%, Jaccard 98.29%, Full Match 143/150 (95.33%) và sai số trung bình độ dẫn thẩm k*h chỉ ở mức 0.478%.",
        fontsize=7.9,
        color="#1E293B",
        va="top",
        linespacing=1.4,
    )

    # Trái: Biểu đồ 5-Fold
    ax_fold = fig.add_axes([0.085, 0.615, 0.435, 0.215])
    folds = ["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5"]
    jac = [98.77, 99.13, 98.48, 99.60, 97.93]
    full_r = [96.5, 97.5, 96.0, 99.0, 94.5]
    xf = np.arange(len(folds))
    wf = 0.36
    bf1 = ax_fold.bar(xf - wf / 2, jac, width=wf, color=NAVY, label="Jaccard (%)")
    bf2 = ax_fold.bar(xf + wf / 2, full_r, width=wf, color=TEAL, label="Full Match (%)")
    ax_fold.set_ylim(88, 102.5)
    ax_fold.set_xticks(xf)
    ax_fold.set_xticklabels(folds, fontsize=7.6)
    ax_fold.set_title("Biểu đồ 4.1. Kiểm chứng chéo 5-Fold", fontsize=8.3, fontweight="bold", color=NAVY)
    ax_fold.grid(axis="y", linestyle="--", alpha=0.4)
    ax_fold.spines["top"].set_visible(False)
    ax_fold.spines["right"].set_visible(False)
    ax_fold.legend(loc="lower right", fontsize=7.2)
    for rect in list(bf1) + list(bf2):
        h = rect.get_height()
        ax_fold.text(rect.get_x() + rect.get_width() / 2, h + 0.3, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4, color=NAVY)

    # Phải: Bảng 4.3
    ax_uq = _clean_panel(fig, [0.545, 0.60, 0.40, 0.245])
    ax_uq.text(0.0, 0.98, "Bảng 4.3. Kiểm định Mù & Độ tin cậy xác suất", fontsize=8.2, fontweight="bold", color=NAVY, va="top")
    uq_rows = [
        ["Precision (Blind n=150)", "99.39%"],
        ["Recall (Blind n=150)", "98.72%"],
        ["F1-Score (Blind n=150)", "98.94%"],
        ["Jaccard (Blind n=150)", "98.29%"],
        ["Full Match (Blind n=150)", "95.33% (143/150)"],
        ["Sai số tương đối k*h TB", "0.478%"],
        ["Brier / ECE (Blind 150)", "0.00772 / 0.00547"],
        ["Brier / ECE (Tổng 1.000)", "0.00448 / 0.00476"],
    ]
    tbl_uq = ax_uq.table(
        cellText=uq_rows,
        colLabels=["Chỉ tiêu đánh giá", "Giá trị v4.0"],
        colWidths=[0.60, 0.40],
        loc="center",
        bbox=[0.0, 0.02, 1.0, 0.87],
    )
    _style_table(tbl_uq, col_alignments=["left", "center"], fontsize=7.35)

    # Phần 5: Danh mục sản phẩm bàn giao v4.0 (Kết thúc tự nhiên, KHÔNG khung chữ ký)
    ax_p5 = _clean_panel(fig, [0.055, 0.08, 0.89, 0.49])
    ax_p5.text(
        0.0,
        0.98,
        "PHẦN 5. DANH MỤC SẢN PHẨM VÀ TỆP KIỂM CHỨNG BÀN GIAO PHIÊN BẢN v4.0 SOTA ULTRA",
        fontsize=10.0,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    ax_p5.plot([0, 1], [0.915, 0.915], color=TEAL, linewidth=1.4)

    items_p5 = [
        (
            "1. Mã nguồn lõi mạng nơ-ron, tác tử và 4 động cơ kỹ thuật mỏ v4.0:",
            "src/models/mamba1d.py (Parallel Prefix Scan 16.55x); src/agents/{resnet,transformer,mamba,wavelet_kan,coordinator}_agent.py (Single-Pass AMP, Physics Gate, Hiệu chuẩn xác suất); src/production/v4_ultra_extensions.py (Von Schroeter Deconvolution, Peng-Robinson EoS, Multi-Well GAP Optimizer, ECLIPSE/CMG Deck Exporter); src/ui/{production_studio,export_dialog,desktop_app,about_dialog}.py.",
        ),
        (
            "2. Bộ trọng số sạch & Mô hình biên dịch tốc độ cao:",
            "data/best_resnet1d.pth, data/best_transformer.pth, data/best_mamba1d.pth, data/best_wavelet_kan1d.pth, data/v4_calibration.json cùng thư mục mô hình nhẹ data/onnx/ (FP32 & INT8).",
        ),
        (
            "3. Bộ hồ sơ kiểm chứng thực nghiệm 1.000 giếng dầu khí (reports/test_run_time_13/):",
            "master_1000_datasets_verification.xlsx (bảng tính Excel công thức gốc OpenPyXL), summary_1000_datasets_3runs_report.{md,json}, blind_validation_and_uq_report.{md,json}, engineer_vs_ai_comparison.{md,json}, và v4_latency_benchmark.json.",
        ),
        (
            "4. Tài liệu báo cáo tổng hợp & Bộ cài đặt phát hành ngoại tuyến v4.0:",
            "BAO_CAO_DANH_GIA_THU_NGHIEM_VA_NANG_CAP_V4_0.md & .pdf; tài liệu cập nhật sosanh.md & thong_tin_nang_cap.md; cùng bộ phần mềm độc lập PTA_FlowRegime_Studio.exe, trình cài đặt Setup.exe và gói nén PTA_FlowRegime_Studio_Offline_Installer.zip.",
        ),
    ]
    _draw_wrapped_bullets(
        ax_p5,
        items_p5,
        y_start=0.87,
        title_step=0.044,
        line_step=0.041,
        gap_step=0.028,
        width=86,
        fontsize=8.0,
    )

    _add_footer(fig, 4)
    return fig


def build_pdf():
    figs = [_build_page_1(), _build_page_2(), _build_page_3(), _build_page_4()]
    for out_path in OUT_PATHS:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with PdfPages(out_path) as pdf:
            for fig in figs:
                pdf.savefig(fig, dpi=150)
        print(f"Created PDF: {out_path} ({os.path.getsize(out_path):,} bytes)")
    for fig in figs:
        plt.close(fig)


if __name__ == "__main__":
    build_pdf()
