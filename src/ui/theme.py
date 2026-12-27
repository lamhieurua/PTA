"""
Theme & Stylesheet Manager for PTA FlowRegime Studio.
Hỗ trợ chuyển đổi mượt mà giữa Giao Diện Tối Dầu Khí (Dark Petroleum Slate)
và Giao Diện Sáng Học Thuật (Light Academic).
"""

DARK_THEME = """
/* ==================== GLOBAL DARK PALETTE ==================== */
QMainWindow, QDialog, QWidget {
    background-color: #0f172a;
    color: #f1f5f9;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    font-size: 13px;
}

/* ==================== MENU BAR & MENUS ==================== */
QMenuBar {
    background-color: #1e293b;
    color: #e2e8f0;
    border-bottom: 1.5px solid #334155;
    padding: 3px 6px;
    font-weight: 600;
}
QMenuBar::item {
    background: transparent;
    padding: 5px 12px;
    border-radius: 4px;
}
QMenuBar::item:selected {
    background-color: #3b82f6;
    color: #ffffff;
}
QMenu {
    background-color: #1e293b;
    color: #f1f5f9;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 4px;
}
QMenu::item {
    padding: 6px 28px 6px 24px;
    border-radius: 4px;
}
QMenu::item:selected {
    background-color: #2563eb;
    color: #ffffff;
}
QMenu::separator {
    height: 1px;
    background-color: #334155;
    margin: 4px 8px;
}

/* ==================== TOOLBAR ==================== */
QToolBar {
    background-color: #1e293b;
    border-bottom: 1px solid #334155;
    padding: 4px;
    spacing: 6px;
}
QToolButton {
    background: transparent;
    color: #e2e8f0;
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 6px 10px;
    font-weight: 600;
}
QToolButton:hover {
    background-color: #334155;
    border: 1px solid #64748b;
}
QToolButton:pressed {
    background-color: #2563eb;
    color: #ffffff;
}

/* ==================== STATUS BAR ==================== */
QStatusBar {
    background-color: #0b1120;
    color: #94a3b8;
    border-top: 1px solid #1e293b;
    padding: 2px 8px;
    font-size: 12px;
}

/* ==================== BUTTONS ==================== */
QPushButton {
    background-color: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 7px 16px;
    font-weight: 600;
    font-size: 13px;
}
QPushButton:hover {
    background-color: #1d4ed8;
}
QPushButton:pressed {
    background-color: #1e40af;
}
QPushButton:disabled {
    background-color: #334155;
    color: #64748b;
}

QPushButton#btn_secondary {
    background-color: #334155;
    color: #e2e8f0;
    border: 1px solid #475569;
}
QPushButton#btn_secondary:hover {
    background-color: #475569;
}

QPushButton#btn_success {
    background-color: #10b981;
    color: #ffffff;
}
QPushButton#btn_success:hover {
    background-color: #059669;
}

QPushButton#btn_warning {
    background-color: #f59e0b;
    color: #0f172a;
}
QPushButton#btn_warning:hover {
    background-color: #d97706;
}

/* ==================== TABLES ==================== */
QTableWidget, QTableView {
    background-color: #1e293b;
    color: #f8fafc;
    gridline-color: #334155;
    border: 1px solid #334155;
    border-radius: 6px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
    font-size: 12px;
}
QHeaderView::section {
    background-color: #0f172a;
    color: #94a3b8;
    padding: 6px 10px;
    border: 1px solid #334155;
    font-weight: bold;
}
QTableWidget QTableCornerButton::section {
    background-color: #0f172a;
    border: 1px solid #334155;
}

/* ==================== TABS ==================== */
QTabWidget::pane {
    border: 1px solid #334155;
    background-color: #1e293b;
    border-radius: 6px;
}
QTabBar::tab {
    background-color: #0f172a;
    color: #94a3b8;
    padding: 8px 16px;
    margin-right: 2px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    border: 1px solid #334155;
    border-bottom: none;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #1e293b;
    color: #38bdf8;
    border-color: #38bdf8 #334155 #1e293b #334155;
}
QTabBar::tab:hover:!selected {
    background-color: #1e293b;
    color: #e2e8f0;
}

/* ==================== GROUP BOX & FRAMES ==================== */
QGroupBox {
    background-color: #1e293b;
    border: 1.5px solid #334155;
    border-radius: 8px;
    margin-top: 14px;
    padding: 12px;
    font-weight: bold;
    color: #38bdf8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    background-color: #1e293b;
}

/* ==================== INPUTS & LISTS ==================== */
QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #0f172a;
    color: #f8fafc;
    border: 1.5px solid #334155;
    border-radius: 5px;
    padding: 5px 8px;
}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus {
    border-color: #38bdf8;
}
QComboBox QAbstractItemView {
    background-color: #1e293b;
    color: #f1f5f9;
    selection-background-color: #2563eb;
    border: 1px solid #334155;
}
QListWidget {
    background-color: #1e293b;
    color: #f1f5f9;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 4px;
}
QListWidget::item {
    padding: 6px 8px;
    border-radius: 4px;
}
QListWidget::item:selected {
    background-color: #2563eb;
    color: #ffffff;
}
QListWidget::item:hover:!selected {
    background-color: #334155;
}

/* ==================== PROGRESS BAR ==================== */
QProgressBar {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 5px;
    text-align: center;
    color: #ffffff;
    font-weight: bold;
    height: 18px;
}
QProgressBar::chunk {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3b82f6, stop:1 #10b981);
    border-radius: 4px;
}

/* ==================== SLIDER ==================== */
QSlider::groove:horizontal {
    border: 1px solid #334155;
    height: 6px;
    background: #0f172a;
    margin: 2px 0;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #38bdf8;
    border: 1px solid #0284c7;
    width: 16px;
    height: 16px;
    margin: -5px 0;
    border-radius: 8px;
}
QSlider::handle:horizontal:hover {
    background: #7dd3fc;
}

/* ==================== SCROLL BAR ==================== */
QScrollBar:vertical {
    border: none;
    background: #0f172a;
    width: 8px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #475569;
    min-height: 20px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #64748b;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QScrollBar:horizontal {
    border: none;
    background: #0f172a;
    height: 8px;
    margin: 0;
}
QScrollBar::handle:horizontal {
    background: #475569;
    min-width: 20px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal:hover {
    background: #64748b;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
}

/* ==================== 3D RESERVOIR VIEWER (ON-DEMAND) ==================== */
QDialog#Reservoir3DViewerDialog {
    background-color: #0b1120;
}
QFrame#reservoir_3d_controls {
    background-color: #111827;
    border: 1px solid #1e293b;
    border-radius: 8px;
}
QLabel#reservoir_3d_title {
    color: #38bdf8;
    font-size: 14px;
    font-weight: 700;
}
QLabel#reservoir_3d_summary {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 8px;
    color: #e2e8f0;
    font-size: 12px;
}
QPushButton#btn_tb_3d {
    font-weight: bold;
    color: #22d3ee;
    border: 1px solid #0891b2;
    background-color: #083344;
}
QPushButton#btn_tb_3d:hover {
    background-color: #0e7490;
    color: #f8fafc;
}
QLabel#reservoir_3d_cell_probe {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 5px 10px;
    color: #7dd3fc;
    font-family: Consolas, 'Segoe UI', monospace;
    font-size: 11.5px;
}
QLabel#status_copyright_ok {
    color: #34d399;
    font-weight: 600;
    padding: 0 6px;
}
QLabel#status_copyright_warn {
    color: #fbbf24;
    font-weight: 700;
    padding: 0 6px;
}
QFrame#cad_top_toolbar {
    background-color: #0a1222;
    border: 1px solid #1e293b;
    border-radius: 6px;
    padding: 3px 6px;
}
QTreeWidget#tree_scene_layers {
    background-color: #0d1526;
    color: #e2e8f0;
    border: 1px solid #1e293b;
    border-radius: 6px;
    font-size: 11.5px;
}
QTreeWidget#tree_scene_layers::item {
    padding: 3px 4px;
}
QTreeWidget#tree_scene_layers::item:selected {
    background-color: #1e3a5f;
    color: #38bdf8;
}
QPushButton#btn_cad_active {
    background-color: #0369a1;
    color: #f8fafc;
    border: 1px solid #22d3ee;
    font-weight: 700;
}
"""

LIGHT_THEME = """
/* ==================== GLOBAL LIGHT PALETTE ==================== */
QMainWindow, QDialog, QWidget {
    background-color: #f8fafc;
    color: #0f172a;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    font-size: 13px;
}

QMenuBar {
    background-color: #ffffff;
    color: #1e293b;
    border-bottom: 1.5px solid #cbd5e1;
    padding: 3px 6px;
    font-weight: 600;
}
QMenuBar::item:selected {
    background-color: #2563eb;
    color: #ffffff;
}
QMenu {
    background-color: #ffffff;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 4px;
}
QMenu::item:selected {
    background-color: #2563eb;
    color: #ffffff;
}
QToolBar {
    background-color: #ffffff;
    border-bottom: 1px solid #cbd5e1;
    padding: 4px;
    spacing: 6px;
}
QStatusBar {
    background-color: #f1f5f9;
    color: #475569;
    border-top: 1px solid #e2e8f0;
    padding: 2px 8px;
    font-size: 12px;
}
QPushButton {
    background-color: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 7px 16px;
    font-weight: 600;
    font-size: 13px;
}
QPushButton:hover {
    background-color: #1d4ed8;
}
QTableWidget, QTableView {
    background-color: #ffffff;
    color: #0f172a;
    gridline-color: #e2e8f0;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
}
QHeaderView::section {
    background-color: #f1f5f9;
    color: #334155;
    padding: 6px 10px;
    border: 1px solid #e2e8f0;
    font-weight: bold;
}
QGroupBox {
    background-color: #ffffff;
    border: 1.5px solid #cbd5e1;
    border-radius: 8px;
    margin-top: 14px;
    padding: 12px;
    font-weight: bold;
    color: #0284c7;
}
QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #ffffff;
    color: #0f172a;
    border: 1.5px solid #cbd5e1;
    border-radius: 5px;
    padding: 5px 8px;
}

/* ==================== 3D RESERVOIR VIEWER (LIGHT) ==================== */
QDialog#Reservoir3DViewerDialog {
    background-color: #f8fafc;
}
QFrame#reservoir_3d_controls {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
}
QLabel#reservoir_3d_title {
    color: #0284c7;
    font-size: 14px;
    font-weight: 700;
}
QLabel#reservoir_3d_summary {
    background-color: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 8px;
    color: #0f172a;
    font-size: 12px;
}
QPushButton#btn_tb_3d {
    font-weight: bold;
    color: #0e7490;
    border: 1px solid #06b6d4;
    background-color: #ecfeff;
}
QPushButton#btn_tb_3d:hover {
    background-color: #cffafe;
    color: #0f172a;
}
QLabel#reservoir_3d_cell_probe {
    background-color: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 5px 10px;
    color: #0369a1;
    font-family: Consolas, 'Segoe UI', monospace;
    font-size: 11.5px;
}
QLabel#status_copyright_ok {
    color: #047857;
    font-weight: 600;
    padding: 0 6px;
}
QLabel#status_copyright_warn {
    color: #b45309;
    font-weight: 700;
    padding: 0 6px;
}
QFrame#cad_top_toolbar {
    background-color: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 3px 6px;
}
QTreeWidget#tree_scene_layers {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    font-size: 11.5px;
}
QPushButton#btn_cad_active {
    background-color: #0284c7;
    color: #ffffff;
    border: 1px solid #0e7490;
    font-weight: 700;
}
"""

def apply_theme(app, theme_name="dark"):
    """
    Áp dụng bộ định dạng giao diện Qt Style Sheet cho toàn bộ ứng dụng.
    """
    if theme_name.lower() == "light":
        app.setStyleSheet(LIGHT_THEME)
    else:
        app.setStyleSheet(DARK_THEME)
