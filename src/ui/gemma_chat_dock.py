"""
Gemma 4 26B A4B Chat Dock UI (Post-Analysis Copilot - Gemini-style Sidebar).
Cung cấp khung hội thoại trực quan tích hợp ngay trên cửa sổ chính PTA FlowRegime Studio:
- Thanh trạng thái & nút Bật / Giải phóng RAM chủ động cho sidecar llama-server.
- Thẻ hướng dẫn gọn gàng (Graceful Fallback) khi người dùng chưa chép file .gguf (~15GB).
- Streaming văn bản thời gian thực qua GemmaStreamWorker (QThread) và render Markdown sau khi xong.
- 4 nút gợi ý nhanh (Quick Prompt Chips) & đính kèm ảnh đồ thị Log-Log Bourdet hiện tại.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional

from PyQt6.QtCore import QObject, QThread, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QDockWidget,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.agents.gemma_copilot_agent import (
    GemmaPTACopilot,
    GemmaServerManager,
    build_pta_system_prompt,
)
from src.ui.math_markdown_renderer import (
    format_streaming_preview,
    render_markdown_with_math,
)

QUICK_PROMPTS: List[str] = [
    "Giải thích diễn biến đạo hàm Bourdet",
    "Đánh giá Skin & hiệu ứng trữ giếng",
    "Kiểm tra mâu thuẫn vật lý & độ tin cậy AI",
    "Đề xuất giải pháp can thiệp / kích thích vỉa",
]


class _ServerBridgeSignals(QObject):
    """Cầu nối tín hiệu an toàn giữa luồng nền khởi chạy server và luồng giao diện Qt."""

    ready_signal = pyqtSignal()
    error_signal = pyqtSignal(str)


class GemmaStreamWorker(QThread):
    """
    Luồng QThread đọc token streaming từ `/v1/chat/completions` của llama-server
    mà không làm đơ giao diện PyQt6.
    """

    token_received = pyqtSignal(str)
    finished_reply = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        copilot: GemmaPTACopilot,
        messages: List[Dict[str, Any]],
        system_prompt: str = "",
        plot_image_b64: Optional[str] = None,
        temperature: float = 0.35,
        max_tokens: int = 2048,
        parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self.copilot = copilot
        self.messages = copy.deepcopy(messages)
        self.system_prompt = system_prompt
        self.plot_image_b64 = plot_image_b64
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        chunks: List[str] = []
        try:
            for token in self.copilot.stream_chat(
                messages=self.messages,
                plot_image_b64=self.plot_image_b64,
                system_prompt=self.system_prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stop_checker=lambda: self._stop_requested,
            ):
                if self._stop_requested:
                    break
                chunks.append(token)
                self.token_received.emit(token)

            self.finished_reply.emit("".join(chunks))
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class ChatInputTextEdit(QTextEdit):
    """Ô nhập liệu đa dòng: Enter để gửi, Shift+Enter để xuống dòng."""

    submit_requested = pyqtSignal()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                event.accept()
                self.submit_requested.emit()
                return
        super().keyPressEvent(event)


class ChatMessageBubble(QFrame):
    """Thẻ bong bóng tin nhắn riêng biệt cho Kỹ sư Mỏ và Trợ lý Gemma 4 26B."""

    def __init__(
        self,
        role: str,
        initial_text: str = "",
        theme: str = "dark",
        has_image: bool = False,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.role = role
        self.theme = theme
        self._raw_text = initial_text
        self._stream_chunk_count = 0

        vbox = QVBoxLayout(self)
        vbox.setContentsMargins(10, 8, 10, 8)
        vbox.setSpacing(4)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        title_txt = "👤 Kỹ sư Mỏ" if role == "user" else "✨ Gemma 4 26B A4B (Offline)"
        self.lbl_role = QLabel(title_txt)
        self.lbl_role.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        header_row.addWidget(self.lbl_role)
        if has_image:
            lbl_img = QLabel("📈 Đính kèm đồ thị Log-Log")
            lbl_img.setStyleSheet("color: #38bdf8; font-size: 11px; font-weight: 600;")
            header_row.addWidget(lbl_img)
        header_row.addStretch()
        vbox.addLayout(header_row)

        self.browser = QTextBrowser(self)
        self.browser.setOpenExternalLinks(False)
        self.browser.setFrameShape(QFrame.Shape.NoFrame)
        self.browser.setFont(QFont("Segoe UI", 10))
        self.browser.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.browser.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.browser.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.browser.document().setDocumentMargin(2)
        self.browser.document().documentLayout().documentSizeChanged.connect(self._adjust_height)

        if initial_text:
            if role == "assistant":
                self.browser.setHtml(render_markdown_with_math(initial_text, self.theme))
            else:
                self.browser.setPlainText(initial_text)
        else:
            self.browser.setPlainText("Đang suy nghĩ...")

        vbox.addWidget(self.browser)
        self.apply_theme_colors(theme)
        self._adjust_height()

    def _adjust_height(self, *args) -> None:
        doc = self.browser.document()
        vw = self.browser.viewport().width()
        if vw > 40:
            doc.setTextWidth(float(vw))
        elif doc.textWidth() <= 0:
            doc.setTextWidth(320.0)
        doc_h = int(doc.size().height())
        self.browser.setFixedHeight(max(28, doc_h + 14))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._adjust_height()

    def append_streaming_text(self, token: str) -> None:
        if self._raw_text == "" and token:
            self._raw_text = token
        else:
            self._raw_text += token
        self._stream_chunk_count += 1
        if self._stream_chunk_count % 18 == 0:
            self.browser.setHtml(render_markdown_with_math(self._raw_text, self.theme))
        else:
            self.browser.setPlainText(format_streaming_preview(self._raw_text))
        self._adjust_height()

    def finalize_markdown(self, full_text: str) -> None:
        self._raw_text = full_text or self._raw_text
        self._stream_chunk_count = 0
        if self._raw_text.strip():
            self.browser.setHtml(render_markdown_with_math(self._raw_text, self.theme))
        else:
            self.browser.setPlainText("(Không có nội dung phản hồi hoặc đã dừng sinh chữ.)")
        self._adjust_height()

    def apply_theme_colors(self, theme: str) -> None:
        self.theme = theme
        is_dark = str(theme).lower() != "light"
        if self.role == "user":
            bg = "#1e3a5f" if is_dark else "#dbeafe"
            border = "#3b82f6" if is_dark else "#93c5fd"
            role_col = "#93c5fd" if is_dark else "#1d4ed8"
            fg = "#f8fafc" if is_dark else "#0f172a"
        else:
            bg = "#1e293b" if is_dark else "#ffffff"
            border = "#334155" if is_dark else "#cbd5e1"
            role_col = "#34d399" if is_dark else "#047857"
            fg = "#f1f5f9" if is_dark else "#0f172a"

        self.setStyleSheet(
            f"ChatMessageBubble {{ background-color: {bg}; border: 1px solid {border}; border-radius: 10px; }}"
        )
        self.lbl_role.setStyleSheet(f"color: {role_col}; background: transparent; border: none;")
        self.browser.setStyleSheet(
            f'QTextBrowser {{ background: transparent; color: {fg}; border: none; font-family: "Segoe UI", "Cambria Math", Arial, sans-serif; font-size: 13px; }}'
        )
        if self.role == "assistant" and self._raw_text.strip():
            self.browser.setHtml(render_markdown_with_math(self._raw_text, self.theme))
            self._adjust_height()


class GemmaChatDock(QDockWidget):
    """
    Khung trợ lý hội thoại Offline Gemma 4 26B A4B gắn bên phải cửa sổ chính PTA FlowRegime Studio.
    """

    request_3d_view_signal = pyqtSignal(dict)

    def __init__(
        self,
        server_manager: Optional[GemmaServerManager] = None,
        copilot: Optional[GemmaPTACopilot] = None,
        plot_capture_cb: Optional[Callable[[], Optional[str]]] = None,
        theme: str = "dark",
        parent: Optional[QWidget] = None,
    ):
        super().__init__("✨ Trợ lý AI Gemma 4 26B A4B (Offline)", parent)
        self.setObjectName("GemmaChatDock")
        self.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea)
        self.setMinimumWidth(360)

        self.server_manager = server_manager or GemmaServerManager()
        self.copilot = copilot or GemmaPTACopilot(self.server_manager)
        self.plot_capture_cb = plot_capture_cb
        self.theme = theme

        self.current_bundle: Optional[Dict[str, Any]] = None
        self.current_system_prompt: str = ""
        self.chat_history: List[Dict[str, str]] = []
        self._bubbles: List[ChatMessageBubble] = []
        self._stream_worker: Optional[GemmaStreamWorker] = None
        self._streaming_bubble: Optional[ChatMessageBubble] = None
        self._is_booting: bool = False
        self._pending_prompt: Optional[str] = None

        self._signals = _ServerBridgeSignals(self)
        self._signals.ready_signal.connect(self._on_server_ready)
        self._signals.error_signal.connect(self._on_server_error)

        self._init_ui()
        self.apply_theme_colors(theme)
        self.refresh_status()

    def _init_ui(self) -> None:
        container = QWidget(self)
        root_layout = QVBoxLayout(container)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(8)

        # 1. Thanh trạng thái trên cùng + Nút Bật / Giải phóng RAM
        status_bar = QFrame(container)
        status_bar.setObjectName("gemmaStatusBar")
        sb_layout = QHBoxLayout(status_bar)
        sb_layout.setContentsMargins(8, 6, 8, 6)
        sb_layout.setSpacing(6)

        self.lbl_status = QLabel("Chưa nạp model")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        sb_layout.addWidget(self.lbl_status, stretch=1)

        self.btn_power = QPushButton("Bật / Giải phóng RAM")
        self.btn_power.setToolTip("Khởi chạy hoặc giải phóng RAM/VRAM của mô hình Gemma 4 26B offline")
        self.btn_power.clicked.connect(self.toggle_server_power)
        sb_layout.addWidget(self.btn_power)
        root_layout.addWidget(status_bar)

        # Nhãn ngữ cảnh giếng hiện tại
        self.lbl_context_badge = QLabel("📌 Ngữ cảnh giếng: Chưa có kết quả phân tích")
        self.lbl_context_badge.setWordWrap(True)
        self.lbl_context_badge.setStyleSheet("color: #38bdf8; font-size: 11px; font-weight: 600;")
        root_layout.addWidget(self.lbl_context_badge)

        # 2. Thẻ hướng dẫn dự phòng khi chưa có llama-server.exe / .gguf (Graceful Fallback)
        self.fallback_card = QFrame(container)
        self.fallback_card.setObjectName("gemmaFallbackCard")
        fb_layout = QVBoxLayout(self.fallback_card)
        fb_layout.setContentsMargins(10, 10, 10, 10)
        fb_layout.setSpacing(6)

        lbl_fb_title = QLabel("📦 Trợ lý Gemma 4 (Gói mở rộng tùy chọn ~18 GB) chưa được cài đặt")
        lbl_fb_title.setStyleSheet("font-weight: bold; color: #f59e0b; font-size: 12px;")
        fb_layout.addWidget(lbl_fb_title)

        self.lbl_fallback_body = QLabel()
        self.lbl_fallback_body.setWordWrap(True)
        self.lbl_fallback_body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_fallback_body.setStyleSheet("font-size: 11.5px; line-height: 1.45;")
        fb_layout.addWidget(self.lbl_fallback_body)

        self.btn_recheck_pkg = QPushButton("🔄 Kiểm tra lại thư mục llm_engine/")
        self.btn_recheck_pkg.setObjectName("btn_secondary")
        self.btn_recheck_pkg.clicked.connect(self.refresh_status)
        fb_layout.addWidget(self.btn_recheck_pkg)
        root_layout.addWidget(self.fallback_card)

        # 3. Vùng hiển thị hội thoại dạng bong bóng
        self.scroll_area = QScrollArea(container)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        self.messages_host = QWidget()
        self.messages_layout = QVBoxLayout(self.messages_host)
        self.messages_layout.setContentsMargins(2, 4, 2, 4)
        self.messages_layout.setSpacing(8)
        self.messages_layout.addStretch(1)

        self.scroll_area.setWidget(self.messages_host)
        root_layout.addWidget(self.scroll_area, stretch=1)

        # 4. Thanh 4 nút gợi ý nhanh (Quick Prompt Chips)
        chips_box = QWidget(container)
        chips_layout = QVBoxLayout(chips_box)
        chips_layout.setContentsMargins(0, 0, 0, 0)
        chips_layout.setSpacing(4)

        lbl_chips = QLabel("💡 Câu hỏi gợi ý nhanh:")
        lbl_chips.setStyleSheet("font-size: 11px; color: #94a3b8; font-weight: 600;")
        chips_layout.addWidget(lbl_chips)

        self.quick_prompt_buttons: List[QPushButton] = []
        row1 = QHBoxLayout()
        row1.setSpacing(4)
        row2 = QHBoxLayout()
        row2.setSpacing(4)
        for idx, prompt_txt in enumerate(QUICK_PROMPTS):
            btn_chip = QPushButton(prompt_txt)
            btn_chip.setObjectName("btn_secondary")
            btn_chip.setStyleSheet("font-size: 11px; padding: 4px 8px; text-align: left;")
            btn_chip.clicked.connect(lambda _chk=False, p=prompt_txt: self.send_prompt(p))
            self.quick_prompt_buttons.append(btn_chip)
            if idx < 2:
                row1.addWidget(btn_chip, stretch=1)
            else:
                row2.addWidget(btn_chip, stretch=1)
        chips_layout.addLayout(row1)
        chips_layout.addLayout(row2)
        root_layout.addWidget(chips_box)

        # 5. Công cụ đính kèm đồ thị & New Chat
        tools_row = QHBoxLayout()
        tools_row.setSpacing(6)
        self.btn_attach_plot = QPushButton("📈 Đính kèm đồ thị Log-Log hiện tại")
        self.btn_attach_plot.setCheckable(True)
        self.btn_attach_plot.setChecked(False)
        self.btn_attach_plot.setObjectName("btn_secondary")
        self.btn_attach_plot.setStyleSheet("font-size: 11.5px; padding: 5px 8px;")
        tools_row.addWidget(self.btn_attach_plot, stretch=1)

        self.btn_open_3d_chat = QPushButton("🧊 Mở Mô Hình Vỉa 3D")
        self.btn_open_3d_chat.setObjectName("btn_tb_3d")
        self.btn_open_3d_chat.clicked.connect(lambda: self.request_3d_view_signal.emit({"camera_preset": "iso", "highlight_layer": None}))
        tools_row.addWidget(self.btn_open_3d_chat)

        self.btn_new_chat = QPushButton("🗑️ New Chat")
        self.btn_new_chat.setObjectName("btn_secondary")
        self.btn_new_chat.setStyleSheet("font-size: 11.5px; padding: 5px 8px;")
        self.btn_new_chat.clicked.connect(self.clear_chat_history)
        tools_row.addWidget(self.btn_new_chat)
        root_layout.addLayout(tools_row)

        # 6. Ô nhập đa dòng + Nút Gửi & Stop
        input_row = QHBoxLayout()
        input_row.setSpacing(6)
        self.input_box = ChatInputTextEdit(container)
        self.input_box.setPlaceholderText("Hỏi Gemma 4 26B về giếng hiện tại (Enter gửi, Shift+Enter xuống dòng)...")
        self.input_box.setFixedHeight(64)
        self.input_box.submit_requested.connect(self.on_send_clicked)
        input_row.addWidget(self.input_box, stretch=1)

        btn_col = QVBoxLayout()
        btn_col.setSpacing(4)
        self.btn_send = QPushButton("Gửi")
        self.btn_send.setObjectName("btn_success")
        self.btn_send.clicked.connect(self.on_send_clicked)
        btn_col.addWidget(self.btn_send)

        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setObjectName("btn_warning")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_streaming)
        btn_col.addWidget(self.btn_stop)
        input_row.addLayout(btn_col)
        root_layout.addLayout(input_row)

        self.setWidget(container)
        self._append_welcome_bubble()

    def _append_welcome_bubble(self) -> None:
        if self._bubbles:
            return
        intro = (
            "Xin chào Kỹ sư. Sau khi hệ thống phân tích xong giếng thử vỉa, toàn bộ kết quả "
            "**8 chế độ dòng chảy, Shannon Entropy, thông số vỉa ($kh, k, S, C, r_{\\text{inv}}$)** "
            "và **nhận xét kỹ thuật 5 phần** sẽ tự động được đồng bộ vào trợ lý để bạn trao đổi trực tiếp offline."
        )
        self._add_bubble("assistant", intro)

    def _add_bubble(self, role: str, text: str = "", has_image: bool = False) -> ChatMessageBubble:
        bubble = ChatMessageBubble(role=role, initial_text=text, theme=self.theme, has_image=has_image, parent=self.messages_host)
        insert_idx = max(0, self.messages_layout.count() - 1)
        self.messages_layout.insertWidget(insert_idx, bubble)
        self._bubbles.append(bubble)
        QTimer.singleShot(20, self._scroll_to_bottom)
        return bubble

    def _scroll_to_bottom(self) -> None:
        sb = self.scroll_area.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def apply_theme_colors(self, theme: str) -> None:
        self.theme = theme
        is_dark = str(theme).lower() != "light"
        sb_bg = "#0f172a" if is_dark else "#e2e8f0"
        fb_bg = "#1e293b" if is_dark else "#fefce8"
        fb_border = "#f59e0b"
        fb_text = "#e2e8f0" if is_dark else "#1e293b"
        self.fallback_card.setStyleSheet(
            f"QFrame#gemmaFallbackCard {{ background-color: {fb_bg}; border: 1px dashed {fb_border}; border-radius: 8px; }}"
        )
        self.lbl_fallback_body.setStyleSheet(f"color: {fb_text}; font-size: 11.5px; background: transparent;")
        self.findChild(QFrame, "gemmaStatusBar").setStyleSheet(
            f"QFrame#gemmaStatusBar {{ background-color: {sb_bg}; border: 1px solid #334155; border-radius: 6px; }}"
        )
        for b in self._bubbles:
            b.apply_theme_colors(theme)

    def _update_fallback_card(self) -> None:
        installed = self.server_manager.is_installed()
        self.fallback_card.setVisible(not installed)
        if not installed:
            eng_dir = str(self.server_manager.engine_dir)
            self.lbl_fallback_body.setText(
                f"Để kích hoạt trợ lý hội thoại offline trên RTX 4060 / CPU, hãy sao chép các tệp sau vào thư mục:<br>"
                f"<code>{eng_dir}</code><br>"
                f"• <b>llama-server.exe</b> (llama.cpp CUDA build)<br>"
                f"• <b>gemma-4-26B-A4B-it-*.gguf</b> (~15 GB)<br>"
                f"• <i>mmproj-*.gguf</i> (tùy chọn, dùng để đính kèm ảnh đồ thị Log-Log)"
            )

    def refresh_status(self) -> str:
        """Cập nhật thanh trạng thái dựa trên thực tế thư mục `llm_engine/` và /health."""
        self._update_fallback_card()
        installed = self.server_manager.is_installed()
        ready = self.server_manager.is_ready(timeout=0.35) if (installed or self.server_manager.is_running()) else False
        has_lora = hasattr(self.server_manager, "has_lora_adapter") and self.server_manager.has_lora_adapter()

        if ready:
            self._is_booting = False
            status_text = "Sẵn sàng (Offline • Petroleum Expert)" if has_lora else "Sẵn sàng (Offline)"
            self.lbl_status.setStyleSheet("color: #10b981;")
            self.btn_power.setText("Giải phóng RAM")
            self.btn_power.setEnabled(True)
        elif not installed:
            self._is_booting = False
            status_text = "Trợ lý Gemma 4 (Gói mở rộng tùy chọn ~18 GB) chưa được cài đặt"
            self.lbl_status.setStyleSheet("color: #f59e0b;")
            self.btn_power.setText("Chưa có gói LLM")
            self.btn_power.setEnabled(True)
        elif self._is_booting or self.server_manager.is_running():
            status_text = "Đang nạp Gemma 4 26B..."
            self.lbl_status.setStyleSheet("color: #38bdf8;")
            self.btn_power.setText("Giải phóng RAM")
            self.btn_power.setEnabled(True)
        else:
            status_text = "Chưa nạp model (Đã tích hợp Petroleum LoRA)" if has_lora else "Chưa nạp model"
            self.lbl_status.setStyleSheet("color: #94a3b8;")
            self.btn_power.setText("Bật / Giải phóng RAM")
            self.btn_power.setEnabled(True)

        self.lbl_status.setText(status_text)
        return status_text

    def toggle_server_power(self) -> None:
        """Bật nạp model nếu đang tắt, hoặc tắt giải phóng RAM/VRAM nếu đang chạy."""
        self._update_fallback_card()
        if not self.server_manager.is_installed() and not self.server_manager.is_running():
            self.refresh_status()
            self._add_bubble(
                "assistant",
                f"Chưa tìm thấy `llama-server.exe` và tệp `.gguf` trong `{self.server_manager.engine_dir}`.",
            )
            return

        if self.server_manager.is_running() or self.server_manager.is_ready(timeout=0.35):
            self.stop_streaming()
            self._is_booting = False
            self._pending_prompt = None
            self.server_manager.unload_model()
            self.refresh_status()
        else:
            self.start_engine_async()

    def start_engine_async(self) -> bool:
        """Khởi chạy nền sidecar llama-server mà không chặn giao diện."""
        if not self.server_manager.is_installed():
            self.refresh_status()
            return False
        self._is_booting = True
        self.refresh_status()
        started = self.server_manager.start_async(
            on_ready=lambda: self._signals.ready_signal.emit(),
            on_error=lambda err: self._signals.error_signal.emit(err),
        )
        if not started:
            self._is_booting = False
            self.refresh_status()
        return started

    def _on_server_ready(self) -> None:
        self._is_booting = False
        self.refresh_status()
        if self._pending_prompt:
            pending = self._pending_prompt
            self._pending_prompt = None
            self.send_prompt(pending)

    def _on_server_error(self, err_msg: str) -> None:
        self._is_booting = False
        self._pending_prompt = None
        self.refresh_status()
        self._add_bubble("assistant", f"⚠️ Không thể khởi động Gemma 4 26B:\n```\n{err_msg}\n```")

    def sync_well_context(self, analysis_bundle: Dict[str, Any]) -> None:
        """Đồng bộ toàn bộ kết quả chẩn đoán mới nhất của giếng vào system prompt phiên chat."""
        self.current_bundle = analysis_bundle
        self.current_system_prompt = build_pta_system_prompt(analysis_bundle)
        fname = analysis_bundle.get("file_name", "Giếng mới")
        dom = analysis_bundle.get("dominant_regime", "N/A")
        agr = analysis_bundle.get("agreement_score", 0.0)
        agr_txt = f"{agr:.1f}%" if isinstance(agr, (int, float)) else str(agr)
        self.lbl_context_badge.setText(f"📌 Ngữ cảnh giếng: {fname} | Chủ đạo: {dom} ({agr_txt})")

    def clear_chat_history(self) -> None:
        """Xóa lịch sử hội thoại hiện tại (New Chat), giữ nguyên system_prompt của giếng đang mở."""
        self.stop_streaming()
        self.chat_history.clear()
        for b in self._bubbles:
            self.messages_layout.removeWidget(b)
            b.deleteLater()
        self._bubbles.clear()
        self._append_welcome_bubble()

    def on_send_clicked(self) -> None:
        txt = self.input_box.toPlainText().strip()
        if not txt:
            return
        self.input_box.clear()
        self.send_prompt(txt)

    def send_prompt(self, user_text: str) -> None:
        """Gửi câu hỏi của kỹ sư tới Gemma 4 26B ở chế độ streaming."""
        text = (user_text or "").strip()
        if not text:
            return
        if self._stream_worker is not None and self._stream_worker.isRunning():
            return

        # Phát hiện ý định mở Mô hình Vỉa 3D tương tác (hoạt động kể cả khi chưa cài llm_engine/)
        try:
            from core.pipeline.chat_intent_router import detect_3d_reservoir_intent

            intent_3d = detect_3d_reservoir_intent(text)
        except Exception:
            intent_3d = {"matched": False}

        if intent_3d.get("matched"):
            self.request_3d_view_signal.emit(intent_3d)
            if not self.server_manager.is_ready(timeout=0.25):
                self._add_bubble("user", text)
                cam = intent_3d.get("camera_preset", "iso")
                layer = intent_3d.get("highlight_layer") or "toàn bộ các lớp"
                self._add_bubble(
                    "assistant",
                    f"🧊 Đã mở **Mô Hình Vỉa Địa Chất 3D (On-Demand)** — góc nhìn `{cam}`, lớp ưu tiên `{layer}`.",
                )
                return

        # Kiểm tra server sẵn sàng (/health) trước khi stream
        if not self.server_manager.is_ready(timeout=0.4):
            if not self.server_manager.is_installed():
                self.refresh_status()
                self._add_bubble("user", text)
                self._add_bubble(
                    "assistant",
                    f"Gói offline LLM chưa được cài đặt tại `{self.server_manager.engine_dir}`. "
                    f"Vui lòng chép `llama-server.exe` và file `gemma-4-26B*.gguf` vào thư mục này rồi thử lại.",
                )
                return

            self._pending_prompt = text
            self._add_bubble("assistant", "⏳ Đang khởi chạy Gemma 4 26B offline... Hệ thống sẽ tự động gửi câu hỏi ngay khi sẵn sàng.")
            self.start_engine_async()
            return

        plot_b64: Optional[str] = None
        if self.btn_attach_plot.isChecked() and self.plot_capture_cb is not None:
            try:
                plot_b64 = self.plot_capture_cb()
            except Exception:
                plot_b64 = None

        self._add_bubble("user", text, has_image=bool(plot_b64))
        self.chat_history.append({"role": "user", "content": text})

        self._streaming_bubble = self._add_bubble("assistant", "")
        self.btn_send.setEnabled(False)
        self.btn_stop.setEnabled(True)

        worker = GemmaStreamWorker(
            copilot=self.copilot,
            messages=self.chat_history,
            system_prompt=self.current_system_prompt,
            plot_image_b64=plot_b64,
            parent=self,
        )
        self._stream_worker = worker
        worker.token_received.connect(self._on_token_received)
        worker.finished_reply.connect(self._on_finished_reply)
        worker.error_occurred.connect(self._on_stream_error)
        worker.finished.connect(self._on_worker_cleanup)
        worker.start()

    def _on_token_received(self, token: str) -> None:
        if self._streaming_bubble is not None:
            self._streaming_bubble.append_streaming_text(token)
            self._scroll_to_bottom()

    def _on_finished_reply(self, full_reply: str) -> None:
        if self._streaming_bubble is not None:
            self._streaming_bubble.finalize_markdown(full_reply)
        if full_reply:
            self.chat_history.append({"role": "assistant", "content": full_reply})
        self._streaming_bubble = None
        self.btn_send.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._scroll_to_bottom()

    def _on_stream_error(self, err_msg: str) -> None:
        if self._streaming_bubble is not None:
            self._streaming_bubble.finalize_markdown(f"⚠️ **Lỗi giao tiếp Gemma 4 26B:** `{err_msg}`")
        self._streaming_bubble = None
        self.btn_send.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def _on_worker_cleanup(self) -> None:
        if self._stream_worker is not None:
            self._stream_worker.deleteLater()
            self._stream_worker = None

    def stop_streaming(self) -> None:
        if self._stream_worker is not None and self._stream_worker.isRunning():
            self._stream_worker.request_stop()
            self._stream_worker.wait(1500)
        self.btn_send.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def shutdown(self) -> None:
        """Dừng gọn các luồng streaming trước khi tắt cửa sổ chính."""
        self._pending_prompt = None
        self.stop_streaming()
        self.server_manager.stop()
