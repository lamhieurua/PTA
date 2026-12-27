"""
Unit & Integration Tests cho Trợ lý Hội thoại Offline Gemma 4 26B A4B (Post-Analysis Copilot).
Kiểm thử toàn diện hoàn toàn không phụ thuộc file GGUF ~15GB thật (dùng tmp_path + HTTP/SSE mock):
1. Quản lý đường dẫn `get_llm_engine_dir()` ở cả dev mode và frozen PyInstaller mode.
2. Cấu hình khuyến nghị offload `recommend_gemma26b_offload()` cho RTX 4060 8GB + 32GB RAM.
3. Trích xuất `build_pta_system_prompt()` đầy đủ chế độ dòng chảy, Entropy và tham số vỉa 95% CI.
4. `GemmaServerManager`: xử lý an toàn khi thiếu binary/GGUF, tự gắn --mmproj --ubatch-size 2048,
   ẩn console Windows và giải phóng sạch subprocess khi gọi `stop()`.
5. `GemmaPTACopilot.stream_chat()` (text + đính kèm ảnh đồ thị PNG) và tín hiệu `GemmaStreamWorker`.
6. Tích hợp `GemmaChatDock`, `PTAFlowRegimeStudio` (`sync_well_context`, `closeEvent`),
   `PreferencesDialog` và `detect_optional_llm_engine()` trong `setup_wizard.py`.
"""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest
from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QApplication

_app = QApplication.instance() or QApplication(sys.argv)

from src.agents.gemma_copilot_agent import (
    GemmaPTACopilot,
    GemmaServerManager,
    build_pta_system_prompt,
)
from src.installer.setup_wizard import detect_optional_llm_engine
from src.ui.desktop_app import PTAFlowRegimeStudio
from src.ui.gemma_chat_dock import GemmaChatDock, GemmaStreamWorker, QUICK_PROMPTS
from src.ui.preferences_dialog import PreferencesDialog, load_config
from src.utils.hardware import recommend_gemma26b_offload
from src.utils.paths import get_llm_engine_dir


def test_get_llm_engine_dir_dev_and_frozen(monkeypatch, tmp_path):
    # Chế độ phát triển
    monkeypatch.delattr(sys, "frozen", raising=False)
    dev_dir = get_llm_engine_dir()
    assert isinstance(dev_dir, Path)
    assert dev_dir.name == "llm_engine"

    # Chế độ đóng gói .exe: phải trỏ cạnh sys.executable, tuyệt đối không vào sys._MEIPASS
    dist_dir = tmp_path / "dist_app"
    meipass_dir = tmp_path / "_MEI99999"
    dist_dir.mkdir(parents=True, exist_ok=True)
    meipass_dir.mkdir(parents=True, exist_ok=True)
    fake_exe = dist_dir / "PTA_FlowRegime_Studio.exe"
    fake_exe.write_text("", encoding="utf-8")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass_dir), raising=False)

    frozen_dir = get_llm_engine_dir()
    assert frozen_dir == dist_dir / "llm_engine"
    assert str(meipass_dir) not in str(frozen_dir)


def test_recommend_gemma26b_offload_profiles():
    # Cấu hình mục tiêu RTX 4060 8GB VRAM + 32GB RAM
    rec_4060 = recommend_gemma26b_offload({
        "gpu_vram_total_gb": 8.0,
        "ram_total_gb": 32.0,
        "gpu_name": "NVIDIA GeForce RTX 4060",
        "cpu_physical": 8,
    })
    assert rec_4060["ngl"] == 99
    assert rec_4060["n_cpu_moe"] == 21
    assert rec_4060["flash_attn"] == "on"
    assert rec_4060["cache_type_k"] == "q8_0"
    assert rec_4060["cache_type_v"] == "q8_0"
    assert rec_4060["ctx_size"] == 16384
    assert rec_4060["cli_args"] == [
        "-ngl", "99",
        "--n-cpu-moe", "21",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-c", "16384",
    ]

    # Cấu hình VRAM lớn >= 24GB
    rec_high = recommend_gemma26b_offload({
        "gpu_vram_total_gb": 24.0,
        "ram_total_gb": 64.0,
        "gpu_name": "NVIDIA RTX 4090",
        "cpu_physical": 16,
    })
    assert rec_high["n_cpu_moe"] == 0
    assert rec_high["ngl"] == 99

    # Cấu hình chỉ có CPU
    rec_cpu = recommend_gemma26b_offload({
        "gpu_vram_total_gb": 0.0,
        "ram_total_gb": 16.0,
        "gpu_name": "N/A",
        "cpu_physical": 8,
    })
    assert rec_cpu["ngl"] == 0
    assert rec_cpu["flash_attn"] == "off"


def test_build_pta_system_prompt_extracts_all_metrics():
    bundle = {
        "file_name": "volve_well_15_9_pbu.csv",
        "test_type": "PBU (Pressure Buildup)",
        "dominant_regime": "IARF",
        "detected_regimes": ["WBS", "IARF", "Sealing_Fault"],
        "agreement_score": 96.4,
        "conf_level": "HIGH",
        "consensus_probs": {"WBS": 0.91, "IARF": 0.98, "Sealing_Fault": 0.87},
        "weight_info": {
            "resnet": 0.28,
            "transformer": 0.34,
            "mamba": 0.23,
            "kan": 0.15,
            "entropy_resnet": 0.112,
            "entropy_transformer": 0.089,
            "entropy_mamba": 0.141,
            "entropy_kan": 0.175,
        },
        "physics_parameters": {
            "kh": 1450.5,
            "kh_ci95": (1390.0, 1510.0),
            "k": 29.01,
            "k_ci95": (27.8, 30.2),
            "skin": 2.35,
            "skin_ci95": (2.05, 2.65),
            "wellbore_storage_bbl_psi": 0.0185,
            "dimensionless_storage_CD": 1240.0,
            "cd_ci95": (1180.0, 1300.0),
            "radius_of_investigation_ft": 845.2,
            "r_inv_ci95": (810.0, 880.0),
            "fracture_half_length_ft": 185.0,
            "storativity_ratio_omega": 0.14,
            "interporosity_flow_lambda": 2.5e-6,
            "relative_uncertainty_pct": 4.1,
        },
        "continual_learning_info": {"physics_score": 0.97},
        "eng_model": "Homogeneous + Single Sealing Fault",
        "eng_regimes": ["WBS", "IARF", "Sealing_Fault"],
        "comp_info": {"jaccard_similarity_pct": 100.0, "status_code": "FULL"},
        "review_commentary": {
            "full_commentary_text": "Đoạn đường cong Bourdet ổn định tốt ở miền IARF trước khi tăng gấp đôi ở biên đứt gãy."
        },
    }

    prompt = build_pta_system_prompt(bundle)
    assert "volve_well_15_9_pbu.csv" in prompt
    assert "WBS, IARF, Sealing_Fault" in prompt
    assert "ResNet-1D=0.112" in prompt
    assert "Transformer-1D=0.089" in prompt
    assert "Bi-Mamba-1D=0.141" in prompt
    assert "Wavelet-KAN-1D=0.175" in prompt
    assert "1450.5 mD.ft" in prompt
    assert "29.01 mD" in prompt
    assert "2.35" in prompt
    assert "0.0185 bbl/psi" in prompt
    assert "845.2 ft" in prompt
    assert "185.0 ft" in prompt
    assert "0.14" in prompt
    assert "2.5e-06" in prompt
    assert "Đoạn đường cong Bourdet ổn định tốt" in prompt


def test_gemma_server_manager_missing_and_mmproj_and_stop(monkeypatch, tmp_path):
    empty_dir = tmp_path / "empty_llm"
    empty_dir.mkdir()
    mgr_empty = GemmaServerManager(engine_dir=empty_dir, port=18080)
    assert mgr_empty.is_installed() is False
    assert mgr_empty.start_async() is False
    assert "Thiếu llama-server" in mgr_empty.last_error
    mgr_empty.stop()
    mgr_empty.unload_model()

    # Giả lập đầy đủ binary + GGUF + mmproj
    eng_dir = tmp_path / "llm_engine"
    eng_dir.mkdir()
    (eng_dir / "llama-server.exe").write_bytes(b"MZ")
    (eng_dir / "gemma-4-26B-A4B-it-Q4_K_M.gguf").write_bytes(b"GGUF_MODEL")
    (eng_dir / "mmproj-gemma-4-26B-F16.gguf").write_bytes(b"GGUF_MMPROJ")

    mgr = GemmaServerManager(engine_dir=eng_dir, port=18081)
    assert mgr.is_installed() is True
    assert mgr.supports_vision() is True

    cmd = mgr.build_launch_command()
    assert "--mmproj" in cmd
    assert "--ubatch-size" in cmd
    assert "2048" in cmd
    assert "--port" in cmd
    assert "18081" in cmd

    # Kiểm thử start_async & stop với subprocess.Popen mock
    fake_proc = MagicMock()
    fake_proc.poll.side_effect = [None, None, 0]
    fake_proc.stderr = MagicMock()

    popen_calls = []

    def fake_popen(args, **kwargs):
        popen_calls.append((args, kwargs))
        return fake_proc

    monkeypatch.setattr("src.agents.gemma_copilot_agent.subprocess.Popen", fake_popen)
    monkeypatch.setattr(mgr, "is_ready", lambda timeout=1.0: False)

    assert mgr.start_async() is True
    assert len(popen_calls) == 1
    if os.name == "nt":
        assert popen_calls[0][1]["creationflags"] != 0

    mgr.stop()
    fake_proc.terminate.assert_called_once()
    assert mgr._process is None
    assert mgr.is_running() is False


def test_gemma_copilot_stream_chat_and_worker_signals():
    captured_payloads = []

    class _MockSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path == "/v1/chat/completions":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                captured_payloads.append(json.loads(raw))

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    {"choices": [{"delta": {"content": "Chế độ "}}]},
                    {"choices": [{"delta": {"content": "IARF "}}]},
                    {"choices": [{"delta": {"content": "ổn định."}}]},
                ]
                for c in chunks:
                    line = f"data: {json.dumps(c, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                self.send_response(404)
                self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockSSEHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        mgr = GemmaServerManager(port=port)
        assert mgr.is_ready() is True

        copilot = GemmaPTACopilot(mgr)
        img_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        out_tokens = list(
            copilot.stream_chat(
                messages=[{"role": "user", "content": "Phân tích đồ thị giúp tôi"}],
                plot_image_b64=img_b64,
                system_prompt="SYS_PROMPT",
            )
        )
        assert out_tokens == ["Chế độ ", "IARF ", "ổn định."]
        assert captured_payloads[-1]["messages"][0]["role"] == "system"
        last_user = captured_payloads[-1]["messages"][-1]
        assert isinstance(last_user["content"], list)
        assert last_user["content"][1]["type"] == "image_url"
        assert last_user["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")

        # Kiểm thử GemmaStreamWorker phát tín hiệu token_received -> finished_reply
        worker = GemmaStreamWorker(
            copilot=copilot,
            messages=[{"role": "user", "content": "Tóm tắt nhanh"}],
            system_prompt="SYS_PROMPT",
        )
        received = []
        finished = []
        errors = []
        loop = QEventLoop()

        worker.token_received.connect(lambda t: received.append(t))
        worker.finished_reply.connect(lambda full: (finished.append(full), loop.quit()))
        worker.error_occurred.connect(lambda err: (errors.append(err), loop.quit()))
        QTimer.singleShot(4000, loop.quit)
        worker.start()
        loop.exec()
        worker.wait(1500)

        assert errors == []
        assert received == ["Chế độ ", "IARF ", "ổn định."]
        assert finished == ["Chế độ IARF ổn định."]
    finally:
        server.shutdown()
        server.server_close()


def test_gemma_chat_dock_fallback_quick_chips_and_main_window_cleanup(monkeypatch, tmp_path):
    empty_dir = tmp_path / "missing_llm"
    empty_dir.mkdir()
    mgr = GemmaServerManager(engine_dir=empty_dir, port=18089)
    dock = GemmaChatDock(server_manager=mgr, theme="dark")

    assert dock.lbl_status.text() == "Trợ lý Gemma 4 (Gói mở rộng tùy chọn ~18 GB) chưa được cài đặt"
    assert dock.fallback_card.isHidden() is False
    assert [b.text() for b in dock.quick_prompt_buttons] == QUICK_PROMPTS

    dock.sync_well_context({
        "file_name": "well_alpha.csv",
        "dominant_regime": "Dual_Porosity",
        "detected_regimes": ["WBS", "Dual_Porosity", "IARF"],
        "agreement_score": 95.0,
        "conf_level": "HIGH",
        "physics_parameters": {"kh": 900.0, "k": 18.0, "skin": 1.2},
    })
    assert "Dual_Porosity" in dock.current_system_prompt
    assert "900.0 mD.ft" in dock.current_system_prompt
    dock.shutdown()
    dock.close()

    # Kiểm tra PreferencesDialog có các trường Gemma 4 mới
    cfg = load_config()
    assert "gemma_server_port" in cfg
    assert "gemma_n_cpu_moe" in cfg
    assert "gemma_ctx_size" in cfg
    assert "gemma_auto_start_after_analysis" in cfg

    prefs = PreferencesDialog()
    assert prefs.spin_gemma_port.value() >= 1024
    assert prefs.spin_gemma_moe.value() >= 0
    assert prefs.spin_gemma_ctx.value() >= 2048
    prefs.close()

    # Kiểm tra tích hợp trên PTAFlowRegimeStudio và gọi stop() khi đóng cửa sổ
    win = PTAFlowRegimeStudio()
    assert hasattr(win, "gemma_chat_dock")
    assert hasattr(win, "btn_tb_gemma")
    assert win.gemma_chat_dock is not None

    stop_spy = MagicMock()
    monkeypatch.setattr(win.gemma_server_manager, "stop", stop_spy)

    win.on_analysis_finished({
        "file_name": "spe_mock.csv",
        "file_path": "spe_mock.csv",
        "request_id": 0,
        "latency_ms": 40.0,
        "device_used": "cpu",
        "dominant_regime": "IARF",
        "detected_regimes": ["WBS", "IARF"],
        "conf_level": "HIGH",
        "agreement_score": 97.5,
        "weight_info": {"resnet": 0.3, "transformer": 0.3, "mamba": 0.2, "kan": 0.2},
        "consensus_probs": {"WBS": 0.9, "IARF": 0.99},
        "eng_model": "Homogeneous",
        "eng_regimes": ["WBS", "IARF"],
        "eng_notes": "Clean",
        "comp_info": {"jaccard_similarity_pct": 100.0, "status_code": "FULL"},
        "physics_parameters": {"kh": 1200.0, "k": 24.0, "skin": 0.5},
        "continual_learning_info": {"physics_score": 0.98},
        "timeline": {},
        "curve_info": {
            "dt_clean": [0.1, 1.0, 10.0],
            "dp_clean": [10.0, 30.0, 60.0],
            "t_grid": [0.1, 1.0, 10.0],
            "dp_res": [10.0, 30.0, 60.0],
            "derv_res": [10.0, 20.0, 20.0],
        },
        "resnet_probs": {"IARF": 0.99},
        "trans_probs": {"IARF": 0.99},
        "mamba_probs": {"IARF": 0.98},
        "kan_probs": {"IARF": 0.97},
        "review_commentary": {"full_commentary_text": "Kết quả đồng thuận cao."},
    })
    assert "spe_mock.csv" in win.gemma_chat_dock.current_system_prompt
    assert win.capture_current_plot_base64() is not None

    win.toggle_gemma_dock()
    assert win.gemma_chat_dock.isHidden() is False
    win.toggle_gemma_dock()
    assert win.gemma_chat_dock.isHidden() is True

    win.close()
    assert stop_spy.call_count >= 1


def test_setup_wizard_detect_optional_llm_engine(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "src.installer.setup_wizard.__file__",
        str(tmp_path / "src" / "installer" / "setup_wizard.py"),
    )
    res_missing = detect_optional_llm_engine()
    assert res_missing["available"] is False

    eng = tmp_path / "llm_engine"
    eng.mkdir()
    (eng / "llama-server.exe").write_bytes(b"MZ")
    (eng / "gemma-4-26B-Q4_K_M.gguf").write_bytes(b"GGUF")
    res_present = detect_optional_llm_engine()
    assert res_present["available"] is True
    assert res_present["model_name"] == "gemma-4-26B-Q4_K_M.gguf"
    assert res_present["has_lora"] is False
    assert res_present["lora_name"] is None


def test_gemma_lora_adapter_integration_and_setup_wizard(monkeypatch, tmp_path):
    eng = tmp_path / "llm_engine"
    eng.mkdir()
    (eng / "llama-server.exe").write_bytes(b"MZ")
    (eng / "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf").write_bytes(b"GGUF_BASE_MODEL")
    (eng / "gemma-4-26b-a4b-petroleum-lora.gguf").write_bytes(b"GGUF\x03\x00\x00\x00adapter.type=lora")
    (eng / "mmproj-BF16.gguf").write_bytes(b"GGUF_MMPROJ")

    monkeypatch.setattr(
        "src.agents.gemma_copilot_agent.recommend_gemma26b_offload",
        lambda: {
            "ngl": 99,
            "n_cpu_moe": 21,
            "flash_attn": "on",
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "ctx_size": 16384,
            "threads": 6,
            "vram_total_gb": 8.0,
            "ram_total_gb": 32.0,
        },
    )

    mgr = GemmaServerManager(engine_dir=eng, port=18095)
    assert mgr.is_installed() is True
    assert mgr.find_model_gguf().name == "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"
    assert mgr.find_lora_gguf().name == "gemma-4-26b-a4b-petroleum-lora.gguf"
    assert mgr.has_lora_adapter() is True

    cmd = mgr.build_launch_command()
    assert "--lora-scaled" in cmd
    assert cmd[cmd.index("--lora-scaled") + 1] == "gemma-4-26b-a4b-petroleum-lora.gguf:0.38"
    assert "--reasoning" in cmd
    assert cmd[cmd.index("--reasoning") + 1] == "off"
    assert cmd[cmd.index("--n-cpu-moe") + 1] == "27"

    hi_cmd = mgr._build_high_offload_gpu_command(cmd)
    assert hi_cmd is not None
    assert hi_cmd[hi_cmd.index("--n-cpu-moe") + 1] == "29"
    assert hi_cmd[hi_cmd.index("-c") + 1] == "8192"

    cpu_cmd = mgr._build_cpu_fallback_command(cmd)
    assert "--lora-scaled" in cpu_cmd
    assert "--reasoning" in cpu_cmd

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "src.installer.setup_wizard.__file__",
        str(tmp_path / "src" / "installer" / "setup_wizard.py"),
    )
    res_wizard = detect_optional_llm_engine()
    assert res_wizard["available"] is True
    assert res_wizard["model_name"] == "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"
    assert res_wizard["has_lora"] is True
    assert res_wizard["lora_name"] == "gemma-4-26b-a4b-petroleum-lora.gguf"
    assert "gemma-4-26b-a4b-petroleum-lora.gguf" in res_wizard["status_label"]


def test_math_markdown_renderer_formulas_and_bubble_html():
    from src.ui.gemma_chat_dock import ChatMessageBubble
    from src.ui.math_markdown_renderer import render_markdown_with_math

    sample_md = (
        "### Phân tích Động học\n"
        "Vì $r_{\\text{inv}} = 845.2 \\text{ ft}$ lớn hơn $L_f = 185.0 \\text{ ft}$ nên "
        "$k \\cdot h = 1450.5$ mD.ft và chi phí khoảng $75 USD/bbl.\n\n"
        "$$k = \\frac{70.6 \\cdot q \\cdot B \\cdot \\mu}{h \\cdot \\Delta p'_{\\text{IARF}}}$$"
    )

    for theme in ("dark", "light"):
        html_out = render_markdown_with_math(sample_md, theme=theme)
        assert "\\frac" not in html_out
        assert "\\cdot" not in html_out
        assert "\\text{" not in html_out
        assert "$$" not in html_out
        assert "Cambria Math" in html_out
        # Đảm bảo hai biến có dấu `_` trong cùng câu không gây <i>...</i> chéo qua đoạn văn tiếng Việt
        assert "<i>" not in html_out or "845.2" not in html_out.split("<i>")[1].split("</i>")[0]
        assert "$75 USD/bbl" in html_out
        assert ("data:image/png;base64," in html_out) or ("<table" in html_out)

    bubble = ChatMessageBubble(role="assistant", initial_text=sample_md, theme="dark")
    doc_html = bubble.browser.toHtml()
    assert "\\frac" not in doc_html
    assert "\\text{" not in doc_html
    assert bubble.browser.height() >= 60
    bubble.apply_theme_colors("light")
    assert "#0f172a" in bubble.browser.toHtml() or "#0369a1" in bubble.browser.toHtml()
    bubble.close()


def test_stream_chat_includes_anti_repetition_penalties():
    captured = []

    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            captured.append(json.loads(self.rfile.read(length).decode("utf-8")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        mgr = GemmaServerManager(port=srv.server_address[1])
        copilot = GemmaPTACopilot(mgr)
        sys_prompt = build_pta_system_prompt({"file_name": "well_x.csv", "dominant_regime": "IARF"})
        assert "TUYỆT ĐỐI KHÔNG sao chép hay lặp lại" in sys_prompt
        out = "".join(copilot.stream_chat(messages=[{"role": "user", "content": "Hỏi test"}], system_prompt=sys_prompt))
        assert out == "OK"
        body = captured[-1]
        assert body["repeat_penalty"] >= 1.1
        assert body["presence_penalty"] >= 0.2
        assert body["frequency_penalty"] >= 0.15
        assert body["top_p"] == 0.90
        assert body["temperature"] == 0.35
    finally:
        srv.shutdown()
        srv.server_close()
