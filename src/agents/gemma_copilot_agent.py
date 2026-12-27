"""
Gemma 4 26B A4B Offline Copilot Agent & Sidecar Process Manager.
Quản lý tiến trình con `llama-server.exe` chạy hoàn toàn offline (cách ly VRAM
khỏi pha suy luận mạng nơ-ron 4 tác tử) và cung cấp giao diện hội thoại streaming
tương thích OpenAI SSE (/v1/chat/completions) có hỗ trợ đính kèm đồ thị Log-Log.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

from src.utils.hardware import recommend_gemma26b_offload
from src.utils.paths import get_llm_engine_dir


def _is_windows() -> bool:
    return os.name == "nt" or platform.system() == "Windows"


class GemmaServerManager:
    """
    Quản lý vòng đời tiến trình sidecar `llama-server.exe` (hoặc `llama-server` trên Linux)
    phục vụ suy luận offline mô hình Gemma 4 26B A4B (GGUF).
    """

    DEFAULT_LORA_SCALE: float = 0.38

    def __init__(
        self,
        engine_dir: Optional[Path | str] = None,
        host: str = "127.0.0.1",
        port: int = 8080,
        offload_overrides: Optional[Dict[str, Any]] = None,
    ):
        self.engine_dir: Path = Path(engine_dir) if engine_dir is not None else get_llm_engine_dir()
        self.host: str = host
        self.port: int = int(port)
        self.offload_overrides: Dict[str, Any] = dict(offload_overrides or {})
        self._process: Optional[subprocess.Popen] = None
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._pending_lora_scale: Optional[float] = None
        self.last_error: str = ""

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _candidate_dirs(self, sub_folder: str = "") -> List[Path]:
        dirs = [self.engine_dir]
        if sub_folder:
            dirs.append(self.engine_dir / sub_folder)
        return [d for d in dirs if d.exists() and d.is_dir()]

    def find_server_binary(self) -> Optional[Path]:
        """Tìm tệp thực thi llama-server trong `llm_engine/` hoặc `llm_engine/bin/`."""
        names = ["llama-server.exe", "llama-server"] if _is_windows() else ["llama-server", "llama-server.exe"]
        for d in self._candidate_dirs("bin"):
            for name in names:
                cand = d / name
                if cand.is_file():
                    return cand
        return None

    @staticmethod
    def _is_lora_gguf(path: Path) -> bool:
        """Nhận diện tệp GGUF là LoRA Adapter dựa trên tên tệp hoặc header GGUF (`adapter.type`)."""
        if "lora" in path.name.lower():
            return True
        try:
            with open(path, "rb") as f:
                head = f.read(4096)
            if head.startswith(b"GGUF") and b"adapter.type" in head:
                return True
        except OSError:
            pass
        return False

    def find_model_gguf(self) -> Optional[Path]:
        """Tự động phát hiện tệp mô hình .gguf chính (ưu tiên gemma-4-26B*.gguf, bỏ qua mmproj và LoRA)."""
        env_model = os.environ.get("PTA_LLM_MODEL_PATH", "").strip()
        if env_model:
            cand = Path(env_model)
            if cand.is_file() and not cand.name.lower().startswith("mmproj") and not self._is_lora_gguf(cand):
                return cand

        candidates: List[Path] = []
        for d in self._candidate_dirs("models"):
            for f in sorted(d.glob("*.gguf")):
                if not f.is_file():
                    continue
                if f.name.lower().startswith("mmproj") or self._is_lora_gguf(f):
                    continue
                candidates.append(f)

        if not candidates:
            return None

        def _score(p: Path) -> tuple:
            low = p.name.lower()
            is_exact_26b = low.startswith("gemma-4-26b")
            is_gemma_26b = ("gemma" in low) and ("26b" in low)
            is_gemma = "gemma" in low
            try:
                size = p.stat().st_size
            except OSError:
                size = 0
            return (int(is_exact_26b), int(is_gemma_26b), int(is_gemma), size)

        candidates.sort(key=_score, reverse=True)
        return candidates[0]

    def find_lora_gguf(self) -> Optional[Path]:
        """Tự động phát hiện tệp GGUF LoRA Adapter chuyên ngành (vd: gemma-4-26b-a4b-petroleum-lora.gguf)."""
        env_lora = os.environ.get("PTA_LLM_LORA_PATH", "").strip()
        if env_lora:
            if env_lora.lower() in {"0", "off", "none"}:
                return None
            cand = Path(env_lora)
            if cand.is_file():
                return cand

        candidates: List[Path] = []
        for d in self._candidate_dirs("models"):
            for f in sorted(d.glob("*.gguf")):
                if not f.is_file() or f.name.lower().startswith("mmproj"):
                    continue
                if self._is_lora_gguf(f):
                    candidates.append(f)

        if not candidates:
            return None

        def _lora_score(p: Path) -> tuple:
            low = p.name.lower()
            try:
                size = p.stat().st_size
            except OSError:
                size = 0
            return (int("petroleum" in low), int("gemma" in low), size)

        candidates.sort(key=_lora_score, reverse=True)
        return candidates[0]

    def has_lora_adapter(self) -> bool:
        """Trả về True nếu phát hiện có tệp GGUF LoRA Adapter hợp lệ đi kèm mô hình chính."""
        return self.find_lora_gguf() is not None

    def find_mmproj_gguf(self) -> Optional[Path]:
        """Tìm tệp chiếu đa phương thức mmproj-*.gguf nếu có để hỗ trợ phân tích ảnh đồ thị."""
        for d in self._candidate_dirs("models"):
            for f in sorted(d.glob("*.gguf")):
                if f.is_file() and f.name.lower().startswith("mmproj"):
                    return f
        return None

    def is_installed(self) -> bool:
        """Kiểm tra gói LLM (binary + tệp trọng số .gguf) đã hiện diện đầy đủ hay chưa."""
        return self.find_server_binary() is not None and self.find_model_gguf() is not None

    def supports_vision(self) -> bool:
        """Trả về True nếu có tệp mmproj-*.gguf hỗ trợ đọc ảnh đồ thị Log-Log."""
        return self.find_mmproj_gguf() is not None

    def is_running(self) -> bool:
        """Kiểm tra tiến trình con llama-server đang hoạt động."""
        proc = self._process
        return proc is not None and proc.poll() is None

    def is_ready(self, timeout: float = 1.5) -> bool:
        """Kiểm tra endpoint `/health` của llama-server đã sẵn sàng nhận prompt."""
        url = f"{self.base_url}/health"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                return 200 <= int(status) < 300
        except Exception:
            return False

    def _get_target_lora_scale(self) -> float:
        """Lấy hệ số scale LoRA tối ưu (mặc định 0.38 giúp giữ tri thức dầu khí mà không lặp khuôn)."""
        raw = self.offload_overrides.get(
            "lora_scale",
            os.environ.get("PTA_LLM_LORA_SCALE", self.DEFAULT_LORA_SCALE),
        )
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = self.DEFAULT_LORA_SCALE
        return max(0.05, min(1.50, val))

    def _format_lora_cli_args(self, lora: Path) -> List[str]:
        """Tạo cờ --lora-scaled an toàn với dấu `:` trên đường dẫn Windows."""
        scale = self._get_target_lora_scale()
        try:
            rel_path = os.path.relpath(str(lora), str(self.engine_dir))
        except ValueError:
            rel_path = str(lora)
        if ":" not in rel_path:
            self._pending_lora_scale = None
            return ["--lora-scaled", f"{rel_path}:{scale:.2f}", "--reasoning", "off"]
        self._pending_lora_scale = scale
        return ["--lora", str(lora), "--reasoning", "off"]

    def set_lora_scale(self, scale: float) -> bool:
        """Cập nhật động scale LoRA qua POST /lora-adapters (dùng khi đường dẫn chứa ký tự ổ đĩa)."""
        url = f"{self.base_url}/lora-adapters"
        payload = json.dumps([{"id": 0, "scale": float(scale)}]).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                status = getattr(resp, "status", 200)
                return 200 <= int(status) < 300
        except Exception:
            return False

    def build_launch_command(self) -> List[str]:
        """Xây dựng danh sách tham số khởi chạy tối ưu phần cứng cho llama-server."""
        binary = self.find_server_binary()
        if binary is None:
            raise FileNotFoundError(f"Không tìm thấy llama-server trong {self.engine_dir}")
        model = self.find_model_gguf()
        if model is None:
            raise FileNotFoundError(f"Không tìm thấy tệp mô hình .gguf trong {self.engine_dir}")

        rec = recommend_gemma26b_offload()
        ngl = int(self.offload_overrides.get("ngl", rec["ngl"]))
        n_cpu_moe = int(self.offload_overrides.get("n_cpu_moe", rec["n_cpu_moe"]))
        flash_attn = str(self.offload_overrides.get("flash_attn", rec["flash_attn"]))
        ctk = str(self.offload_overrides.get("cache_type_k", rec["cache_type_k"]))
        ctv = str(self.offload_overrides.get("cache_type_v", rec["cache_type_v"]))
        ctx_size = int(self.offload_overrides.get("ctx_size", rec["ctx_size"]))
        threads = int(self.offload_overrides.get("threads", rec.get("threads", 4)))

        lora = self.find_lora_gguf()
        vram_gb = float(rec.get("vram_total_gb", 0.0) or 0.0)
        if lora is not None and ngl > 0 and 0.0 < vram_gb < 12.0 and n_cpu_moe < 27:
            # Bù thêm khoảng trống VRAM cho ~930 MB trọng số LoRA FP16 trên GPU 8 GB
            n_cpu_moe = 27

        cmd = [
            str(binary),
            "-m", str(model),
            "--host", str(self.host),
            "--port", str(self.port),
            "-ngl", str(ngl),
            "--n-cpu-moe", str(n_cpu_moe),
            "-fa", flash_attn,
            "-ctk", ctk,
            "-ctv", ctv,
            "-c", str(ctx_size),
            "-t", str(threads),
        ]

        mmproj = self.find_mmproj_gguf()
        if mmproj is not None:
            # Gemma 4 cần ubatch-size >= 2048 khi xử lý 1120 visual tokens để tránh tràn batch
            cmd.extend(["--mmproj", str(mmproj), "--ubatch-size", "2048"])

        if lora is not None:
            cmd.extend(self._format_lora_cli_args(lora))

        return cmd

    @staticmethod
    def _release_pytorch_cuda_cache() -> None:
        """Giải phóng bộ nhớ đệm CUDA rảnh của PyTorch trước khi nạp mô hình LLM."""
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _build_cpu_fallback_command(self, base_cmd: List[str]) -> List[str]:
        """Xây dựng lệnh dự phòng CPU/VRAM thấp nếu GPU CUDA 13.5 không khả dụng hoặc tràn VRAM."""
        binary = self.find_server_binary()
        model = self.find_model_gguf()
        if binary is None or model is None:
            return base_cmd
        rec = recommend_gemma26b_offload()
        threads = int(self.offload_overrides.get("threads", rec.get("threads", 4)))
        cmd = [
            str(binary),
            "-m", str(model),
            "--host", str(self.host),
            "--port", str(self.port),
            "-ngl", "0",
            "-fa", "off",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-c", "8192",
            "-t", str(threads),
        ]
        mmproj = self.find_mmproj_gguf()
        if mmproj is not None:
            cmd.extend(["--mmproj", str(mmproj), "--ubatch-size", "2048", "--no-mmproj-offload"])
        lora = self.find_lora_gguf()
        if lora is not None:
            cmd.extend(self._format_lora_cli_args(lora))
        return cmd

    @staticmethod
    def _build_high_offload_gpu_command(base_cmd: List[str]) -> Optional[List[str]]:
        """Tăng mức đẩy MoE lên RAM (--n-cpu-moe 29, -c 8192) trước khi hạ về CPU thuần."""
        updated = list(base_cmd)
        has_gpu = False
        moe_idx = -1
        ctx_idx = -1
        for i in range(len(updated) - 1):
            if updated[i] == "-ngl" and updated[i + 1] != "0":
                has_gpu = True
            elif updated[i] == "--n-cpu-moe":
                moe_idx = i + 1
            elif updated[i] == "-c":
                ctx_idx = i + 1
        if not has_gpu or moe_idx < 0:
            return None
        try:
            cur_moe = int(updated[moe_idx])
        except ValueError:
            return None
        if cur_moe >= 29:
            return None
        updated[moe_idx] = "29"
        if ctx_idx >= 0:
            try:
                if int(updated[ctx_idx]) > 8192:
                    updated[ctx_idx] = "8192"
            except ValueError:
                pass
        return updated

    @staticmethod
    def _should_retry_cpu_fallback(cmd: List[str], err_detail: str) -> bool:
        """Kiểm tra có nên tự hạ bậc sang CPU (-ngl 0 -fa off) sau khi GPU khởi chạy thất bại."""
        has_gpu_offload = False
        for idx, tok in enumerate(cmd[:-1]):
            if tok == "-ngl" and cmd[idx + 1] != "0":
                has_gpu_offload = True
                break
        if not has_gpu_offload:
            return False
        low_err = (err_detail or "").lower()
        gpu_err_markers = (
            "cuda", "cublas", "cudart", "vram", "out of memory",
            "ggml_cuda", "failed to alloc", "driver", "no kernel image",
        )
        return any(m in low_err for m in gpu_err_markers) or (not low_err)

    def start_async(
        self,
        on_ready: Optional[Callable[[], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        poll_timeout_s: float = 300.0,
    ) -> bool:
        """
        Khởi chạy `llama-server` ở chế độ nền (không chặn giao diện PyQt6).
        Ẩn hoàn toàn cửa sổ console trên Windows qua CREATE_NO_WINDOW.
        Hỗ trợ chờ tới 300s cho tệp ~18GB và tự hạ bậc CPU nếu GPU báo lỗi CUDA/OOM.
        """
        with self._lock:
            if self.is_ready(timeout=0.8):
                if on_ready:
                    on_ready()
                return True

            if self.is_running():
                return True

            if not self.is_installed():
                self.last_error = (
                    f"Thiếu llama-server hoặc tệp mô hình .gguf tại thư mục: {self.engine_dir}"
                )
                if on_error:
                    on_error(self.last_error)
                return False

            self._release_pytorch_cuda_cache()
            cmd = self.build_launch_command()
            self._stop_event.clear()
            self.last_error = ""

            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if _is_windows() else 0
            try:
                self._process = subprocess.Popen(
                    cmd,
                    cwd=str(self.engine_dir),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    creationflags=creationflags,
                )
            except Exception as exc:
                self._process = None
                self.last_error = f"Không thể khởi chạy llama-server: {exc}"
                if on_error:
                    on_error(self.last_error)
                return False

            proc_ref = self._process

            def _watch_startup():
                active_cmd = cmd
                active_proc = proc_ref
                tried_high_offload = False
                tried_fallback = False
                deadline = time.monotonic() + float(poll_timeout_s)

                while not self._stop_event.is_set() and time.monotonic() < deadline:
                    if active_proc.poll() is not None:
                        err_detail = ""
                        try:
                            if active_proc.stderr is not None:
                                raw_err = active_proc.stderr.read()
                                if isinstance(raw_err, bytes):
                                    err_detail = raw_err.decode("utf-8", errors="ignore").strip()
                                elif isinstance(raw_err, str):
                                    err_detail = raw_err.strip()
                                active_proc.stderr.close()
                        except Exception:
                            pass

                        next_cmd = None
                        if not self._stop_event.is_set() and self._should_retry_cpu_fallback(active_cmd, err_detail):
                            if not tried_high_offload:
                                tried_high_offload = True
                                hi_cmd = self._build_high_offload_gpu_command(active_cmd)
                                if hi_cmd is not None and hi_cmd != active_cmd:
                                    next_cmd = hi_cmd
                            if next_cmd is None and not tried_fallback:
                                tried_fallback = True
                                next_cmd = self._build_cpu_fallback_command(active_cmd)

                        if next_cmd is not None:
                            try:
                                with self._lock:
                                    if self._stop_event.is_set():
                                        return
                                    active_proc = subprocess.Popen(
                                        next_cmd,
                                        cwd=str(self.engine_dir),
                                        stdout=subprocess.DEVNULL,
                                        stderr=subprocess.PIPE,
                                        creationflags=creationflags,
                                    )
                                    self._process = active_proc
                                active_cmd = next_cmd
                                time.sleep(0.5)
                                continue
                            except Exception:
                                pass

                        self.last_error = err_detail or f"llama-server thoát sớm với mã {active_proc.returncode}"
                        if on_error and not self._stop_event.is_set():
                            on_error(self.last_error)
                        return

                    if self.is_ready(timeout=0.8):
                        if self._pending_lora_scale is not None:
                            self.set_lora_scale(self._pending_lora_scale)
                            self._pending_lora_scale = None
                        if on_ready and not self._stop_event.is_set():
                            on_ready()
                        return

                    time.sleep(0.5)

                if not self._stop_event.is_set():
                    self.last_error = "Quá thời gian chờ llama-server phản hồi /health."
                    if on_error:
                        on_error(self.last_error)

            self._monitor_thread = threading.Thread(target=_watch_startup, daemon=True)
            self._monitor_thread.start()
            return True

    def stop(self) -> None:
        """Dừng sạch tiến trình con llama-server và giải phóng toàn bộ VRAM/RAM."""
        with self._lock:
            self._stop_event.set()
            proc = self._process
            self._process = None
            if proc is None:
                return
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except Exception:
                        proc.kill()
                        try:
                            proc.wait(timeout=2.0)
                        except Exception:
                            pass
            except Exception:
                pass
            finally:
                try:
                    if getattr(proc, "stderr", None) is not None:
                        proc.stderr.close()
                except Exception:
                    pass

    def unload_model(self) -> None:
        """Giải phóng bộ nhớ RAM/VRAM bằng cách tắt sạch tiến trình model hiện tại."""
        self.stop()

    def update_settings(
        self,
        port: Optional[int] = None,
        n_cpu_moe: Optional[int] = None,
        ctx_size: Optional[int] = None,
    ) -> None:
        """Cập nhật cấu hình runtime; nếu server đang chạy với tham số cũ sẽ dừng để nạp lại khi cần."""
        changed = False
        if port is not None and int(port) != self.port:
            self.port = int(port)
            changed = True
        if n_cpu_moe is not None and self.offload_overrides.get("n_cpu_moe") != int(n_cpu_moe):
            self.offload_overrides["n_cpu_moe"] = int(n_cpu_moe)
            changed = True
        if ctx_size is not None and self.offload_overrides.get("ctx_size") != int(ctx_size):
            self.offload_overrides["ctx_size"] = int(ctx_size)
            changed = True
        if changed and self.is_running():
            self.stop()


def _format_ci(val: Any, ci: Any, unit: str = "") -> str:
    unit_s = f" {unit}".rstrip()
    val_s = "N/A" if val is None else str(val)
    if isinstance(ci, (list, tuple)) and len(ci) >= 2:
        return f"{val_s}{unit_s} (95% CI: [{ci[0]} .. {ci[1]}])"
    return f"{val_s}{unit_s}"


def build_pta_system_prompt(analysis_bundle: Dict[str, Any]) -> str:
    """
    Chuyển đổi toàn bộ kết quả phân tích thử vỉa (đa tác tử AI, tham số giải ngược vỉa,
    Khoảng tin cậy 95% CI, Shannon Entropy và nhận xét kỹ thuật) thành system prompt có cấu trúc
    cho Trợ lý Hội thoại Gemma 4 26B A4B.
    """
    bundle = analysis_bundle or {}
    file_name = bundle.get("file_name") or os.path.basename(str(bundle.get("file_path") or "Giếng thử vỉa"))
    test_type = bundle.get("test_type")
    if not test_type:
        low_fn = str(file_name).lower()
        if "falloff" in low_fn:
            test_type = "Injection Falloff"
        elif "dd" in low_fn or "drawdown" in low_fn:
            test_type = "Drawdown"
        else:
            test_type = "PBU (Phục hồi áp suất)"

    dominant = bundle.get("dominant_regime", "N/A")
    detected = bundle.get("detected_regimes") or []
    detected_str = ", ".join(str(r) for r in detected) if detected else str(dominant)
    agreement = bundle.get("agreement_score", 0.0)
    conf_level = bundle.get("conf_level", "N/A")

    weight_info = bundle.get("weight_info") or {}
    consensus_probs = bundle.get("consensus_probs") or {}
    params = bundle.get("physics_parameters") or {}
    cl_info = bundle.get("continual_learning_info") or {}
    comp_info = bundle.get("comp_info") or {}

    prob_lines = []
    for regime, prob in consensus_probs.items():
        try:
            prob_lines.append(f"  - {regime}: {float(prob) * 100.0:.1f}%")
        except (TypeError, ValueError):
            prob_lines.append(f"  - {regime}: {prob}")
    if not prob_lines:
        prob_lines.append("  - Chưa có bảng xác suất chi tiết.")

    entropy_line = (
        f"Shannon Entropy các tác tử: "
        f"ResNet-1D={weight_info.get('entropy_resnet', 'N/A')}, "
        f"Transformer-1D={weight_info.get('entropy_transformer', 'N/A')}, "
        f"Bi-Mamba-1D={weight_info.get('entropy_mamba', 'N/A')}, "
        f"Wavelet-KAN-1D={weight_info.get('entropy_kan', 'N/A')}"
    )
    weights_line = (
        f"Trọng số điều phối Entropy: "
        f"R={weight_info.get('resnet', 'N/A')}, "
        f"T={weight_info.get('transformer', 'N/A')}, "
        f"M={weight_info.get('mamba', 'N/A')}, "
        f"K={weight_info.get('kan', 'N/A')}"
    )

    param_lines = [
        f"  - Độ dẫn thủy lực kh: {_format_ci(params.get('kh'), params.get('kh_ci95'), 'mD.ft')}",
        f"  - Độ thấm hiệu dụng k: {_format_ci(params.get('k'), params.get('k_ci95'), 'mD')}",
        f"  - Hệ số Skin S: {_format_ci(params.get('skin'), params.get('skin_ci95'))}",
        f"  - Tích trữ lòng giếng C: {params.get('wellbore_storage_bbl_psi', 'N/A')} bbl/psi | C_D: {_format_ci(params.get('dimensionless_storage_CD'), params.get('cd_ci95'))}",
        f"  - Bán kính điều tra r_inv: {_format_ci(params.get('radius_of_investigation_ft'), params.get('r_inv_ci95'), 'ft')}",
        f"  - Cự ly đứt gãy / Bán chiều dài nứt nẻ L_f: {params.get('fracture_half_length_ft') or params.get('fault_distance_ft') or 'N/A'} ft",
        f"  - Tỷ số trữ lượng hai độ xốp omega: {params.get('storativity_ratio_omega', 'N/A')} | Giao lưu liên rỗng lambda: {params.get('interporosity_flow_lambda', 'N/A')}",
        f"  - Độ bất định UQ tương đối: ±{params.get('relative_uncertainty_pct', 'N/A')}% | Điểm nhất quán vật lý Score_phys: {cl_info.get('physics_score', 'N/A')}",
    ]

    eng_model = bundle.get("eng_model") or "N/A"
    eng_regimes = bundle.get("eng_regimes") or []
    eng_str = ", ".join(str(r) for r in eng_regimes) if eng_regimes else "N/A"
    jaccard_pct = comp_info.get("jaccard_similarity_pct", "N/A")
    match_code = comp_info.get("status_code", "N/A")

    rev_comm = bundle.get("review_commentary") or {}
    if isinstance(rev_comm, dict) and rev_comm.get("full_commentary_text"):
        review_text = str(rev_comm["full_commentary_text"]).strip()
    else:
        review_text = str(bundle.get("executive_summary") or "Chưa có ghi chú thêm.").strip()
    if len(review_text) > 550:
        review_text = review_text[:550].rstrip() + "..."

    sections = [
        "Bạn là Chuyên gia Cố vấn Kỹ thuật Thử vỉa & Công nghệ Mỏ Dầu khí (PTA FlowRegime Studio).",
        "QUY TẮC BẮT BUỘC KHI TRẢ LỜI:",
        "1. Chỉ trả lời TRỰC TIẾP và ĐÚNG TRỌNG TÂM câu hỏi hiện tại của kỹ sư.",
        "2. Mỗi câu hỏi khác nhau phải phân tích đúng khía cạnh được hỏi; TUYỆT ĐỐI KHÔNG sao chép hay lặp lại câu trả lời trước và không liệt kê lại toàn bộ hồ sơ giếng nếu không được yêu cầu.",
        "3. CHỈ sử dụng thông số có mặt trong mục dữ liệu bên dưới; TUYỆT ĐỐI KHÔNG tự bịa 95% CI, r_inv hay L_f nếu giá trị là N/A hoặc chưa có dữ liệu. Mọi công thức toán học viết theo chuẩn LaTeX ($...$ nội dòng, $$...$$ khối riêng).",
        "",
        "[CÔNG THỨC & QUY TẮC VẬT LÝ THỬ VỈA (US OILFIELD UNITS)]",
        "- Đạo hàm Bourdet theo $\\ln t_e$: $k \\cdot h = \\frac{70.6 \\cdot q \\cdot B \\cdot \\mu}{\\Delta p'_{\\text{IARF}}}$ (hệ số 70.6 = 141.2/2).",
        "- Đường thẳng bán logarit MDH/Horner theo $\\log_{10} t_e$: $m = 2.3026 \\cdot \\Delta p'_{\\text{IARF}}$, $k \\cdot h = \\frac{162.6 \\cdot q \\cdot B \\cdot \\mu}{m}$.",
        "- $S = 1.151 \\left[ \\frac{\\Delta p_{1\\text{hr}}}{m} - \\log_{10}\\left(\\frac{k}{\\phi \\mu c_t r_w^2}\\right) + 3.23 \\right]$, $r_{\\text{inv}} = 0.029 \\sqrt{\\frac{k \\Delta t}{\\phi \\mu c_t}}$, $L_f = 0.01217 \\sqrt{\\frac{k \\Delta t_{\\text{fault}}}{\\phi \\mu c_t}}$.",
        "- Dual Porosity (Warren–Root): dòng trao đổi điển hình từ ma trận sang khe nứt (matrix → fracture) trong drawdown tạo hố lõm chữ V.",
        "- Constant Pressure: độ dốc log-log âm ($m < 0$, $\\Delta p' > 0$ giảm về 0); cần phân biệt rõ với giá trị đạo hàm âm ($\\Delta p' \\le 0$) do nhiễu hoặc tách pha lòng giếng (phase redistribution).",
        "",
        "[DỮ LIỆU GIẾNG ĐANG MỞ]",
        f"- Tên tệp / Giếng: {file_name} | Loại thử vỉa: {test_type}",
        f"- Chế độ chủ đạo: {dominant} | Tập chế độ nhận diện: {detected_str}",
        f"- Đồng thuận 4 tác tử AI: {conf_level} ({agreement:.2f}%)" if isinstance(agreement, (int, float)) else f"- Đồng thuận AI: {conf_level} ({agreement})",
        f"- {weights_line}",
        f"- {entropy_line}",
        "- Xác suất từng chế độ:",
        *prob_lines,
        "- Thông số vỉa giải ngược (95% CI):",
        *param_lines,
        f"- Đối chiếu kỹ sư: {eng_model} ({eng_str}) | Jaccard = {jaccard_pct}% ({match_code})",
        f"- Ghi chú tham khảo ngắn: {review_text}",
    ]

    hier = bundle.get("auto_pta_hierarchy")
    if isinstance(hier, dict) and hier:
        bm = hier.get("best_model") or {}
        hp = hier.get("parameters") or {}
        fq = hier.get("fit_quality") or {}
        wm_info = hier.get("well_model") or {}
        rm_info = hier.get("reservoir_model") or {}
        bd_info = hier.get("boundary_model") or {}
        hier_lines = [
            "",
            "[PHÂN CẤP MÔ HÌNH GIẾNG - VỈA - GIỚI HẠN ĐỊA CHẤT (AUTO-PTA)]",
            f"- Mô hình giếng: {bm.get('well_model', wm_info.get('type', 'N/A'))} (conf={wm_info.get('confidence', 'N/A')})",
            f"- Mô hình vỉa: {bm.get('reservoir_model', rm_info.get('type', 'N/A'))} (conf={rm_info.get('confidence', 'N/A')})",
            f"- Giới hạn địa chất (Biên ngoài): {bm.get('boundary_model', bd_info.get('type', 'N/A'))} (conf={bd_info.get('confidence', 'N/A')})",
            f"- Khớp đường cong: R²={fq.get('r2', 'N/A')} | log-RMSE={fq.get('log_rmse', 'N/A')} | BIC={fq.get('bic', 'N/A')}",
            f"- Hình học biên / nứt nẻ: L1={hp.get('L1_ft', 'N/A')} ft | L2={hp.get('L2_ft', 'N/A')} ft | W={hp.get('channel_width_W_ft', 'N/A')} ft | θ={hp.get('theta_deg', 'N/A')}° | xf={hp.get('xf_ft', 'N/A')} ft | F_CD={hp.get('F_CD', 'N/A')}",
            f"- Trữ lượng ước tính: r_e={hp.get('drainage_radius_re_ft', 'N/A')} ft | A={hp.get('drainage_area_acres', 'N/A')} acres | OOIP={hp.get('estimated_OOIP_stb', 'N/A')} STB | OGIP={hp.get('estimated_OGIP_mscf', 'N/A')} Mscf",
            "- Khi người dùng yêu cầu 'vẽ mô hình 3D' / 'show 3D reservoir', hệ thống sẽ mở trình xem 3D tương tác (từ góc nhìn được yêu cầu).",
        ]
        sections.extend(hier_lines)

    return "\n".join(sections)


class GemmaPTACopilot:
    """
    Agent Hội thoại kỹ thuật PTA sử dụng máy chủ nội bộ llama-server (OpenAI-compatible SSE).
    """

    def __init__(self, server_manager: Optional[GemmaServerManager] = None):
        self.server_manager = server_manager or GemmaServerManager()

    @staticmethod
    def build_pta_system_prompt(analysis_bundle: Dict[str, Any]) -> str:
        return build_pta_system_prompt(analysis_bundle)

    @staticmethod
    def build_openai_messages(
        messages: List[Dict[str, Any]],
        system_prompt: str = "",
        plot_image_b64: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        payload_msgs: List[Dict[str, Any]] = []
        if system_prompt:
            payload_msgs.append({"role": "system", "content": system_prompt})

        last_user_idx = -1
        for i, m in enumerate(messages):
            if m.get("role") == "user":
                last_user_idx = i

        for i, m in enumerate(messages):
            role = m.get("role", "user")
            content = m.get("content", "")
            if plot_image_b64 and i == last_user_idx and isinstance(content, str):
                data_url = (
                    plot_image_b64
                    if plot_image_b64.startswith("data:image/")
                    else f"data:image/png;base64,{plot_image_b64}"
                )
                payload_msgs.append(
                    {
                        "role": role,
                        "content": [
                            {"type": "text", "text": content},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                )
            else:
                payload_msgs.append({"role": role, "content": content})

        return payload_msgs

    def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        plot_image_b64: Optional[str] = None,
        system_prompt: str = "",
        temperature: float = 0.35,
        max_tokens: int = 2048,
        stop_checker: Optional[Callable[[], bool]] = None,
        timeout: float = 180.0,
    ) -> Iterator[str]:
        """
        Gửi hội thoại tới `/v1/chat/completions` ở chế độ streaming SSE và yield từng token chữ.
        """
        url = f"{self.server_manager.base_url}/v1/chat/completions"
        formatted_messages = self.build_openai_messages(
            messages=messages,
            system_prompt=system_prompt,
            plot_image_b64=plot_image_b64,
        )
        body = {
            "model": "gemma-4-26b-a4b",
            "messages": formatted_messages,
            "temperature": float(temperature),
            "top_p": 0.90,
            "repeat_penalty": 1.12,
            "presence_penalty": 0.25,
            "frequency_penalty": 0.20,
            "max_tokens": int(max_tokens),
            "stream": True,
        }
        data_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data_bytes,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )

        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                if stop_checker is not None and stop_checker():
                    break
                if isinstance(raw_line, bytes):
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                else:
                    line = str(raw_line).strip()

                if not line or line.startswith(":"):
                    continue

                if line.startswith("data:"):
                    payload_str = line[5:].strip()
                    if payload_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text_part = delta.get("content")
                    if text_part is None and isinstance(choices[0].get("message"), dict):
                        text_part = choices[0]["message"].get("content")
                    if text_part:
                        yield str(text_part)
                elif line.startswith("{"):
                    # Dự phòng trường hợp server trả JSON không phân mảnh SSE
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if choices and isinstance(choices[0].get("message"), dict):
                        text_part = choices[0]["message"].get("content")
                        if text_part:
                            yield str(text_part)
