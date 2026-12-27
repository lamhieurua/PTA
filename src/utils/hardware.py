"""
Module Tự động Kiểm tra, Dò quét & Tối ưu hóa Linh kiện Cấu hình Máy (Hardware Profiler & Adaptive Acceleration Engine).
Tự động phát hiện GPU (NVIDIA CUDA + Tensor Cores, AMD/Intel DirectML, Apple Silicon MPS) và CPU đa nhân
để kích hoạt linh kiện mạnh mẽ nhất trên máy đích với hồ sơ hiệu năng tối ưu (Execution Profile).
Hỗ trợ chạy độc lập an toàn ngay cả trên máy mới hoàn toàn chưa cài đặt PyTorch.
"""

import os
import sys
import time
import platform
import subprocess

try:
    import psutil
except ImportError:
    psutil = None

try:
    import torch
except ImportError:
    torch = None


def _detect_gpu_without_torch() -> str:
    """Dò tìm tên GPU độc lập không cần thư viện PyTorch (dành cho bộ cài đặt Setup.exe nhẹ)."""
    if platform.system() == 'Windows':
        try:
            cmd = ["powershell", "-NoProfile", "-Command", 
                   "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
            if res.returncode == 0 and res.stdout.strip():
                lines = [l.strip() for l in res.stdout.strip().splitlines() if l.strip()]
                for l in lines:
                    if any(k in l.upper() for k in ['NVIDIA', 'GEFORCE', 'RTX', 'GTX', 'RADEON', 'QUADRO']):
                        return l
                return lines[0]
        except Exception:
            pass
        try:
            res = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=2)
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip().splitlines()[0]
        except Exception:
            pass
    return "N/A"


def _has_usable_cuda_device() -> bool:
    """Trả về True chỉ khi PyTorch thấy CUDA, device_count() > 0 và truy vấn được device 0."""
    if torch is None:
        return False
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
            return False
        _ = torch.cuda.get_device_properties(0)
        return True
    except Exception:
        return False


def inspect_hardware():
    """
    Kiểm tra toàn diện linh kiện phần cứng máy tính:
    CPU, RAM, GPU NVIDIA CUDA, DirectML, MPS, VRAM còn trống và tập lệnh vector.
    Chạy an toàn độc lập ngay cả khi chưa cài đặt PyTorch.
    """
    total_ram_gb = 8.0
    available_ram_gb = 4.0
    if psutil is not None:
        try:
            mem = psutil.virtual_memory()
            total_ram_gb = round(mem.total / (1024**3), 2)
            available_ram_gb = round(mem.available / (1024**3), 2)
        except Exception:
            pass
    
    cpu_phys = os.cpu_count() or 1
    if psutil is not None and hasattr(psutil, 'cpu_count'):
        try:
            cpu_phys = psutil.cpu_count(logical=False) or cpu_phys
        except Exception:
            pass

    has_cuda = _has_usable_cuda_device()
    has_mps = (torch is not None and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())
    
    info = {
        'os': f"{platform.system()} {platform.release()} ({platform.machine()})",
        'platform': platform.system(),
        'cpu_name': platform.processor() or "Multi-Core Processor",
        'cpu_logical': os.cpu_count() or 1,
        'cpu_physical': cpu_phys,
        'ram_total_gb': total_ram_gb,
        'ram_available_gb': available_ram_gb,
        'has_cuda': has_cuda,
        'has_mps': has_mps,
        'has_directml': False,
        'gpu_name': 'N/A',
        'gpu_vram_total_gb': 0.0,
        'gpu_vram_free_gb': 0.0,
        'tensor_cores_supported': False,
        'optimal_device': 'cpu',
        'optimal_precision': 'fp32',
        'optimal_batch_size': 16,
        'profile_name': 'CPU Multi-Core Standard'
    }
    
    # 1. Kiểm tra NVIDIA CUDA khi có PyTorch
    if info['has_cuda']:
        try:
            info['gpu_name'] = torch.cuda.get_device_name(0)
            vram_bytes = torch.cuda.get_device_properties(0).total_memory
            info['gpu_vram_total_gb'] = round(vram_bytes / (1024**3), 2)

            try:
                free_bytes, _ = torch.cuda.mem_get_info(0)
                info['gpu_vram_free_gb'] = round(free_bytes / (1024**3), 2)
            except Exception:
                info['gpu_vram_free_gb'] = info['gpu_vram_total_gb']

            info['optimal_device'] = 'cuda:0'
            info['optimal_precision'] = 'fp16'

            major, minor = torch.cuda.get_device_capability(0)
            if major >= 7:
                info['tensor_cores_supported'] = True
                info['profile_name'] = f"Ultra GPU Acceleration (NVIDIA {info['gpu_name']} - TF32 Tensor Cores)"
            else:
                info['profile_name'] = f"Standard GPU Acceleration (NVIDIA {info['gpu_name']})"

            if info['gpu_vram_total_gb'] >= 6.0:
                info['optimal_batch_size'] = 32
            elif info['gpu_vram_total_gb'] >= 3.0:
                info['optimal_batch_size'] = 16
            else:
                info['optimal_batch_size'] = 8
        except Exception:
            info['has_cuda'] = False
            info['optimal_device'] = 'cpu'
            info['optimal_precision'] = 'fp32'
            
    # 2. Kiểm tra AMD / Intel DirectML (trên Windows)
    elif platform.system() == 'Windows':
        detected_gpu = _detect_gpu_without_torch()
        if detected_gpu != "N/A":
            info['gpu_name'] = detected_gpu
            if any(k in detected_gpu.upper() for k in ['NVIDIA', 'RTX', 'GTX']):
                info['profile_name'] = f"NVIDIA Hardware Detected ({detected_gpu})"
            else:
                info['profile_name'] = f"Standard Display Adapter ({detected_gpu})"
        try:
            import torch_directml
            if torch_directml.is_available():
                info['has_directml'] = True
                info['optimal_device'] = 'privateuseone:0'
                info['gpu_name'] = 'DirectML Accelerated GPU'
                info['profile_name'] = 'DirectML Hardware Acceleration (AMD/Intel GPU)'
                info['optimal_batch_size'] = 16
        except ImportError:
            pass
            
    # 3. Kiểm tra Apple Silicon MPS (trên macOS)
    elif info['has_mps']:
        info['optimal_device'] = 'mps'
        info['gpu_name'] = 'Apple Silicon Neural Engine (MPS)'
        info['profile_name'] = 'Apple Silicon Metal Performance Shaders'
        info['optimal_batch_size'] = 16
        
    # 4. Fallback CPU Đa Nhân Tối Ưu
    if info['optimal_device'] == 'cpu':
        phys = info['cpu_physical']
        if phys >= 8:
            info['profile_name'] = f"High-Performance Multi-Core CPU ({phys} Cores - OpenMP/AVX)"
            info['optimal_batch_size'] = 16
        elif phys >= 4:
            info['profile_name'] = f"Standard Multi-Core CPU ({phys} Cores)"
            info['optimal_batch_size'] = 8
        else:
            info['profile_name'] = f"Entry-Level CPU ({phys} Cores - Safe Memory Mode)"
            info['optimal_batch_size'] = 4
            
    return info


def _detect_vram_gb_via_nvidia_smi() -> float:
    """Thử truy vấn tổng dung lượng VRAM (GB) qua nvidia-smi khi PyTorch chưa được nạp."""
    try:
        kwargs = {"capture_output": True, "text": True, "timeout": 2}
        if platform.system() == 'Windows':
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            **kwargs
        )
        if res.returncode == 0 and res.stdout.strip():
            first_line = res.stdout.strip().splitlines()[0].strip()
            mb = float(first_line)
            return round(mb / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def recommend_gemma26b_offload(hw_info: dict | None = None) -> dict:
    """
    Đề xuất tham số offload tối ưu cho Gemma 4 26B A4B (GGUF) trên llama-server
    dựa trên dung lượng VRAM GPU và RAM hệ thống hiện có.
    Mặc định cấu hình mục tiêu RTX 4060 (8GB VRAM + 32GB RAM):
    -ngl 99 --n-cpu-moe 21 -fa on -ctk q8_0 -ctv q8_0 -c 16384.
    """
    info = dict(hw_info) if isinstance(hw_info, dict) else inspect_hardware()
    vram_gb = float(info.get('gpu_vram_total_gb', 0.0) or 0.0)
    ram_gb = float(info.get('ram_total_gb', 8.0) or 8.0)
    gpu_name = str(info.get('gpu_name', '') or '')

    if vram_gb <= 0.0 and 'NVIDIA' in gpu_name.upper() and platform.system() == 'Windows':
        vram_gb = _detect_vram_gb_via_nvidia_smi()

    cpu_phys = int(info.get('cpu_physical', os.cpu_count() or 4) or 4)
    threads = max(2, min(cpu_phys, 16))

    if vram_gb >= 20.0:
        ngl, n_cpu_moe, flash_attn, ctx_size = 99, 0, "on", 16384
    elif vram_gb >= 11.5:
        ngl, n_cpu_moe, flash_attn, ctx_size = 99, 12, "on", 16384
    elif vram_gb >= 7.0 and ram_gb >= 24.0:
        ngl, n_cpu_moe, flash_attn, ctx_size = 99, 21, "on", 16384
    elif vram_gb >= 3.5:
        ngl, n_cpu_moe, flash_attn, ctx_size = 99, 28, "on", 8192
    else:
        ngl, n_cpu_moe, flash_attn, ctx_size = 0, 0, "off", 8192

    cache_type_k = "q8_0"
    cache_type_v = "q8_0"
    cli_args = [
        "-ngl", str(ngl),
        "--n-cpu-moe", str(n_cpu_moe),
        "-fa", flash_attn,
        "-ctk", cache_type_k,
        "-ctv", cache_type_v,
        "-c", str(ctx_size),
    ]
    return {
        "ngl": ngl,
        "n_cpu_moe": n_cpu_moe,
        "flash_attn": flash_attn,
        "cache_type_k": cache_type_k,
        "cache_type_v": cache_type_v,
        "ctx_size": ctx_size,
        "threads": threads,
        "vram_total_gb": round(vram_gb, 2),
        "ram_total_gb": round(ram_gb, 2),
        "cli_args": cli_args,
    }


def get_optimal_device():
    """
    Trả về PyTorch torch.device của linh kiện mạnh nhất được phát hiện trên máy.
    """
    if torch is None:
        return "cpu"
    if _has_usable_cuda_device():
        return torch.device('cuda:0')
    try:
        import torch_directml
        if torch_directml.is_available():
            return torch_directml.device()
    except ImportError:
        pass
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def configure_hardware_performance():
    """
    Tự động áp dụng các thiết lập tối ưu hóa phần cứng sâu:
    - Kích hoạt Tensor Cores (TF32) và cuDNN benchmark cho NVIDIA GPU.
    - Cấu hình số luồng tính toán song song theo nhân vật lý cho CPU.
    """
    info = inspect_hardware()
    if torch is None:
        return "cpu"
    num_threads = max(1, info['cpu_physical'])
    try:
        torch.set_num_threads(num_threads)
    except Exception:
        pass
    if info['has_cuda']:
        try:
            torch.backends.cudnn.benchmark = True
            if hasattr(torch, 'set_float32_matmul_precision'):
                torch.set_float32_matmul_precision('high')
        except Exception:
            pass
    return get_optimal_device()


def benchmark_hardware(size=2048, iterations=10):
    """
    Thực hiện bài kiểm tra tính toán ma trận thực tế (Mini-Benchmark)
    để định lượng tốc độ và thời gian xử lý (ms) của linh kiện được chọn.
    """
    if torch is None:
        return {
            'device_used': 'cpu',
            'device_name': platform.processor() or 'CPU',
            'matrix_size': f"{size}x{size}",
            'avg_latency_ms': 0.0,
            'throughput_tflops': 0.0,
            'is_gpu': False
        }
    device = get_optimal_device()
    configure_hardware_performance()
    
    A = torch.randn(size, size, device=device)
    B = torch.randn(size, size, device=device)
    
    _ = torch.matmul(A, B)
    if hasattr(device, 'type') and device.type == 'cuda':
        torch.cuda.synchronize()
        
    start_time = time.time()
    for _ in range(iterations):
        C = torch.matmul(A, B)
    if hasattr(device, 'type') and device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = (time.time() - start_time) / iterations
    
    flops = 2.0 * (size ** 3)
    tflops = (flops / elapsed) / 1e12
    
    return {
        'device_used': str(device),
        'device_name': torch.cuda.get_device_name(0) if (hasattr(device, 'type') and device.type == 'cuda' and _has_usable_cuda_device()) else platform.processor(),
        'matrix_size': f"{size}x{size}",
        'avg_latency_ms': round(elapsed * 1000.0, 2),
        'throughput_tflops': round(tflops, 3),
        'is_gpu': hasattr(device, 'type') and (device.type in ['cuda', 'privateuseone', 'mps'])
    }


def print_hardware_report():
    """In báo cáo chi tiết về tình trạng linh kiện và cấu hình kích hoạt."""
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
            
    info = inspect_hardware()
    bench = benchmark_hardware(size=1024, iterations=5)
    
    print("\n" + "="*70)
    print(" 🚀 BÁO CÁO DÒ QUÉT & TỰ TỐI ƯU HÓA LINH KIỆN MÁY TÍNH (ADAPTIVE ENGINE)")
    print("="*70)
    print(f" * Hệ điều hành:          {info['os']}")
    print(f" * CPU (Nhân thực/Luồng): {info['cpu_physical']} nhân vật lý / {info['cpu_logical']} luồng xử lý")
    print(f" * Bộ nhớ RAM:            {info['ram_available_gb']} GB khả dụng / {info['ram_total_gb']} GB tổng")
    print(f" * GPU phát hiện:         {info['gpu_name']}")
    if info['has_cuda']:
        print(f" * Dung lượng VRAM:       {info['gpu_vram_free_gb']} GB trống / {info['gpu_vram_total_gb']} GB tổng VRAM")
        print(f" * Tensor Cores:          {'Hỗ trợ (TF32 High Precision kích hoạt)' if info['tensor_cores_supported'] else 'Không'}")
    print(f" * HỒ SƠ TÍNH TOÁN CHỌN:  [{info['profile_name']}]")
    print(f" * THIẾT BỊ MẠNH NHẤT:    [{str(info['optimal_device']).upper()}]")
    print(f" * Tốc độ Benchmark:      {bench['avg_latency_ms']} ms/phép tính ({bench['throughput_tflops']} TFLOPS)")
    print("="*70 + "\n")
    return info


def _detect_vram_gb_via_nvidia_smi() -> float:
    """Thử truy vấn tổng dung lượng VRAM (GB) qua nvidia-smi khi PyTorch chưa được nạp."""
    try:
        kwargs = {"capture_output": True, "text": True, "timeout": 2}
        if platform.system() == 'Windows':
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            **kwargs
        )
        if res.returncode == 0 and res.stdout.strip():
            first_line = res.stdout.strip().splitlines()[0].strip()
            mb = float(first_line)
            return round(mb / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def recommend_gemma26b_offload(hw_info: dict | None = None) -> dict:
    """
    Đề xuất tham số offload tối ưu cho Gemma 4 26B A4B (GGUF) trên llama-server
    dựa trên dung lượng VRAM GPU và RAM hệ thống hiện có.
    Mặc định cấu hình mục tiêu RTX 4060 (8GB VRAM + 32GB RAM):
    -ngl 99 --n-cpu-moe 21 -fa on -ctk q8_0 -ctv q8_0 -c 16384.
    """
    info = dict(hw_info) if isinstance(hw_info, dict) else inspect_hardware()
    vram_gb = float(info.get('gpu_vram_total_gb', 0.0) or 0.0)
    ram_gb = float(info.get('ram_total_gb', 8.0) or 8.0)
    gpu_name = str(info.get('gpu_name', '') or '')

    if vram_gb <= 0.0 and 'NVIDIA' in gpu_name.upper() and platform.system() == 'Windows':
        vram_gb = _detect_vram_gb_via_nvidia_smi()

    cpu_phys = int(info.get('cpu_physical', os.cpu_count() or 4) or 4)
    threads = max(2, min(cpu_phys, 16))

    if vram_gb >= 20.0:
        ngl, n_cpu_moe, flash_attn, ctx_size = 99, 0, "on", 16384
    elif vram_gb >= 11.5:
        ngl, n_cpu_moe, flash_attn, ctx_size = 99, 12, "on", 16384
    elif vram_gb >= 7.0 and ram_gb >= 24.0:
        ngl, n_cpu_moe, flash_attn, ctx_size = 99, 21, "on", 16384
    elif vram_gb >= 3.5:
        ngl, n_cpu_moe, flash_attn, ctx_size = 99, 28, "on", 8192
    else:
        ngl, n_cpu_moe, flash_attn, ctx_size = 0, 0, "off", 8192

    cache_type_k = "q8_0"
    cache_type_v = "q8_0"
    cli_args = [
        "-ngl", str(ngl),
        "--n-cpu-moe", str(n_cpu_moe),
        "-fa", flash_attn,
        "-ctk", cache_type_k,
        "-ctv", cache_type_v,
        "-c", str(ctx_size),
    ]
    return {
        "ngl": ngl,
        "n_cpu_moe": n_cpu_moe,
        "flash_attn": flash_attn,
        "cache_type_k": cache_type_k,
        "cache_type_v": cache_type_v,
        "ctx_size": ctx_size,
        "threads": threads,
        "vram_total_gb": round(vram_gb, 2),
        "ram_total_gb": round(ram_gb, 2),
        "cli_args": cli_args,
    }
