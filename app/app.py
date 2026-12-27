"""
Flask Web Dashboard Server cho Phân tích Nhận diện Chế độ Dòng chảy PTA (4-Agent Ensemble).
Đồng bộ với ứng dụng Desktop PyQt6:
- Sử dụng đường dẫn tương đối an toàn qua `src.utils.paths` (không hardcode ổ đĩa dev).
- Khởi tạo đầy đủ 4 mạng AI (`SE-ResNet-1D`, `Transformer-1D`, `Bi-Mamba-1D`, `Wavelet-KAN-1D`)
  cùng `PTACoordinatorAgent` (trọng số động Shannon Entropy + cổng kiểm định vật lý).
- Xuất đầy đủ dữ liệu `raw` vs `processed` và cảnh báo OOD / độ bất định.
"""

import io
import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

from src.agents.coordinator_agent import PTACoordinatorAgent
from src.data.generator import generate_single_sample
from src.data.preprocessor import extract_dual_welltest_curves
from src.utils.hardware import print_hardware_report, inspect_hardware
from src.utils.paths import get_weights_path

app = Flask(__name__, template_folder="templates", static_folder="static")

print_hardware_report()
coordinator = PTACoordinatorAgent(
    resnet_weights=get_weights_path("best_resnet1d.pth"),
    transformer_weights=get_weights_path("best_transformer.pth"),
    mamba_weights=get_weights_path("best_mamba1d.pth"),
    kan_weights=get_weights_path("best_wavelet_kan1d.pth"),
    enable_mamba=True,
    enable_kan=True,
)


def _format_consensus_response(consensus_res, extra=None):
    det = consensus_res.get("agent_details", {})
    payload = {
        "predictions": consensus_res.get("consensus_predictions", {}),
        "consensus_regimes": consensus_res.get("consensus_regimes", []),
        "dominant_regime": consensus_res.get("dominant_regime"),
        "agreement_score": consensus_res.get("agreement_score"),
        "confidence_level": consensus_res.get("confidence_level"),
        "ood_warning": consensus_res.get("ood_warning", False),
        "ood_flag_label": consensus_res.get("ood_flag_label", ""),
        "weights_used": consensus_res.get("weights_used", {}),
        "weight_info": consensus_res.get("weight_info", {}),
        "resnet_predictions": (det.get("resnet_expert") or {}).get("predictions", {}),
        "transformer_predictions": (det.get("transformer_expert") or {}).get("predictions", {}),
        "mamba_predictions": (det.get("mamba_expert") or {}).get("predictions", {}),
        "kan_predictions": (det.get("kan_expert") or {}).get("predictions", {}),
        "physics_parameters": consensus_res.get("physics_parameters", {}),
        "device_used": str(coordinator.resnet_agent.device),
    }
    if extra:
        payload.update(extra)
    return payload


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/hardware_info", methods=["GET"])
def hardware_info():
    info = inspect_hardware()
    info["active_device"] = str(coordinator.resnet_agent.device)
    return jsonify(info)


@app.route("/api/generate_demo", methods=["GET"])
def generate_demo():
    t_D = np.logspace(-3, 5, 128)
    p_D, p_prime, labels, meta = generate_single_sample(t_D)
    consensus_res = coordinator.diagnose_consensus(t_D, p_D)
    return jsonify(
        _format_consensus_response(
            consensus_res,
            extra={
                "t": t_D.tolist(),
                "p": p_D.tolist(),
                "dp": p_prime.tolist(),
                "metadata": {k: float(v) if isinstance(v, (np.floating, float)) else str(v) for k, v in meta.items()},
                "demo_source_type": "ANALYTICAL_DEMO",
            },
        )
    )


@app.route("/api/analyze_csv", methods=["POST"])
def analyze_csv():
    if "file" not in request.files:
        return jsonify({"error": "Khong tim thay file"}), 400

    file = request.files["file"]
    raw_text = file.stream.read().decode("utf-8", errors="ignore")
    df = pd.read_csv(io.StringIO(raw_text))
    dual = extract_dual_welltest_curves(df, L_factor=0.25)
    if dual is None:
        return jsonify({"error": "Du lieu khong du diem hop le (>= 3 diem)."}), 400

    consensus_res = coordinator.diagnose_consensus(
        dual["dt_clean"],
        dual["dp_clean"],
        bourdet_dp=dual["bourdet_processed"],
        reservoir_inputs={
            **dual["deck_inputs"],
            "unit_system": dual["detected_unit_system"],
            "bourdet_raw": dual["bourdet_raw"],
            "has_explicit_deck": dual["has_explicit_deck"],
        },
        nonpositive_deriv_mask=dual["is_nonpositive_deriv"],
        phase_redistribution_detected=dual["phase_redistribution_detected"],
    )
    det_r = consensus_res["agent_details"]["resnet_expert"]
    return jsonify(
        _format_consensus_response(
            consensus_res,
            extra={
                "t": det_r["t_grid"].tolist() if isinstance(det_r["t_grid"], np.ndarray) else det_r["t_grid"],
                "p": det_r["dp_res"].tolist() if isinstance(det_r["dp_res"], np.ndarray) else det_r["dp_res"],
                "dp": det_r["derv_res"].tolist() if isinstance(det_r["derv_res"], np.ndarray) else det_r["derv_res"],
                "t_raw": dual["t_raw"].tolist(),
                "dp_raw": dual["dp_raw"].tolist(),
                "bourdet_raw": dual["bourdet_raw"].tolist(),
                "is_nonpositive_deriv": dual["is_nonpositive_deriv"].tolist(),
                "phase_redistribution_detected": dual["phase_redistribution_detected"],
                "warnings": dual["warnings"],
            },
        )
    )


@app.route("/api/build_3d_scene", methods=["POST"])
def build_3d_scene_api():
    """Strictly on-demand lazy endpoint: imports 3D builder only when user clicks 3D Reservoir View."""
    payload = request.get_json(silent=True) or {}
    from core.modeling3d.reservoir_3d_builder import (
        build_reservoir_3d_scene,
        render_threejs_webgl_html,
    )

    auto_pta = payload.get("auto_pta_json")
    if not auto_pta:
        t_arr = payload.get("t") or []
        p_arr = payload.get("p") or []
        dp_arr = payload.get("dp") or []
        if len(t_arr) >= 6 and len(p_arr) >= 6 and len(dp_arr) >= 6:
            from core.pipeline.auto_pta_identifier import AutoPTAIdentifier

            auto_pta = AutoPTAIdentifier().identify_from_preprocessed(
                t_arr,
                p_arr,
                dp_arr,
                ai_probs=payload.get("predictions"),
                pvt_rock=payload.get("pvt_rock"),
                fast_mode=True,
            )
        else:
            auto_pta = {
                "source_name": "demo_default",
                "best_model": {
                    "well_model": "vertical_radial",
                    "reservoir_model": "homogeneous",
                    "boundary_model": "single_sealing_fault",
                },
                "parameters": {
                    "k_md": 45.0,
                    "kh_md_ft": 2250.0,
                    "skin": 2.0,
                    "Pi_psia": 3500.0,
                    "L1_ft": 260.0,
                    "re_ft": 850.0,
                },
                "pvt_rock_used": {"h_ft": 50.0, "q_bpd": 1000.0, "B_rb_stb": 1.25, "mu_cp": 1.2, "phi": 0.18, "ct_psi_inv": 1.2e-5},
            }

    scene = build_reservoir_3d_scene(auto_pta)
    if payload.get("format") == "html":
        return jsonify({"html": render_threejs_webgl_html(scene), "models": scene["models"]})
    return jsonify({"scene": scene, "html": render_threejs_webgl_html(scene)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
