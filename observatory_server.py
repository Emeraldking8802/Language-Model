"""
observatory_server.py  -  Neural Observatory Flask + Socket.IO server
Standalone mode: starts without a checkpoint; model is loaded via /api/load_model.
"""
from __future__ import annotations
import types
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict

from flask import Flask, Response, jsonify, render_template, request, send_file
from flask_socketio import SocketIO, emit

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

# Module-level state
_observatory  = None
_phase_mod    = None
_obs_lock     = threading.Lock()

_load_state: Dict[str, Any] = {
    "loading": False, "loaded": False,
    "pct": 0, "step": "", "error": None, "model_info": {},
}


def create_app_standalone(port: int = 5055):
    app = Flask(
        __name__,
        template_folder=str(THIS_DIR / "templates"),
        static_folder=str(THIS_DIR / "static"),
    )
    app.config["SECRET_KEY"] = "neural-observatory-2025"
    socketio = SocketIO(
        app, cors_allowed_origins="*", async_mode="threading",
        ping_timeout=120, max_http_buffer_size=32 * 1024 * 1024,
    )

    def _get_obs():
        with _obs_lock:
            return _observatory

    def _make_model_info(obs) -> Dict[str, Any]:
        cfg = obs.cfg
        try:
            n_params = sum(p.numel() for p in obs.model.parameters())
        except Exception:
            n_params = 0
        blocks = getattr(obs.model, "blocks", None)
        if isinstance(blocks, (types.MethodType, types.FunctionType)):
            blocks = blocks()
        if blocks is None and hasattr(obs.model, "enc"):
            blocks = getattr(obs.model.enc, "layers", None)
        n_layers = len(blocks) if blocks is not None else 0
        return {
            "arch": cfg.get("arch", "unknown"),
            "seq_len": cfg.get("seq_len"),
            "d_model": cfg.get("d_model"),
            "n_heads": cfg.get("n_heads"),
            "n_layers": n_layers,
            "vocab_size": len(obs.itos),
            "device": obs.device,
            "n_params": n_params,
            "model_class": type(obs.model).__name__,
        }

    @app.get("/")
    def index():
        obs = _get_obs()
        cfg_ctx = _make_model_info(obs) if obs else {}
        layer_specs = obs._layer_specs_payload() if obs else []
        return render_template("index.html", cfg_summary=cfg_ctx, layer_specs=layer_specs)

    @app.get("/api/status")
    def api_status():
        return jsonify(_load_state)

    @app.get("/api/health")
    def api_health():
        obs = _get_obs()
        return jsonify({"status": "ok", "loaded": obs is not None, "loading": _load_state["loading"]})

    @app.get("/api/open_file_dialog")
    def api_open_file_dialog():
        type_ = request.args.get("type", "checkpoint")
        FILE_TYPES = {
            "module":     [("Python files", "*.py"), ("All files", "*.*")],
            "checkpoint": [("PyTorch checkpoint", "*.pt *.pth *.ckpt"), ("All files", "*.*")],
            "tokenizer":  [("JSON files", "*.json"), ("All files", "*.*")],
        }
        TITLES = {
            "module":     "Select Phase Module (.py)",
            "checkpoint": "Select Checkpoint (.pt / .pth / .ckpt)",
            "tokenizer":  "Select Tokenizer JSON (optional)",
        }
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.lift()
            try:
                root.attributes("-topmost", True)
            except Exception:
                pass
            path = filedialog.askopenfilename(
                parent=root,
                title=TITLES.get(type_, "Select File"),
                filetypes=FILE_TYPES.get(type_, [("All files", "*.*")]),
            )
            root.destroy()
            return jsonify({"path": path or "", "error": None})
        except Exception as exc:
            return jsonify({"path": "", "error": str(exc), "hint": "Type the file path manually."})

    @app.post("/api/load_model")
    def api_load_model():
        global _observatory, _phase_mod
        if _load_state["loading"]:
            return jsonify({"error": "Already loading"}), 409
        payload = request.get_json(force=True, silent=True) or {}
        module_path     = str(payload.get("module_path", "")).strip()
        checkpoint_path = str(payload.get("checkpoint_path", "")).strip()
        device          = str(payload.get("device", "cpu")).strip()
        tokenizer_json  = payload.get("tokenizer_json") or None
        if not module_path:
            return jsonify({"error": "module_path required"}), 400
        if not checkpoint_path:
            return jsonify({"error": "checkpoint_path required"}), 400
        if not Path(module_path).exists():
            return jsonify({"error": f"Module not found: {module_path}"}), 400
        if not Path(checkpoint_path).exists():
            return jsonify({"error": f"Checkpoint not found: {checkpoint_path}"}), 400

        def _do_load():
            global _observatory, _phase_mod
            _load_state.update({"loading": True, "loaded": False, "pct": 0, "step": "Starting...", "error": None})

            def emit_prog(pct, step):
                _load_state.update({"pct": pct, "step": step})
                try:
                    socketio.emit("load_progress", {"pct": pct, "step": step})
                except Exception:
                    pass

            try:
                from phase6_observatory import build_observatory_from_checkpoint, patch_phase6_training_loop
                emit_prog(5, "Importing phase module...")

                def _build_cb(pct, step):
                    emit_prog(5 + int(pct * 0.85), step)

                obs, mod, _ = build_observatory_from_checkpoint(
                    module_path=module_path,
                    checkpoint_path=checkpoint_path,
                    device=device,
                    tokenizer_json=tokenizer_json,
                    progress_cb=_build_cb,
                )
                emit_prog(93, "Patching training loop...")
                patch_phase6_training_loop(mod, obs, socketio=socketio)
                emit_prog(98, "Finalizing...")
                time.sleep(0.1)
                with _obs_lock:
                    _observatory = obs
                    _phase_mod   = mod
                info = _make_model_info(obs)
                _load_state.update({"loading": False, "loaded": True, "pct": 100, "step": "Ready", "error": None, "model_info": info})
                socketio.emit("load_complete", {"success": True, "model_info": info})
            except Exception as exc:
                import traceback
                err = str(exc)
                print(f"[observatory] load error:\n{traceback.format_exc()}")
                _load_state.update({"loading": False, "loaded": False, "pct": 0, "step": "Failed", "error": err})
                socketio.emit("load_complete", {"success": False, "error": err})

        threading.Thread(target=_do_load, daemon=True).start()
        return jsonify({"status": "loading"})

    @app.get("/api/config")
    def api_config():
        obs = _get_obs()
        if obs is None:
            return jsonify({"error": "No model loaded"}), 503
        try:
            n_params = sum(p.numel() for p in obs.model.parameters())
        except Exception:
            n_params = 0
        return jsonify({"cfg": obs.cfg, "layer_specs": obs._layer_specs_payload(),
                        "device": obs.device, "model_class": type(obs.model).__name__, "n_params": n_params})

    @app.post("/api/observe")
    def api_observe():
        obs = _get_obs()
        if obs is None:
            return jsonify({"error": "No model loaded"}), 503
        payload = request.get_json(force=True, silent=True) or {}
        text = str(payload.get("text", "Hello world"))
        topk = min(int(payload.get("topk", 8)), 20)

        def _cb(overall_pct, step_pct, step_name):
            try:
                socketio.emit("analyze_progress", {"overall_pct": overall_pct, "step_pct": step_pct, "step_name": step_name})
            except Exception:
                pass

        try:
            result = obs.observe_text(text, topk=topk, progress_cb=_cb)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            return jsonify({"error": str(exc)}), 500
        socketio.emit("observation", result)
        return jsonify(result)

    @app.get("/api/latest")
    def api_latest():
        obs = _get_obs()
        if obs is None:
            return jsonify({}), 200
        return jsonify(obs.get_observation_summary() or {})

    @app.get("/api/layer/<int:idx>")
    def api_layer_detail(idx: int):
        obs = _get_obs()
        if obs is None:
            return jsonify({"error": "No model loaded"}), 503
        detail = obs.get_layer_detail(idx)
        if detail is None:
            return jsonify({"error": "No observation or invalid layer"}), 404
        return jsonify(detail)

    @app.get("/api/training_metrics")
    def api_training_metrics():
        obs = _get_obs()
        if obs is None:
            return jsonify({"count": 0, "metrics": []}), 200
        return jsonify(obs.training_store.export())

    @app.get("/api/export/training_metrics.json")
    def api_export_training_metrics():
        obs = _get_obs()
        if obs is None:
            return jsonify({"error": "No model loaded"}), 503
        export_path = THIS_DIR / "training_metrics_export.json"
        obs.export_training_metrics_json(str(export_path))
        return send_file(export_path, mimetype="application/json", as_attachment=True, download_name="training_metrics.json")

    @app.get("/api/export/analysis")
    def api_export_analysis():
        obs = _get_obs()
        if obs is None:
            return jsonify({"error": "No model loaded"}), 503
        fmt = request.args.get("format", "text")
        try:
            text = obs.export_analysis_text()
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500
        if fmt == "json":
            return jsonify({"report": text, "timestamp": time.time()})
        return Response(text, mimetype="text/markdown",
                        headers={"Content-Disposition": "attachment; filename=observatory_analysis.md"})

    # Socket.IO events
    @socketio.on("connect")
    def on_connect():
        obs = _get_obs()
        emit("server_info", {"message": "connected", "loaded": obs is not None, "state": _load_state})
        if obs is not None:
            latest = obs.get_observation_summary()
            if latest is not None:
                emit("observation", latest)

    @socketio.on("observe_text")
    def on_observe_text(data):
        obs = _get_obs()
        if obs is None:
            emit("error", {"message": "No model loaded"})
            return
        data = data or {}
        text = str(data.get("text", "Hello world"))
        topk = min(int(data.get("topk", 8)), 20)

        def _cb(overall_pct, step_pct, step_name):
            try:
                socketio.emit("analyze_progress", {"overall_pct": overall_pct, "step_pct": step_pct, "step_name": step_name})
            except Exception:
                pass

        try:
            result = obs.observe_text(text, topk=topk, progress_cb=_cb)
            socketio.emit("observation", result)
        except Exception as exc:
            emit("error", {"message": str(exc)})

    @socketio.on("request_layer_detail")
    def on_request_layer_detail(data):
        obs = _get_obs()
        if obs is None:
            emit("error", {"message": "No model loaded"})
            return
        data = data or {}
        idx = int(data.get("layer_idx", 0))
        detail = obs.get_layer_detail(idx)
        if detail is not None:
            emit("layer_detail", {"layer_idx": idx, "data": detail})
        else:
            emit("error", {"message": "No observation available"})

    @socketio.on("request_training_metrics")
    def on_request_training_metrics():
        obs = _get_obs()
        if obs is None:
            emit("train_metrics_snapshot", {"count": 0, "metrics": []})
            return
        emit("train_metrics_snapshot", obs.training_store.export())

    @socketio.on("request_analysis_export")
    def on_request_analysis_export():
        obs = _get_obs()
        if obs is None:
            emit("error", {"message": "No model loaded"})
            return
        try:
            text = obs.export_analysis_text()
            emit("analysis_export", {"report": text, "timestamp": time.time()})
        except Exception as exc:
            emit("error", {"message": str(exc)})

    return app, socketio
