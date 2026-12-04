from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


DOTNET_UNIX_EPOCH_TICKS = 621355968000000000


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _percentiles(values) -> dict[str, float | None]:
    values = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not values:
        return {"mean": None, "p50": None, "p95": None}
    return {
        "mean": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
    }


def summarize_run(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run = _json(run_dir / "run.json")
    metrics = _json(run_dir / "metrics.json")
    pipeline = run.get("pipeline") or metrics.get("pipeline") or "mesh"
    if pipeline == "mesh":
        summary = metrics.get("summary", {})
        qoe = _json(run_dir / "qoe_summary.json")
        return {
            "broadcast_id": run.get("broadcastId", run_dir.name),
            "pipeline": "mesh",
            "delivered_bitrate_mbps": summary.get("averageBitrateMbps", summary.get("deliveredBitrateMbps")),
            "latency_ms": summary.get("latencyMs"),
            "server_processing_ms": summary.get("serverProcessingMs"),
            "client_processing_ms": summary.get("clientProcessingMs"),
            "achieved_source_fps": summary.get("sourceFps", 30),
            "achieved_render_fps": summary.get("renderFps"),
            "startup_delay_ms": summary.get("startupDelayMs"),
            "freeze_ratio": summary.get("freezeRatio"),
            "freeze_duration_seconds": summary.get("totalStallDuration", 0) / 1000.0,
            "psnr": qoe.get("mean_psnr", summary.get("psnr")),
            "ssim": qoe.get("mean_ssim", summary.get("ssim")),
        }

    server = _jsonl(run_dir / "server_frames.jsonl")
    client = _jsonl(run_dir / "baseline_frames.jsonl")
    presented = [value for value in client if not value.get("repeated")]
    repeated = [value for value in client if value.get("repeated")]
    duration = 0.0
    if len(server) >= 2:
        # achieved_source_fps is cumulative and is the most robust duration
        # measure when encoding is slower than the requested rate.
        final_fps = float(server[-1].get("achieved_source_fps", 0))
        duration = len(server) / final_fps if final_fps > 0 else 0
    total_bytes = sum(int(value.get("payload_bytes", 0)) for value in server)
    latency_ms = []
    for value in presented:
        source_ns = value.get("sourceTimestampNs")
        ticks = value.get("presentedUtcTicks")
        if source_ns is not None and ticks is not None:
            presented_ns = (int(ticks) - DOTNET_UNIX_EPOCH_TICKS) * 100
            latency_ms.append((presented_ns - int(source_ns)) / 1_000_000.0)
    qoe = _json(run_dir / "baseline_qoe_summary.json")
    result_summary = metrics.get("summary", {})
    total_presentations = len(presented) + len(repeated)
    return {
        "broadcast_id": run.get("broadcastId", run_dir.name),
        "pipeline": pipeline,
        "mode": pipeline,
        "dataset_manifest": run.get("datasetManifest"),
        "calibration_hash": run.get("baseline", {}).get("calibrationHash"),
        "delivered_bitrate_mbps": total_bytes * 8 / duration / 1e6 if duration > 0 else None,
        "latency_ms": _percentiles(latency_ms),
        "server_processing_ms": {
            "rgbd": _percentiles(value.get("rgbd_preparation_ns", 0) / 1e6 for value in server),
            "motion_residual": _percentiles(value.get("motion_extraction_and_residual_ns", 0) / 1e6 for value in server),
            "draco": _percentiles(value.get("draco_encoding_ns", 0) / 1e6 for value in server),
            "serialization": _percentiles(value.get("serialization_ns", 0) / 1e6 for value in server),
            "send": _percentiles(value.get("send_ns", 0) / 1e6 for value in server),
        },
        "client_processing_ms": {
            "receive": _percentiles(value.get("receiveTicks", 0) / 10_000 for value in presented),
            "protocol": _percentiles(value.get("protocolTicks", 0) / 10_000 for value in presented),
            "decode_update": _percentiles(value.get("decodeUpdateTicks", 0) / 10_000 for value in presented),
            "gpu_upload": _percentiles(value.get("gpuUploadTicks", 0) / 10_000 for value in presented),
        },
        "achieved_source_fps": server[-1].get("achieved_source_fps") if server else None,
        "achieved_render_fps": result_summary.get("achievedRenderFps"),
        "startup_delay_ms": result_summary.get("startupDelayMs"),
        "freeze_ratio": len(repeated) / total_presentations if total_presentations else None,
        "freeze_duration_seconds": result_summary.get("freezeDurationSeconds"),
        "psnr": qoe.get("mean_psnr"),
        "ssim": qoe.get("mean_ssim"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create comparable mesh/MetaStream/DeltaStream run summaries")
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = [summarize_run(path) for path in args.run_dirs]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
