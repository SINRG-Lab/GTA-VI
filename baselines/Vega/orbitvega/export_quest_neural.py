"""Export the original Vega GOV decoder to a Unity/Quest binary format.

Unlike :mod:`export_quest`, this does not bake a colour into every Gaussian.
It preserves the trained big hash table, per-frame tiny hash table, and shared
MLP.  The Quest evaluates those tensors from the live headset pose before it
rasterizes each frame.

PyTorch's ``.pt`` container is deliberately not parsed on Android.  The two
small binary containers below contain the same tensors in a deterministic,
little-endian layout:

``.vnm``
    one GOV colour model (bbox, hash-grid layout, big hash, and MLP)
``.vnf``
    one frame (fp16 non-colour Gaussian attributes and the float32 tiny hash)

The hash parameters are fp16, matching tiny-cuda-nn's inference precision;
the PyTorch MLP stays fp32, matching Vega's decoder. Positions are bbox-relative
UNORM16 so quantization does not jump between high-resolution hash-grid cells;
the remaining geometry is fp16. This retains Vega's accounted 22 useful bytes
per Gaussian, padded to 24 bytes for aligned GPU access.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import sys
import types
from pathlib import Path

import numpy as np
import torch


FORMAT = "vs4d-vega-neural-quest"
VERSION = 2
FRAME_LIMIT = 60
DEFAULT_FRAMES = 30
GEOMETRY_HALF_STRIDE = 12
MODEL_HEADER = struct.Struct("<4sHHI6fIIII")
LEVEL_ENTRY = struct.Struct("<IIIIIf")
FRAME_HEADER = struct.Struct("<4sHHIIIQII")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _torch_load(path: Path) -> dict:
    """Load dataclass-bearing checkpoints even on a host without CUDA.

    ``ColorEncodingConfig`` lives in a module that imports tiny-cuda-nn.  Its
    CUDA extension is irrelevant while exporting plain state dictionaries, so
    install the smallest possible import stub when tcnn cannot initialize.
    """
    try:
        import tinycudann  # noqa: F401
    except (ImportError, OSError):
        stub = types.ModuleType("tinycudann")
        stub.Encoding = object
        sys.modules["tinycudann"] = stub
    return torch.load(path, map_location="cpu", weights_only=False)


def grid_layout(config: dict) -> list[dict]:
    """Reproduce tiny-cuda-nn's aligned per-level hash layout."""
    levels = int(config["n_levels"])
    features = int(config["n_features_per_level"])
    if features != 2:
        raise ValueError("Quest Vega decoder currently requires two hash features per level")
    maximum = 1 << int(config["log2_hashmap_size"])
    base = int(config["base_resolution"])
    per_level = float(config["per_level_scale"])
    offset = 0
    result = []
    for level in range(levels):
        # tcnn computes this with exp2f/log2f.  Float64 makes level 3 land a
        # few ulps above 53 and incorrectly adds an entire 55^3 grid level.
        scale = float(np.float32(
            np.exp2(np.float32(level) * np.log2(np.float32(per_level)))
            * np.float32(base) - np.float32(1.0)))
        resolution = int(math.ceil(scale)) + 1
        entries = min(((resolution ** 3 + 7) // 8) * 8, maximum)
        result.append({"offset": offset, "entries": entries,
                       "resolution": resolution, "scale": scale})
        offset += entries
    return result


def reference_hashgrid(parameters: np.ndarray, positions: np.ndarray,
                       layout: list[dict]) -> np.ndarray:
    """Small CPU implementation of the Quest/tcnn forward pass for validation."""
    parameters = np.asarray(parameters, dtype=np.float16).astype(np.float32).reshape(-1)
    positions = np.clip(np.asarray(positions, dtype=np.float32), 0, 1)
    output = np.zeros((len(positions), len(layout) * 2), np.float32)
    for level_index, level in enumerate(layout):
        scaled = positions * np.float32(level["scale"]) + np.float32(0.5)
        base = np.floor(scaled).astype(np.uint32)
        fraction = scaled - np.floor(scaled)
        size, resolution = int(level["entries"]), int(level["resolution"])
        dense_size = resolution ** 3
        for corner in range(8):
            bit = np.asarray((corner & 1, corner >> 1 & 1, corner >> 2 & 1),
                             dtype=np.uint32)
            local = base + bit
            weight = np.prod(np.where(bit == 0, 1 - fraction, fraction), axis=1)
            weight = weight.astype(np.float16).astype(np.float32)
            if size < dense_size:
                # Explicit masking reproduces uint32 multiplication overflow.
                index = (local[:, 0].astype(np.uint64)
                         ^ (local[:, 1].astype(np.uint64) * 2654435761)
                         ^ (local[:, 2].astype(np.uint64) * 805459861)) & 0xffffffff
            else:
                index = (local[:, 0].astype(np.uint64)
                         + local[:, 1].astype(np.uint64) * resolution
                         + local[:, 2].astype(np.uint64) * resolution * resolution)
            index = index % size
            parameter = (int(level["offset"]) + index) * 2
            for feature in range(2):
                column = level_index * 2 + feature
                output[:, column] = (output[:, column]
                    + weight * parameters[parameter + feature]).astype(
                        np.float16).astype(np.float32)
    return output


def reference_sh4(directions: np.ndarray) -> np.ndarray:
    """The exact 16-value tcnn SH encoding used by the trained checkpoint."""
    value = np.asarray(directions, dtype=np.float32) * 2 - 1
    x, y, z = value[:, 0], value[:, 1], value[:, 2]
    xy, xz, yz, x2, y2, z2 = x*y, x*z, y*z, x*x, y*y, z*z
    return np.stack((
        np.full(len(value), .28209479177387814, np.float32),
        -.48860251190291987*y, .48860251190291987*z, -.48860251190291987*x,
        1.0925484305920792*xy, -1.0925484305920792*yz,
        .94617469575755997*z2-.31539156525251999, -1.0925484305920792*xz,
        .54627421529603959*(x2-y2), .59004358992664352*y*(-3*x2+y2),
        2.8906114426405538*xy*z, .45704579946446572*y*(1-5*z2),
        .3731763325901154*z*(5*z2-3), .45704579946446572*x*(1-5*z2),
        1.4453057213202769*z*(x2-y2), .59004358992664352*x*(-x2+3*y2),
    ), axis=1).astype(np.float32)


def reference_mlp(features: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Decode the exported row-major 40x48x48x3 PyTorch MLP."""
    features = np.asarray(features, dtype=np.float32).reshape(-1, 40)
    parameters = np.asarray(parameters, dtype=np.float32).reshape(-1)
    if len(parameters) != 4467:
        raise ValueError("Vega MLP must contain 4,467 float32 values")
    hidden0 = np.maximum(0, features @ parameters[:1920].reshape(48, 40).T
                         + parameters[1920:1968])
    hidden1 = np.maximum(0, hidden0 @ parameters[1968:4272].reshape(48, 48).T
                         + parameters[4272:4320])
    output = hidden1 @ parameters[4320:4464].reshape(3, 48).T + parameters[4464:]
    return (1 / (1 + np.exp(-output))).astype(np.float32)


def _as_le_float32(tensor: torch.Tensor) -> np.ndarray:
    return np.asarray(tensor.detach().cpu(), dtype="<f4").reshape(-1)


def _as_le_float16(tensor: torch.Tensor) -> np.ndarray:
    return np.asarray(tensor.detach().cpu(), dtype="<f2").reshape(-1)


def _geometry(non_color: dict, bounds_min: np.ndarray,
              bounds_max: np.ndarray) -> np.ndarray:
    count = len(non_color["xyz"])
    output = np.zeros((count, GEOMETRY_HALF_STRIDE), dtype="<u2")
    lower = np.asarray(bounds_min, dtype=np.float32)
    extent = np.maximum(np.asarray(bounds_max, dtype=np.float32) - lower, 1e-6)
    normalized = np.clip((np.asarray(non_color["xyz"], dtype=np.float32) - lower)
                         / extent, 0, 1)
    output[:, 0:3] = np.rint(normalized * 65535).astype("<u2")
    output[:, 3:6] = np.asarray(non_color["scale_raw"], dtype="<f2").view("<u2")
    output[:, 6:10] = np.asarray(non_color["rot_raw"], dtype="<f2").view("<u2")
    output[:, 10:11] = np.asarray(non_color["opacity_raw"], dtype="<f2").view("<u2")
    return output


def _model_payload(entry: dict, state: dict) -> tuple[bytes, dict]:
    config = state["config"]
    values = state["state_dict"]
    big_layout = grid_layout(config.big_hash)
    tiny_layout = grid_layout(config.tiny_hash)
    if len(big_layout) != len(tiny_layout):
        raise ValueError("Vega big/tiny hashes must have the same level count")
    big_hash = _as_le_float16(values["big_hash.params"])
    if len(big_hash) != 2 * sum(level["entries"] for level in big_layout):
        raise ValueError("big hash parameter count disagrees with tcnn layout")
    mlp_names = (
        "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias",
        "mlp.4.weight", "mlp.4.bias",
    )
    mlp = np.concatenate([_as_le_float32(values[name]) for name in mlp_names])
    bbox_min = _as_le_float32(values["bbox_min"])
    bbox_max = _as_le_float32(values["bbox_max"])
    input_dims = int(values["mlp.0.weight"].shape[1])
    hidden_dims = int(values["mlp.0.weight"].shape[0])
    if input_dims != 40 or hidden_dims != 48 or len(mlp) != 4467:
        raise ValueError("Quest shader implements Vega's trained 40x48x48x3 MLP")
    header = MODEL_HEADER.pack(
        b"VNM1", VERSION, int(entry["object_id"]), len(big_layout),
        *bbox_min.tolist(), *bbox_max.tolist(), len(big_hash), len(mlp),
        input_dims, hidden_dims,
    )
    levels = b"".join(LEVEL_ENTRY.pack(
        big["offset"], big["entries"], tiny["offset"], tiny["entries"],
        big["resolution"], big["scale"],
    ) for big, tiny in zip(big_layout, tiny_layout))
    payload = header + levels + big_hash.tobytes() + mlp.tobytes()
    metadata = {
        "bytes": len(payload), "bigHashHalfCount": len(big_hash),
        "mlpFloatCount": len(mlp), "levels": len(big_layout),
    }
    return payload, metadata


def _frame_payload(entry: dict, frame: int, chunk: dict,
                   bounds_min: np.ndarray, bounds_max: np.ndarray
                   ) -> tuple[bytes, dict]:
    geometry = _geometry(chunk["non_color"], bounds_min, bounds_max)
    tiny_state = chunk.get("tiny_hash_state")
    tiny = (np.empty(0, dtype="<f2") if not tiny_state
            else _as_le_float16(tiny_state["params"]))
    residual = chunk["frame_type"] == "residual"
    if residual and not len(tiny):
        raise ValueError(f"residual frame {frame} has no tiny hash")
    flags = 1 if residual else 0
    encoded_bytes = int(entry["frame_bytes"][frame])
    header = FRAME_HEADER.pack(
        b"VNF1", VERSION, int(entry["object_id"]), frame, len(geometry),
        GEOMETRY_HALF_STRIDE, encoded_bytes, geometry.size, len(tiny),
    )
    payload = header + geometry.tobytes() + tiny.tobytes()
    return payload, {
        "frame": frame, "points": len(geometry), "encodedBytes": encoded_bytes,
        "exportBytes": len(payload), "frameType": chunk["frame_type"],
              "tinyHashBytes": int(tiny.nbytes),
    }


def export(prepared_dir: Path, output_dir: Path, objects: set[str] | None = None,
           frames: int = DEFAULT_FRAMES) -> dict:
    prepared_dir, output_dir = Path(prepared_dir), Path(output_dir)
    if not 1 <= frames <= FRAME_LIMIT:
        raise ValueError(f"frames must be between 1 and {FRAME_LIMIT}")
    catalog = _load_json(prepared_dir / "catalog.json")
    selected = [entry for entry in catalog["objects"]
                if not objects or entry["name"] in objects]
    missing = (objects or set()) - {entry["name"] for entry in selected}
    if missing:
        raise ValueError("unknown Vega objects: " + ", ".join(sorted(missing)))
    if catalog.get("packed_stream"):
        # These placed GOVs already have an authenticated, quantized capture-space export.
        source = (prepared_dir / catalog["packed_stream"]).resolve()
        result = _load_json(source / "catalog.json")
        names = {entry["name"] for entry in selected}
        if frames > result["frameCount"]:
            raise ValueError("requested more frames than the packed stream contains")
        if output_dir.resolve() == source:
            if frames != result["frameCount"] or names != {o["name"] for o in result["objects"]}:
                raise ValueError("use a separate output directory to export a subset")
            return result
        result["objects"] = [obj for obj in result["objects"] if obj["name"] in names]
        result["frameCount"] = frames
        for obj in result["objects"]:
            obj["frames"] = obj["frames"][:frames]
            for relative in [obj["model"], *(f["file"] for f in obj["frames"])]:
                destination = output_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / relative, destination)
        (output_dir / "catalog.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    output_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    for number, entry in enumerate(selected, 1):
        name = str(entry["name"])
        source = prepared_dir / entry["dir"]
        target = output_dir / name
        target.mkdir(parents=True, exist_ok=True)
        print(f"[{number}/{len(selected)}] exporting neural Vega {name}", flush=True)
        model_state = _torch_load(source / "color_model.pt")
        model_payload, model_metadata = _model_payload(entry, model_state)
        values = model_state["state_dict"]
        bounds_min = _as_le_float32(values["bbox_min"])
        bounds_max = _as_le_float32(values["bbox_max"])
        model_file = f"{name}/color_model.vnm"
        (output_dir / model_file).write_bytes(model_payload)
        frame_entries = []
        for frame in range(frames):
            payload, metadata = _frame_payload(
                entry, frame, _torch_load(source / f"frame_{frame:04d}.pt"),
                bounds_min, bounds_max)
            filename = f"frame_{frame:04d}.vnf"
            (target / filename).write_bytes(payload)
            frame_entries.append({"file": f"{name}/{filename}", **metadata})
        exported.append({
            "objectId": int(entry["object_id"]), "name": name,
            "boundsMin": entry["bounds_min"], "boundsMax": entry["bounds_max"],
            "model": model_file, "modelBytes": len(model_payload),
            "modelMetadata": model_metadata, "frames": frame_entries,
        })
    result = {
        "format": FORMAT, "version": VERSION, "baseline": "Vega",
        "offlineOnly": True, "fps": 30, "frameCount": frames,
        "evaluationFrameLimit": max(DEFAULT_FRAMES, frames),
        "recordHalfValues": GEOMETRY_HALF_STRIDE,
        "positionEncoding": "bbox-relative-unorm16",
        "attributeEncoding": "position-unorm16-scale-rotation-opacity-fp16",
        "streamToOpen3dScale": 1.0,
        "colorDecoder": "original-fp16-big-tiny-hash-sh4-fp32-mlp-40x48x48x3",
        "viewDirection": "live-center-eye-per-unity-frame",
        "sourcePreparedDir": str(prepared_dir), "objects": exported,
    }
    (output_dir / "catalog.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the original Vega neural GOV decoder for Quest")
    parser.add_argument("--prepared-dir", type=Path, default=Path(
        "results/vega-gaussian/prepared-final"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--objects", nargs="+")
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    export(args.prepared_dir, args.output_dir,
           set(args.objects) if args.objects else None, args.frames)
    print(f"wrote {args.output_dir / 'catalog.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
