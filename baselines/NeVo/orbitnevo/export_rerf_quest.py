"""Package the original GTAVI ReRF coefficient streams for on-device Quest playback."""
import argparse
import json
import struct
from pathlib import Path
import os
from tempfile import NamedTemporaryFile

import numpy as np
import torch


def publish(path, data):
    # Publish complete files even if preparation is interrupted during a retry.
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            temp.write(data)
            temp.flush()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def pack_frame(root, frame):
    headers = json.loads((root / f"header_{frame}.json").read_text())["headers"]
    blocks = headers[0]["size"][0]
    dims = headers[0]["origin_size"][-3:]
    grid = [(v + 7) // 8 for v in dims]
    count = int(np.prod(grid))
    mask = (root / f"mask_{frame}.rerf").read_bytes()
    if len(mask) != (count + 7) // 8 or np.unpackbits(np.frombuffer(mask, "u1"))[:count].sum() != blocks:
        raise ValueError(f"Invalid block mask at {root}, frame {frame}")
    qualities, channels = [], []
    for header in headers:
        n, c, *shape = header["size"]
        if n != blocks or shape != [8, 8, 8] or grid != header["grid_size"]:
            raise ValueError(f"Incompatible ReRF block layout: {header}")
        q = header["quality"]
        for i in range(c):
            qualities.append(q)
            channels.append((root / f"feature_{frame}_{q}.rerf{i}").read_bytes())
    if len(channels) != 13 or (len(headers) == 1) != (frame == 0):
        raise ValueError("Expected a 13-channel ReRF sequence starting with an I-frame")
    payload = bytearray(struct.pack("<4s5i", b"RRF1", frame, *dims, blocks))
    payload.extend(mask)
    if frame:
        motion_mask = (root / f"deform_mask_{frame}.rerf").read_bytes()
        motion = np.load(root / f"deform_{frame}.npy")
        pca = np.load(root / f"pca_m_{frame}.npy")
        if (len(motion_mask) != len(mask) or pca.shape != (12, 12)
                or motion.shape != (np.unpackbits(np.frombuffer(motion_mask, "u1"))[:count].sum(), 3)):
            raise ValueError("Invalid ReRF motion or PCA data")
        payload.extend(motion_mask + motion.astype("<f2").tobytes() + pca.astype("<f4").tobytes())
    for q, blob in zip(qualities, channels):
        payload.extend(struct.pack("<Bi", q, len(blob)))
        payload.extend(blob)
    return payload


def export(dataset, output):
    spec = json.loads((dataset / "dataset.json").read_text())
    fps, count = spec["fps"], spec["frames_per_subject"]
    if fps != 30 or count != 60:
        raise ValueError("GTAVI playback requires two 30-frame segments")
    output.mkdir(parents=True, exist_ok=True)
    subjects = {}
    for subject in spec["subjects"]:
        name = subject["subject"]
        stream = dataset / subject["compressed_stream"]
        target = output / name
        target.mkdir(exist_ok=True)
        kwargs = json.loads((stream / "model_kwargs.json").read_text())
        ckpt = torch.load(stream / "rgb_net.tar", map_location="cpu", weights_only=False)
        weights = ckpt["model_state_dict"]
        params = [weights[f"rgbnet.{layer}.{param}"].numpy()
                  for layer in ("0", "2.0", "3") for param in ("weight", "bias")]
        if ([p.shape for p in params] != [(129, 39), (129,), (129, 129), (129,), (3, 129), (3,)]
                or not kwargs["rgbnet_direct"] or kwargs["rgbfeat_sigmoid"]):
            raise ValueError(f"Unsupported ReRF color network in {name}")
        quant = np.load(Path(__file__).resolve().parents[1] / "rerf/codec/quant.npy")
        publish(target / "model.bin", b"".join(p.astype("<f4").tobytes() for p in [quant, *params]))
        dims = json.loads((stream / "header_0.json").read_text())["headers"][0]["origin_size"][-3:]
        voxel = (np.prod(np.subtract(kwargs["xyz_max"], kwargs["xyz_min"])) / kwargs["num_voxels"])**(1/3)
        frames, segments = [], []
        for first in range(0, count, fps):
            segment = f"{name}/segment-{first//fps}.rrs"
            data = bytearray()
            for i in range(first, first + fps):
                payload = pack_frame(stream, i)
                frames.append(dict(frame=i, file=segment, offset=len(data), encodedBytes=len(payload)))
                data.extend(payload)
            publish(output / segment, data)
            segments.append(segment)
        subjects[name] = dict(model=f"{name}/model.bin", dims=dims,
                              lower=kwargs["xyz_min"], upper=kwargs["xyz_max"],
                              actShift=kwargs["act_shift"], maskThreshold=kwargs["mask_cache_thres"],
                              interval=0.5*kwargs["voxel_size_ratio"],
                              step=float(voxel)*0.5, segments=segments, frames=frames)
        print(f"{name}: packed {count} original ReRF frames", flush=True)
    objects = []
    for place in spec["placements"]:
        subject = subjects[place["subject"]]
        matrix = np.array(place["normalized_to_world"])
        center = (np.array(subject["lower"]) + subject["upper"]) / 2
        objects.append(dict(name=place["name"], objectId=place["object_id"], subject=place["subject"],
                            position=(matrix[:3, :3] @ center + matrix[:3, 3]).tolist(),
                            captureToWorld=place["capture_to_world"], transform=matrix.ravel().tolist(), **subject))
    catalog = dict(format="vs4d-nevo-rerf-quest", version=3, offlineOnly=True, fps=fps,
                   frameCount=count, evaluationFrameLimit=count, objects=objects,
                   sourceRunRoot=str((dataset / "trained").resolve()),
                   renderingApproximation="device-rerf-fp16-grid-stereo-raymarch-v1")
    publish(output / "catalog.json", (json.dumps(catalog, indent=2) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    export(args.dataset, args.output_dir)
