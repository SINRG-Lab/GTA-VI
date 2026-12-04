"""Resolve a GTAVI Quest catalog to its original ReRF streams and placed meshes."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .export_quest import source_fingerprint


class GtaviReplaySource:
    def __init__(self, catalog, objects, run_root=None):
        self.run_root = Path(run_root or catalog["sourceRunRoot"]).resolve()
        dataset_root = self.run_root.parent
        dataset = json.loads((dataset_root / "dataset.json").read_text())
        subjects = {item["subject"]: item for item in dataset["subjects"]}
        indexed = {obj["name"]: obj for obj in catalog["objects"]}
        places = {item["name"]: item for item in dataset["placements"]}
        self.placements = {}
        self.frame_count = int(catalog["frameCount"])
        fingerprints = {}
        for name in objects:
            entry, place = indexed[name], places[name]
            subject = place["subject"]
            manifest = subjects[subject]
            if manifest["frames"] != self.frame_count or entry["objectId"] != place["object_id"]:
                raise ValueError(f"GTAVI catalog disagrees with the ReRF dataset for {name}")
            matrix = place["capture_to_world"]
            if entry.get("captureToWorld", matrix) != matrix or entry.get("subject", subject) != subject:
                raise ValueError(f"GTAVI placement mismatch for {name}")
            if catalog["format"] in ("vs4d-nevo-quest", "vs4d-nevo-rerf-proxy"):
                if subject not in fingerprints:
                    fingerprints[subject] = source_fingerprint(self.run_root / subject)
                if fingerprints[subject] != entry["sourceFingerprint"]:
                    raise ValueError(f"Compressed ReRF differs from the PNG export source for {name}")
                corpus = json.loads((dataset_root / manifest["corpus"] / "nevo_corpus.json").read_text())
                centre = (np.array(corpus["world_bounds_min"]) + corpus["world_bounds_max"]) / 2
                if not np.allclose((np.asarray(matrix) @ [*centre, 1])[:3], entry["position"]):
                    raise ValueError(f"GTAVI catalog centre disagrees with the placement for {name}")
            self.placements[name] = dict(subject=subject, captureToWorld=matrix)


@lru_cache(maxsize=2)
def _reference_paths(mesh_root):
    layout = json.loads((mesh_root / "scene_layout.json").read_text())
    return {obj["name"]: [mesh_root / item["mesh"] for item in obj["frames"]]
            for obj in layout["objects"]}


def reference_meshes(mesh_root, objects, frame):
    from baselines.DeltaStream.orbitstream.converter import load_textured_mesh
    paths = _reference_paths(mesh_root)
    for name in objects:
        yield load_textured_mesh(paths[name][frame])
