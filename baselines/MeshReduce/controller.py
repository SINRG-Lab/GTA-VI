"""Train, validate, and publish a scene-level MeshReduce controller."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from vstream import config
from .catalog import media, save


def load(path):
    return json.loads(path.read_text())


def rep_id(setting):
    width, crf, qp = setting
    return f"r_res{width}_crf{crf}_qp{qp}"


def rates(profile, segment):
    return np.array(
        [
            sum(row["bytes"]) * 8e-6 * profile["fps"] / profile["frames"]
            for row in segment["rows"]
        ]
    )


def best_at_budget(rows, bitrate, budget):
    feasible = np.flatnonzero(bitrate <= budget)
    if not feasible.size:
        return int(np.argmin(bitrate))
    return max(feasible, key=lambda i: (rows[i]["ssim"], -bitrate[i]))


def protocol(profile):
    return {
        k: profile[k] for k in ("version", "offsets", "size", "views", "frames", "fps")
    }


def examples(profiles, budgets):
    for profile in profiles:
        for seg in profile["segments"]:
            rate = rates(profile, seg)
            for budget in budgets:
                i = best_at_budget(seg["rows"], rate, budget)
                yield seg, rate, budget, i


def budget_shift(model, object_count):
    # Removing log(N) from log(scene Mbps + 1) lets the same SVM cover different
    # scene sizes. The publisher folds this constant into the runtime mean.
    return math.log(object_count) if model.get("normalizeByObjectCount") else 0.0


def fit(
    profiles,
    budgets,
    *,
    normalize_by_count=False,
    scene_weight=1.0,
    gamma=None,
    cost=10.0,
):
    parameters = (scene_weight, cost) if gamma is None else (scene_weight, cost, gamma)
    if any(not math.isfinite(v) or v <= 0 for v in parameters):
        raise ValueError("SVM hyperparameters must be finite and positive")
    first = profiles[0]
    candidates = [rep_id(r["setting"]) for r in first["segments"][0]["rows"]]
    for profile in profiles:
        if protocol(profile) != protocol(first) or any(
            [rep_id(r["setting"]) for r in s["rows"]] != candidates
            for s in profile["segments"]
        ):
            raise ValueError(
                "Training profiles must share one sampling protocol and candidate catalog"
            )
    x, labels = [], []
    for profile in profiles:
        shift = math.log(len(profile["objects"])) if normalize_by_count else 0.0
        for seg, _, budget, i in examples([profile], budgets):
            x.append([*seg["features"], math.log1p(budget) - shift])
            labels.append(candidates[i])
    classes = sorted(set(labels))
    if len(classes) < 2:
        raise ValueError(
            "All training labels are identical. Check the budgets and candidate rates."
        )
    scaler = StandardScaler().fit(x)
    scaler.scale_[:-1] /= scene_weight
    inputs = scaler.transform(x)
    if gamma is None:
        gamma = 1 / inputs.shape[1]
    models = []
    for label in classes:
        svm = SVC(kernel="rbf", gamma=gamma, C=cost, class_weight="balanced")
        svm.fit(inputs, np.asarray(labels) == label)
        models.append(
            dict(
                id=label,
                support=svm.support_vectors_.tolist(),
                dual=svm.dual_coef_[0].tolist(),
                intercept=float(svm.intercept_[0]),
            )
        )
    return dict(
        version=1,
        protocol=protocol(first),
        candidates=candidates,
        classes=models,
        budgets=list(budgets),
        gamma=gamma,
        normalizeByObjectCount=normalize_by_count,
        sceneWeight=scene_weight,
        svmC=cost,
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        trainingScenes=[list(p["objects"]) for p in profiles],
    )


def compile_segment(model, features):
    """Factor the RBF kernel into cached scene terms and one live budget term."""
    x = (np.asarray(features) - model["mean"][:-1]) / model["scale"][:-1]
    curves = []
    for cls in model["classes"]:
        sv = np.asarray(cls["support"])
        coef = np.asarray(cls["dual"]) * np.exp(
            -model["gamma"] * ((sv[:, :-1] - x) ** 2).sum(1)
        )
        centers, group = np.unique(sv[:, -1], return_inverse=True)
        curves.append(
            dict(
                id=cls["id"],
                bias=cls["intercept"],
                centers=centers.tolist(),
                coefficients=np.bincount(group, weights=coef).tolist(),
            )
        )
    return curves


def predict(model, curves, budget, object_count=1):
    b = (
        math.log1p(budget) - budget_shift(model, object_count) - model["mean"][-1]
    ) / model["scale"][-1]

    def score(c):
        kernel = np.exp(-model["gamma"] * (np.asarray(c["centers"]) - b) ** 2)
        return c["bias"] + np.dot(c["coefficients"], kernel)

    return max(curves, key=score)["id"]


def check_profile(model, profile):
    if model["protocol"] != protocol(profile):
        raise ValueError("Feature/scoring protocol differs from training")
    for segment in profile["segments"]:
        if [rep_id(r["setting"]) for r in segment["rows"]] != model["candidates"]:
            raise ValueError(
                "Training and evaluation must use the same candidate catalog"
            )


def source_family(name):
    spec = config.OBJECT_SPECS.get(name)
    return (spec.prefix if spec else name).removesuffix("_offstage")


def validate(model, profiles, *, holdout="sources", budgets=None):
    if holdout not in ("sources", "layouts"):
        raise ValueError("Unknown holdout unit")
    training_layouts = {tuple(sorted(names)) for names in model["trainingScenes"]}
    subjects = {source_family(n) for scene in model["trainingScenes"] for n in scene}
    results = []
    for profile in profiles:
        overlap = subjects & {source_family(n) for n in profile["objects"]}
        if (
            holdout == "layouts"
            and tuple(sorted(profile["objects"])) in training_layouts
        ):
            raise ValueError("Held-out layout was used in training")
        if holdout == "sources" and overlap:
            raise ValueError(
                f"Held-out profile shares training sources: {sorted(overlap)}"
            )
        check_profile(model, profile)
        compiled = {
            id(s): compile_segment(model, s["features"]) for s in profile["segments"]
        }
        for seg, rate, budget, i in examples(
            [profile], model["budgets"] if budgets is None else budgets
        ):
            rid = predict(model, compiled[id(seg)], budget, len(profile["objects"]))
            j = model["candidates"].index(rid)
            results.append(
                dict(
                    objects=profile["objects"],
                    starts=seg["starts"],
                    budgetMbps=budget,
                    selected=rid,
                    oracle=model["candidates"][i],
                    selectedMbps=rate[j],
                    feasible=bool(rate.min() <= budget),
                    overshootMbps=max(0.0, rate[j] - budget),
                    ssimGap=seg["rows"][i]["ssim"] - seg["rows"][j]["ssim"],
                )
            )
    return results


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.symlink_to(source.resolve(strict=True))
    except FileExistsError:
        if not target.samefile(source):
            raise ValueError(f"Conflicting corpus file at {target}")


def publish(model, profile, root):
    check_profile(model, profile)
    names = profile["objects"]
    specs = [config.OBJECT_SPECS[n] for n in names]
    if len(profile["segments"]) != math.lcm(*(s.segments_per_loop for s in specs)):
        raise ValueError("Profile must cover a complete scene loop")
    package = dict(
        version=1,
        objects=names,
        fps=profile["fps"],
        frames=profile["frames"],
        gamma=model["gamma"],
        budgetMean=model["mean"][-1] + budget_shift(model, len(names)),
        budgetScale=model["scale"][-1],
        modelSha256=hashlib.sha256(
            json.dumps(model, sort_keys=True).encode()
        ).hexdigest(),
        segments=[],
    )
    for t, segment in enumerate(profile["segments"]):
        if segment["starts"] != [s.segment_start_frame(t) for s in specs]:
            raise ValueError("Source frames differ from the profiled corpus")
        curves = compile_segment(model, segment["features"])
        choices = {}
        for curve in curves:
            row = segment["rows"][model["candidates"].index(curve["id"])]
            width, crf, qp = row["setting"]
            objects = {}
            for spec, start, size in zip(specs, segment["starts"], row["bytes"]):
                geometry, textures = media(spec, start, row["setting"])
                actual = (
                    12
                    + 4 * len(geometry)
                    + sum(f.stat().st_size for f in geometry + textures)
                )
                if size != actual:
                    raise ValueError(
                        f"Corpus changed since profiling: {spec.name}, {start}"
                    )
                # Geometry and texture media are shared across settings and scenes.
                directory = root / "meshreduce" / "media" / spec.name
                prefix = "/files/meshreduce/media/" + spec.name
                pattern = f"{spec.name}_fr%04d_qp{qp}.drc"
                for i, path in enumerate(geometry):
                    link(path, directory / (pattern % (start + i)))
                urls = []
                for i, path in enumerate(textures):
                    filename = (
                        f"{spec.name}_fr{start:04d}_w{width}_crf{crf}_part{i:02d}.mp4"
                    )
                    link(path, directory / filename)
                    urls.append(f"{prefix}/{filename}")
                objects[spec.name] = dict(
                    start_number=start,
                    weight=1 / len(names),
                    representations=[
                        dict(
                            id=curve["id"],
                            knobs=dict(resolution=width, crf=crf, qp=qp),
                            predicted=dict(
                                bitrate_mbps=size
                                * 8e-6
                                * profile["fps"]
                                / profile["frames"]
                            ),
                            paths=dict(
                                base_dir=str(directory),
                                texture_urls=urls,
                                texture_mp4s=[
                                    str(directory / u.split("/")[-1]) for u in urls
                                ],
                                geometry_drc_pattern=pattern,
                                geometry_url_pattern=f"{prefix}/{pattern}",
                            ),
                        )
                    ],
                )
            choices[curve["id"]] = objects
        package["segments"].append(dict(curves=curves, choices=choices))
    key = "+".join(sorted(names))
    save(root / "meshreduce" / "scenes" / f"{key}.json", package)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    train = sub.add_parser("train")
    train.add_argument("--profiles", nargs="+", type=Path, required=True)
    train.add_argument(
        "--budgets", type=float, nargs="+", required=True, metavar="MBPS"
    )
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--normalize-by-count", action="store_true")
    train.add_argument("--scene-weight", type=float, default=1.0)
    train.add_argument("--gamma", type=float)
    train.add_argument("--svm-c", type=float, default=10.0)
    valid = sub.add_parser("validate")
    valid.add_argument("--profiles", type=Path, nargs="+", required=True)
    valid.add_argument("--holdout", choices=["sources", "layouts"], default="sources")
    valid.add_argument("--budgets", type=float, nargs="+", metavar="MBPS")
    valid.add_argument("--model", type=Path, required=True)
    valid.add_argument("--output", type=Path, required=True)
    pub = sub.add_parser("publish")
    pub.add_argument("--profile", type=Path, required=True)
    pub.add_argument("--model", type=Path, required=True)
    pub.add_argument("--files-root", type=Path, default=config.FILES_ROOT)
    a = cli.parse_args()
    if a.mode == "train":
        budgets = sorted(set(a.budgets))
        if any(not math.isfinite(b) or b <= 0 for b in budgets):
            cli.error("budgets must be finite, positive Mbps")
        save(
            a.model,
            fit(
                [load(p) for p in a.profiles],
                budgets,
                normalize_by_count=a.normalize_by_count,
                scene_weight=a.scene_weight,
                gamma=a.gamma,
                cost=a.svm_c,
            ),
        )
    elif a.mode == "validate":
        save(
            a.output,
            validate(
                load(a.model),
                [load(p) for p in a.profiles],
                holdout=a.holdout,
                budgets=a.budgets,
            ),
        )
    else:
        publish(load(a.model), load(a.profile), a.files_root)


if __name__ == "__main__":
    main()
