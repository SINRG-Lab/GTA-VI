// Scene features are fixed for prerecorded segments. The publisher folds their
// RBF terms into each support-vector coefficient; the request budget stays live.
const fs = require("fs");
const path = require("path");

// Broadcasts sharing a package can reuse its immutable model and media metadata.
const packages = new Map();

function loadScene(filesRoot, names) {
  if (!names.length || names.some(name => !/^[A-Za-z0-9_-]+$/.test(name)))
    throw new Error("MeshReduce requires explicit catalog object names");
  const key = [...names].sort().join("+");
  const filename = path.join(filesRoot, "meshreduce", "scenes", key + ".json");
  if (!fs.existsSync(filename))
    throw new Error("Publish a MeshReduce profile for scene " + key);
  const stamp = fs.statSync(filename, { bigint: true }).mtimeNs;
  const previous = packages.get(filename);
  if (previous?.stamp === stamp) return previous.scene;
  const scene = JSON.parse(fs.readFileSync(filename, "utf8"));
  if (scene.version !== 1 || scene.objects.join("+") !== key ||
      !scene.segments.length || !(scene.budgetScale > 0) || !(scene.gamma > 0))
    throw new Error("Invalid MeshReduce scene package for " + key);
  packages.set(filename, { stamp, scene });
  return scene;
}

function manifest(scene, segmentId, budget) {
  if (!Number.isSafeInteger(segmentId) || segmentId < 0 ||
      !Number.isFinite(budget) || budget < 0)
    throw new Error("Invalid MeshReduce segment or budget");
  const source = segmentId % scene.segments.length;
  const segment = scene.segments[source];
  const x = (Math.log1p(budget) - scene.budgetMean) / scene.budgetScale;
  let winner;
  let best = -Infinity;
  for (const curve of segment.curves) {
    let score = curve.bias;
    for (let i = 0; i < curve.centers.length; i++)
      score += curve.coefficients[i] * Math.exp(-scene.gamma * (x - curve.centers[i]) ** 2);
    if (score > best) {
      best = score;
      winner = curve.id;
    }
  }
  if (!winner || !segment.choices[winner])
    throw new Error("MeshReduce classifier has no valid decision");
  return {
    type: "meshreduce", version: 1,
    segment: { t: segmentId, source_segment: source, fps: scene.fps,
      n_frames: scene.frames, duration_s: scene.frames / scene.fps, loop: true },
    controller: { modelSha256: scene.modelSha256, budgetMbps: budget, setting: winner },
    objects: segment.choices[winner],
  };
}

function listScenes(root) {
  const dir = path.join(root, "meshreduce", "scenes");
  return fs.existsSync(dir)
    ? fs.readdirSync(dir).filter(name => name.endsWith(".json")).map(name => name.slice(0, -5))
    : [];
}

module.exports = { loadScene, manifest, listScenes };
