// The Quest reserves safety headroom and shares it among active transfers.
// Use the request share for the affordable floor, and the undivided safe
// bandwidth for the ceiling of the menu the next request will receive.
function ladderBandwidth(report) {
  const share = report.bandwidthBudget;
  if (Number.isFinite(report.safeSceneMbps) && report.safeSceneMbps > 0
      && Number.isFinite(share) && share >= 0)
    return { bandwidth_mbps: Math.max(1e-6, share), scene_budget_mbps: report.safeSceneMbps };
  if (Number.isFinite(share) && share > 0) {
    const active = report.inflightSegmentsAtSelection;
    const scene = Number.isSafeInteger(active) && active >= 0 ? share * (1 + active) : share;
    return { bandwidth_mbps: share, scene_budget_mbps: Number.isFinite(scene) ? scene : share };
  }
  const estimate = report.estimatedBandwidth ?? report.selection?.estimatedBandwidth;
  if (Number.isFinite(estimate) && estimate > 0)
    return { bandwidth_mbps: estimate, scene_budget_mbps: estimate };
  return null;
}
module.exports = { ladderBandwidth };
