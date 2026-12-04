using System;
using System.Collections.Generic;
using System.Linq;

namespace Vs4d.Quest
{
    public sealed class MckpAbr
    {
        const float Delta = 0.1f;
        const float SwitchPenalty = 0.25f;
        const float AbundantMultiplier = 1.5f;
        const float VisibilityWeightMultiplier = 20f;
        readonly Dictionary<string, float> previousQuality = new();
        readonly Dictionary<string, string> fixedRepresentationIds = new();
        readonly bool geometryTextureAdaptationEnabled;
        readonly bool globalAllocationEnabled;
        public ObjectBufferManager Buffers { get; }

        public MckpAbr() : this(new ObjectBufferManager(), true, true) { }

        // The startup buffer depth is a stream-config-derived run parameter, so
        // the manager is built by the controller rather than defaulted here.
        public MckpAbr(ObjectBufferManager buffers,
            bool geometryTextureAdaptationEnabled = true,
            bool globalAllocationEnabled = true)
        {
            Buffers = buffers ?? throw new ArgumentNullException(nameof(buffers));
            this.geometryTextureAdaptationEnabled = geometryTextureAdaptationEnabled;
            this.globalAllocationEnabled = globalAllocationEnabled;
        }

        // The scene controller already chose a setting at this request's budget.
        // Admit every object, including when the classifier overshoots its target.
        public AbrSelection SelectMeshReduce(StreamManifest manifest, float budget,
            IReadOnlyDictionary<string, ViewPriority> viewpoints = null)
        {
            if (manifest.Type != "meshreduce" || manifest.Objects.Count == 0)
                throw new InvalidOperationException("Expected a MeshReduce scene manifest");
            Buffers.Initialize(manifest);
            var result = new AbrSelection {
                Viewpoints = viewpoints,
                Weights = manifest.Objects.ToDictionary(o => o.Key, o => o.Value.Weight)
            };
            string setting = null;
            foreach (var pair in manifest.Objects)
            {
                var rep = pair.Value.Representations.Single();
                if (setting != null && rep.Id != setting)
                    throw new InvalidOperationException("Inconsistent scene-wide MeshReduce setting");
                setting = rep.Id;
                result.Combo.Add(pair.Key, rep);
                result.TotalBitrate += rep.Predicted.BitrateMbps;
            }
            result.Deficit = result.TotalBitrate > budget;
            return result;
        }

        public AbrSelection Select(StreamManifest manifest, float budget,
            IReadOnlyDictionary<string, ViewPriority> viewpoints = null)
        {
            Buffers.Initialize(manifest);
            var weights = manifest.Objects.ToDictionary(
                pair => pair.Key, pair => pair.Value.Weight == 0 ? 1f : pair.Value.Weight);
            var minimum = manifest.Objects.ToDictionary(
                pair => pair.Key,
                pair => pair.Value.Representations.OrderBy(x => x.Predicted.BitrateMbps).First());
            // Never cull startup content: a policy freeze can preserve an
            // object only after it has a complete clip to hold on screen.
            var culled = manifest.Objects.Keys.Where(name =>
                Buffers.PlaybackStarted
                && Buffers.Get(name).HasPlayableContent
                && viewpoints != null
                && viewpoints.TryGetValue(name, out var view)
                && view.Culled).ToHashSet();
            // Soft culling keeps the cheapest current clip warm. The floor is
            // therefore still part of the request budget; only quality surplus
            // is reallocated from culled objects to visible ones.
            var minTotal = minimum.Sum(pair => pair.Value.Predicted.BitrateMbps);
            var deficit = budget < minTotal;
            var abundant = budget > minTotal * AbundantMultiplier;
            var priorities = manifest.Objects.Keys.Select(name => new
            {
                Name = name,
                Priority = EffectivePriority(name, weights[name], viewpoints)
            }).OrderByDescending(x => x.Priority).ToList();
            var ordered = deficit
                ? manifest.Objects.Keys
                    .OrderBy(name => culled.Contains(name))
                    .ThenByDescending(name => Buffers.Get(name).IsViewPolicyFrozen)
                    .ThenByDescending(name => weights[name])
                    .ThenByDescending(name => priorities.First(x => x.Name == name).Priority).ToList()
                : priorities.OrderBy(x => culled.Contains(x.Name))
                    .Select(x => x.Name).ToList();

            var selected = new List<string>();
            var warm = new List<string>();
            var recoveryTokens = new Dictionary<string, int>();
            var skipped = new List<SkippedObject>();
            var used = 0f;
            foreach (var name in ordered)
            {
                var rep = minimum[name];
                if (culled.Contains(name))
                {
                    var view = viewpoints[name];
                    var warmBuffer = Buffers.Get(name);
                    warmBuffer.Freeze(view.CullReason ?? "predicted-view-cull");
                    var warmFits = used + rep.Predicted.BitrateMbps <= budget;
                    var warmMustInclude = selected.Count < 1;
                    if (warmMustInclude || warmFits)
                    {
                        selected.Add(name);
                        warm.Add(name);
                        used += rep.Predicted.BitrateMbps;
                    }
                    else
                    {
                        skipped.Add(new SkippedObject
                        {
                            ObjectName = name,
                            Reason = "warm-budget-exceeded",
                            Frozen = true,
                            Weight = weights[name],
                            BufferLevel = warmBuffer.Level,
                            MinimumRepresentation = rep,
                        });
                    }
                    continue;
                }
                var buffer = Buffers.Get(name);
                // Re-entry is a download requirement, not permission to resume
                // an old clip. The renderer clears this freeze only after the
                // current logical segment is ready at the global playhead.
                var recovering = buffer.IsViewPolicyFrozen;
                var fits = used + rep.Predicted.BitrateMbps <= budget;
                var mustInclude = selected.Count < 1;
                var bufferLow = buffer.Level < 5f;
                var include = deficit
                    ? mustInclude || fits
                    : mustInclude || (fits && (recovering || bufferLow || abundant));
                if (include)
                {
                    selected.Add(name);
                    used += rep.Predicted.BitrateMbps;
                    if (recovering)
                        recoveryTokens[name] = buffer.BeginViewRecovery();
                }
                else
                {
                    var frozen = deficit;
                    skipped.Add(new SkippedObject
                    {
                        ObjectName = name,
                        Reason = frozen ? ObjectBuffer.BandwidthDeficitPolicyReason
                            : (fits ? "high-buffer" : "budget-exceeded"),
                        Frozen = frozen,
                        Weight = weights[name],
                        BufferLevel = Buffers.Get(name).Level,
                        MinimumRepresentation = rep,
                    });
                }
            }

            var warmSet = warm.ToHashSet();
            var warmCost = warm.Sum(name => minimum[name].Predicted.BitrateMbps);
            var kept = selected.Where(name => !warmSet.Contains(name)).ToDictionary(
                name => name, name => manifest.Objects[name].Representations);
            var remainingBudget = Math.Max(0, budget - warmCost);
            var choices = !geometryTextureAdaptationEnabled
                ? SelectFixedRepresentations(kept)
                : globalAllocationEnabled
                    ? Solve(kept, weights, remainingBudget, manifest.BitrateSource == "encoded")
                    : SolveIndependentEqualSurplus(kept, weights, remainingBudget);
            foreach (var name in warm) choices[name] = minimum[name];
            var result = new AbrSelection
            {
                Deficit = deficit,
                MinimumSceneBitrate = minTotal,
                Weights = weights,
                Viewpoints = viewpoints,
            };
            foreach (var skip in skipped)
            {
                result.Skipped.Add(skip);
                if (skip.Frozen) result.FrozenObjects.Add(skip.ObjectName);
            }
            foreach (var pair in recoveryTokens)
            {
                result.RecoveryTokens[pair.Key] = pair.Value;
                if (!result.FrozenObjects.Contains(pair.Key))
                    result.FrozenObjects.Add(pair.Key);
            }
            foreach (var name in warm)
            {
                result.WarmObjects.Add(name);
                if (!result.FrozenObjects.Contains(name))
                    result.FrozenObjects.Add(name);
            }
            foreach (var pair in choices)
            {
                result.Combo[pair.Key] = pair.Value;
                result.TotalBitrate += pair.Value.Predicted.BitrateMbps;
                result.TotalQuality += pair.Value.Predicted.Quality;
                previousQuality[pair.Key] = pair.Value.Predicted.Quality;
            }
            return result;
        }

        /// <summary>
        /// Removes runtime geometry/texture adaptation while keeping the same
        /// encoded candidate set. Each object locks to the lower-middle
        /// bitrate representation seen in its first manifest and reuses that
        /// representation id for the rest of the trial.
        /// </summary>
        Dictionary<string, Representation> SelectFixedRepresentations(
            Dictionary<string, List<Representation>> repsByObject)
        {
            var choices = new Dictionary<string, Representation>();
            foreach (var pair in repsByObject)
            {
                var ordered = pair.Value.OrderBy(x => x.Predicted.BitrateMbps).ToArray();
                if (ordered.Length == 0) continue;
                if (!fixedRepresentationIds.TryGetValue(pair.Key, out var fixedId))
                {
                    fixedId = ordered[(ordered.Length - 1) / 2].Id;
                    fixedRepresentationIds[pair.Key] = fixedId;
                }
                choices[pair.Key] = ordered.FirstOrDefault(x => x.Id == fixedId)
                    ?? ordered[(ordered.Length - 1) / 2];
            }
            return choices;
        }

        /// <summary>
        /// Removes the cross-object MCKP. Every selected object receives its
        /// minimum representation plus an equal share of the remaining budget,
        /// then makes its own best local choice. Sharing only the surplus keeps
        /// heterogeneous object floors inside the aggregate budget.
        /// </summary>
        Dictionary<string, Representation> SolveIndependentEqualSurplus(
            Dictionary<string, List<Representation>> repsByObject,
            Dictionary<string, float> weights, float budget)
        {
            if (repsByObject.Count == 0) return new();
            var minimum = repsByObject.ToDictionary(
                pair => pair.Key,
                pair => pair.Value.OrderBy(x => x.Predicted.BitrateMbps).First());
            var minimumTotal = minimum.Sum(pair => pair.Value.Predicted.BitrateMbps);
            var equalSurplus = Math.Max(0, budget - minimumTotal) / repsByObject.Count;
            var choices = new Dictionary<string, Representation>();
            foreach (var pair in repsByObject)
            {
                var cap = minimum[pair.Key].Predicted.BitrateMbps + equalSurplus;
                var affordable = pair.Value
                    .Where(rep => rep.Predicted.BitrateMbps <= cap + 1e-6f)
                    .ToArray();
                if (affordable.Length == 0)
                {
                    choices[pair.Key] = minimum[pair.Key];
                    continue;
                }
                var weight = weights.GetValueOrDefault(pair.Key, 1f);
                choices[pair.Key] = affordable.OrderByDescending(rep =>
                {
                    var drop = Math.Max(0,
                        previousQuality.GetValueOrDefault(pair.Key)
                        - rep.Predicted.Quality);
                    return weight * rep.Predicted.Quality
                           - weight * SwitchPenalty * drop;
                }).ThenBy(rep => rep.Predicted.BitrateMbps).First();
            }
            return choices;
        }

        float EffectivePriority(string name, float weight,
            IReadOnlyDictionary<string, ViewPriority> viewpoints)
        {
            var vp = viewpoints != null && viewpoints.TryGetValue(name, out var found)
                ? found : new ViewPriority();
            var level = Buffers.Get(name).Level;
            var value = 10f - (vp.Priority == 0 ? 3 : vp.Priority);
            if (vp.InFov) value += 5;
            // Manifest weights are normalized across the whole scene. A
            // dominant in-view object can legitimately be ~0.8 while an
            // off-screen object sits near the 0.02 floor. Visibility must beat
            // the generic missing-buffer bonus or decoder slots get spent on
            // off-screen recovery while the viewed performer drains and stalls.
            value += weight * VisibilityWeightMultiplier;
            // A re-entering object needs the current clip before it can safely
            // resume, regardless of the stale buffer credit held while culled.
            if (Buffers.Get(name).IsViewPolicyFrozen) value += 100;
            if (level < 1) value += 10;
            else if (level < 2) value += 5;
            else if (level < 3) value += 2;
            if (level > 8) value -= 3;
            else if (level > 5) value -= 1;
            value -= Math.Min(5, (vp.Distance == 0 ? 5 : vp.Distance) / 2);
            return value;
        }

        Dictionary<string, Representation> Solve(
            Dictionary<string, List<Representation>> repsByObject,
            Dictionary<string, float> weights, float budget, bool encoded)
        {
            if (repsByObject.Count == 0) return new();
            // Reserve exact floors first. Rounding only upgrades upward keeps both
            // the all-floor combination and the actual byte limit feasible.
            var floors = repsByObject.ToDictionary(pair => pair.Key,
                pair => encoded ? (double)pair.Value.Min(r => r.Predicted.BitrateMbps) : 0);
            var scale = (int)Math.Round(1 / Delta);
            var maxBudget = (int)Math.Floor(Math.Max(0, budget - floors.Values.Sum()) * scale);
            var states = new Dictionary<int, DpState> { [maxBudget] = new DpState() };
            foreach (var pair in repsByObject)
            {
                var next = new Dictionary<int, DpState>();
                foreach (var state in states)
                foreach (var rep in pair.Value)
                {
                    var cost = encoded
                        ? (int)Math.Ceiling((rep.Predicted.BitrateMbps - floors[pair.Key]) * scale)
                        : (int)Math.Floor(rep.Predicted.BitrateMbps * scale + 1e-9);
                    if (cost > state.Key) continue;
                    var drop = Math.Max(0, previousQuality.GetValueOrDefault(pair.Key) - rep.Predicted.Quality);
                    var value = state.Value.Value + weights[pair.Key] * rep.Predicted.Quality
                                - weights[pair.Key] * SwitchPenalty * drop;
                    var remaining = state.Key - cost;
                    if (next.TryGetValue(remaining, out var old) && old.Value >= value) continue;
                    var choices = new Dictionary<string, Representation>(state.Value.Choices)
                    {
                        [pair.Key] = rep
                    };
                    next[remaining] = new DpState { Value = value, Choices = choices };
                }
                states = next;
            }
            var best = states.Values.Where(x => x.Choices.Count == repsByObject.Count)
                .OrderByDescending(x => x.Value).FirstOrDefault();
            if (best != null) return best.Choices;
            return repsByObject.ToDictionary(
                pair => pair.Key,
                pair => pair.Value.OrderBy(x => x.Predicted.BitrateMbps).First());
        }

        sealed class DpState
        {
            public float Value;
            public Dictionary<string, Representation> Choices = new();
        }
    }
}
