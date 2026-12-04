using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

namespace Vs4d.Quest
{
    /// <summary>
    /// Client-side ViVo selector shared by ViVo, MetaStream, and DeltaStream.
    /// It applies distance visibility, the nested 60/90/120-degree virtual
    /// frusta, neighboring-cell occlusion visibility, then globally lowers all
    /// selected PDLs until their published Draco sizes fit the capacity budget.
    /// </summary>
    public sealed class BaselineTileAbr
    {
        sealed class Candidate
        {
            public BaselineTileAbrObject Object;
            public BaselineTileAbrTile Tile;
            public int Level;
            public int InitialLevel;
        }

        readonly BaselineTileAbrCatalog catalog;

        public BaselineTileAbr(BaselineTileAbrCatalog value)
        {
            catalog = value ?? throw new ArgumentNullException(nameof(value));
            if (catalog.Grid == 0 || catalog.RepresentationRatios == null
                || catalog.RepresentationRatios.Length == 0
                || catalog.RepresentationRatios.Length > byte.MaxValue)
                throw new ArgumentException(
                    "ViVo requires a spatial grid and 1 through 255 representations");
        }

        public BaselineTileSelection[] Select(Vector3 viewPosition, Vector3 viewForward,
            float bandwidthMbps, double fps, bool fitThroughput = true)
        {
            if (viewForward.sqrMagnitude < 0.000001f) return Array.Empty<BaselineTileSelection>();
            viewForward.Normalize();
            var maxLevel = catalog.RepresentationRatios.Length - 1;
            var selected = new List<Candidate>();
            foreach (var obj in catalog.Objects)
            {
                var objectScale = Mathf.Max(obj.BoundsMax.x - obj.BoundsMin.x,
                    obj.BoundsMax.y - obj.BoundsMin.y, obj.BoundsMax.z - obj.BoundsMin.z);
                foreach (var tile in obj.Tiles)
                {
                    if (tile.PointCount == 0) continue;
                    var center = Center(obj, tile.TileId);
                    var normalizedDistance = Vector3.Distance(viewPosition, center)
                                             / Mathf.Max(objectScale, 0.000001f);
                    var level = normalizedDistance >= 1.6f ? 1 : 0;
                    if (normalizedDistance >= 2.1f) level++;
                    if (normalizedDistance >= 2.6f) level++;
                    if (normalizedDistance >= 3.1f) level++;

                    var angle = Vector3.Angle(viewForward, center - viewPosition);
                    if (angle > 60f) continue;
                    if (angle > 45f) level += 2;
                    else if (angle > 30f) level += 1;

                    var index = Index(tile.TileId);
                    var occluders = new List<BaselineTileAbrTile>();
                    var targetDistance = Vector3.Distance(viewPosition, center);
                    foreach (var other in obj.Tiles)
                    {
                        if (other.TileId == tile.TileId || other.PointCount == 0) continue;
                        var otherIndex = Index(other.TileId);
                        if (Mathf.Max(Mathf.Abs(index.x - otherIndex.x),
                                Mathf.Abs(index.y - otherIndex.y),
                                Mathf.Abs(index.z - otherIndex.z)) > 1) continue;
                        if (RayBoxDistance(viewPosition, center, obj, other.TileId, out var hit)
                            && hit < targetDistance)
                            occluders.Add(other);
                    }
                    if (occluders.Count > 0)
                    {
                        var ratio = occluders.Max(value => (double)value.PointCount)
                                    / Math.Max(1, tile.PointCount);
                        var scaled = Math.Pow(0.8, occluders.Count - 1);
                        foreach (var alpha in new[] { 0.6, 1.0, 3.0 })
                            if (ratio >= alpha * scaled) level++;
                    }
                    level = Math.Min(maxLevel, level);
                    selected.Add(new Candidate
                        { Object = obj, Tile = tile, Level = level, InitialLevel = level });
                }
            }

            var budget = Math.Max(0L, (long)(Math.Max(0, bandwidthMbps) * 1_000_000.0
                                             / 8.0 / Math.Max(1.0, fps)));
            long Bytes() => selected.Sum(value => (long)value.Tile.RepresentationBytes[value.Level]);
            // Preserve the viewpoint ordering when a caller wants local
            // throughput fitting. Degrade the least-important candidate with
            // the largest useful byte saving, rather than shifting every tile
            // in lockstep and erasing all DV/VV/OV differences.
            while (fitThroughput && Bytes() > budget)
            {
                var victim = selected
                    .Where(value => value.Level < maxLevel)
                    .Select(value => new
                    {
                        Value = value,
                        Saving = (long)value.Tile.RepresentationBytes[value.Level]
                                 - value.Tile.RepresentationBytes[value.Level + 1]
                    })
                    .Where(value => value.Saving > 0)
                    .OrderByDescending(value => value.Value.InitialLevel)
                    .ThenByDescending(value => value.Value.Level)
                    .ThenByDescending(value => value.Saving)
                    .FirstOrDefault();
                if (victim == null) break;
                victim.Value.Level++;
            }
            return selected.Select(value => new BaselineTileSelection
            {
                ObjectId = value.Object.ObjectId,
                TileId = value.Tile.TileId,
                RepresentationId = (byte)value.Level
            }).ToArray();
        }

        Vector3Int Index(int tileId)
        {
            var plane = catalog.Grid * catalog.Grid;
            var x = tileId / plane;
            var remainder = tileId % plane;
            return new Vector3Int(x, remainder / catalog.Grid, remainder % catalog.Grid);
        }

        Vector3 Center(BaselineTileAbrObject obj, int tileId)
        {
            var index = Index(tileId);
            var size = (obj.BoundsMax - obj.BoundsMin) / catalog.Grid;
            return obj.BoundsMin + Vector3.Scale(new Vector3(
                index.x + 0.5f, index.y + 0.5f, index.z + 0.5f), size);
        }

        bool RayBoxDistance(Vector3 origin, Vector3 target, BaselineTileAbrObject obj,
            int tileId, out float distance)
        {
            var index = Index(tileId);
            var size = (obj.BoundsMax - obj.BoundsMin) / catalog.Grid;
            var minimum = obj.BoundsMin + Vector3.Scale(new Vector3(index.x, index.y, index.z), size);
            var maximum = minimum + size;
            var ray = target - origin;
            var targetDistance = ray.magnitude;
            if (targetDistance < 0.000001f) { distance = 0; return true; }
            ray /= targetDistance;
            var near = float.NegativeInfinity;
            var far = float.PositiveInfinity;
            for (var axis = 0; axis < 3; axis++)
            {
                if (Mathf.Abs(ray[axis]) < 0.000001f)
                {
                    if (origin[axis] < minimum[axis] || origin[axis] > maximum[axis])
                    { distance = 0; return false; }
                    continue;
                }
                var first = (minimum[axis] - origin[axis]) / ray[axis];
                var second = (maximum[axis] - origin[axis]) / ray[axis];
                near = Mathf.Max(near, Mathf.Min(first, second));
                far = Mathf.Min(far, Mathf.Max(first, second));
            }
            distance = Mathf.Max(near, 0);
            return far >= distance && near <= targetDistance;
        }
    }
}
