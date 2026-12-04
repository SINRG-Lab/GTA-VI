using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Vs4d.Quest;

if (args[0] == "--online")
{
    var selector = new MckpAbr();
    var bandwidth = new BandwidthEstimator(double.Parse(args[1], System.Globalization.CultureInfo.InvariantCulture));
    bandwidth.Seed(bandwidth.EstimatedMbps);
    string line;
    while ((line = Console.ReadLine()) != null)
    {
        var e = JObject.Parse(line);
        foreach (var sample in e["events"])
        {
            double ms = (double)sample["time"] * 1000;
            switch ((string)sample["kind"])
            {
                case "start": bandwidth.DownloadStarted(ms); break;
                case "bytes": bandwidth.BytesDelivered((long)sample["bytes"]); break;
                case "finish": bandwidth.DownloadFinished(ms, 2000); break;
                default: throw new InvalidDataException("Unknown bandwidth event");
            }
        }
        foreach (var ready in e["bufferEvents"])
        {
            if ((string)ready["kind"] == "ready")
                selector.Buffers.Get((string)ready["name"]).Add(2);
            else if ((string)ready["kind"] == "policy")
                selector.Buffers.ApplyBandwidthDeficitPolicy(ready["frozen"].ToObject<string[]>());
            else
                foreach (var state in selector.Buffers.Buffers.Values)
                    state.Consume((float)ready["seconds"]);
        }
        float safe = (float)(bandwidth.EstimatedMbps * (float)e["safety"]);
        float budget = (bool)e["useRemaining"]
            ? TransferReservation.AvailableMbps(safe, (long)e["outstandingBytes"], 2)
            : safe / (1 + (int)e["active"]);
        if ((bool?)e["budgetOnly"] == true)
        {
            Console.WriteLine(JsonConvert.SerializeObject(new {budget}));
            continue;
        }
        var menu = e["manifest"].ToObject<StreamManifest>();
        var priorities = menu.Objects.ToDictionary(pair => pair.Key, pair => {
            var b = selector.Buffers.Get(pair.Key);
            return pair.Value.Weight * 1000000.0 + (b.HasPlayableContent ? 0 : 200000)
                + (b.Level < 0.1f ? 100000 : 0);
        });
        var pick = menu.Type == "meshreduce" ? selector.SelectMeshReduce(menu, budget)
            : selector.Select(menu, budget);
        Console.WriteLine(JsonConvert.SerializeObject(new {
            estimate = bandwidth.EstimatedMbps, safe, budget, priorities,
            chosen = pick.Combo.ToDictionary(pair => pair.Key, pair => pair.Value.Id),
            frozen = pick.Skipped.Where(s => s.Frozen && s.Reason == ObjectBuffer.BandwidthDeficitPolicyReason)
                .Select(s => s.ObjectName).ToArray(),
            selectedMbps = pick.TotalBitrate
        }));
    }
    return;
}

// Run the Quest selector with the recorded request budgets and buffer levels.
// Each replay instance evolves its own representation-switch history.
var abr = new MckpAbr();
var results = new List<object>();
foreach (var entry in JArray.Parse(File.ReadAllText(args[0])))
{
    var manifest = entry["manifest"].ToObject<StreamManifest>();
    var selection = entry["selection"];
    foreach (var item in (JObject)selection["bufferLevels"])
    {
        var buffer = abr.Buffers.Get(item.Key);
        buffer.Consume(buffer.Level);
        buffer.Add((float)item.Value);
    }
    var result = abr.Select(manifest, (float)selection["bitrateBudget"]);
    bool skipped = (bool?)selection["clientOverloadSkip"] == true;
    results.Add(new {
        segment = manifest.Segment.T,
        selected = skipped ? new Dictionary<string, string>() : result.Combo.ToDictionary(kv => kv.Key, kv => kv.Value.Id),
        selectedMbps = skipped ? 0 : result.TotalBitrate
    });
}
Console.WriteLine(JsonConvert.SerializeObject(results));
