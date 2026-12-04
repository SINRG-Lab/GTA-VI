// calculate-qoe-per-object.js - QoE with Per-Object Stall Penalties
const fs = require('fs');

const QOE_WEIGHTS = {
    w1: 0.8469,      // Quality
    w2: -28.7959,    // Stall penalty (global)
    w3: 0.2979,      // Quality increase bonus
    w4: -1.0610,     // Quality decrease penalty
    w6: -15.0        // Per-object stall penalty (new)
};

const VERSION_QUALITY_MAP = {
    'v1': 35, 'v2': 45, 'v3': 55, 'v4': 65,
    'v5': 72, 'v6': 78, 'v7': 83, 'v8': 88
};

function getQualityFromRepId(repId) {
    // Try direct version mapping first
    if (VERSION_QUALITY_MAP[repId]) {
        return VERSION_QUALITY_MAP[repId];
    }
    // Otherwise use predicted quality from the object data
    return null;
}

function calculatePerObjectQoE(metricsFile) {
    const metrics = JSON.parse(fs.readFileSync(metricsFile, 'utf8'));
    const segments = metrics.segments;
    
    if (!segments || segments.length === 0) {
        return { qoe: 0, components: {} };
    }
    
    let totalQuality = 0;
    let qualityIncreases = 0;
    let qualityDecreases = 0;
    let totalBytesTransferred = 0;
    
    // Per-object tracking
    const objectStats = {};
    let totalObjectStallPenalty = 0;
    
    // Track objects across segments
    const prevObjectQualities = {};
    
    segments.forEach((seg, i) => {
        totalBytesTransferred += seg.size || 0;
        
        if (seg.objectQualities && seg.objectQualities.length > 0) {
            let segmentQuality = 0;
            let totalWeight = 0;
            
            seg.objectQualities.forEach(obj => {
                const objName = obj.objectName || `obj_${obj.objectId}`;
                const quality = obj.quality || getQualityFromRepId(obj.version) || 50;
                const priority = obj.priority || 3;
                const inFOV = obj.inFOV !== false;
                const bufferState = obj.bufferState || 'OK';
                const bufferLevel = obj.bufferLevel ?? 5;
                
                // Initialize object stats
                if (!objectStats[objName]) {
                    objectStats[objName] = {
                        totalQuality: 0,
                        segments: 0,
                        missingSegments: 0,
                        totalStallTime: 0,
                        qualitySwitches: 0,
                        avgPriority: 0
                    };
                }
                
                objectStats[objName].segments++;
                objectStats[objName].totalQuality += quality;
                objectStats[objName].avgPriority += priority;
                
                // Weight by priority and FOV
                const weight = inFOV ? (priority / 5.0) : 0.1;
                segmentQuality += quality * weight;
                totalWeight += weight;
                
                // Per-object stall penalty
                if (bufferState === 'MISSING') {
                    objectStats[objName].missingSegments++;
                    // Weighted penalty: high-priority missing objects hurt more
                    const stallPenalty = weight * 1.0; // 1.0 per missing segment
                    totalObjectStallPenalty += stallPenalty;
                } else if (bufferState === 'FROZEN') {
                    // Deliberate bandwidth-deficit freeze: object shows its
                    // last frame. Penalized lighter than a hard stall
                    // (mirrors the client ABR's STALL_COSTS FROZEN=0.3).
                    objectStats[objName].frozenSegments = (objectStats[objName].frozenSegments || 0) + 1;
                    totalObjectStallPenalty += weight * 0.3;
                }
                
                
                // Quality switching per object
                if (prevObjectQualities[objName] !== undefined) {
                    const diff = quality - prevObjectQualities[objName];
                    if (Math.abs(diff) > 5) { // Significant switch
                        objectStats[objName].qualitySwitches++;
                        if (diff > 0) qualityIncreases += diff * weight;
                        if (diff < 0) qualityDecreases += Math.abs(diff) * weight;
                    }
                }
                prevObjectQualities[objName] = quality;
            });
            
            const avgSegmentQuality = totalWeight > 0 ? segmentQuality / totalWeight : 0;
            totalQuality += avgSegmentQuality;
        }
    });
    
    const N = segments.length;
    const avgQuality = totalQuality / N;
    
    // Global stall calculation
    let totalGlobalStall = 0;
    if (metrics.stalls) {
        totalGlobalStall = metrics.stalls.reduce((sum, s) => sum + (s.duration || 0), 0) / 1000;
    }
    if (metrics.summary?.totalStallDuration) {
        totalGlobalStall = metrics.summary.totalStallDuration / 1000;
    }
    
    // Calculate QoE
    const qoe = (
        QOE_WEIGHTS.w1 * avgQuality +
        QOE_WEIGHTS.w2 * (totalGlobalStall / N) +
        QOE_WEIGHTS.w3 * (qualityIncreases / N) +
        QOE_WEIGHTS.w4 * (qualityDecreases / N) +
        QOE_WEIGHTS.w6 * (totalObjectStallPenalty / N)
    );
    
    // Finalize object stats
    for (const stats of Object.values(objectStats)) {
        stats.avgQuality = stats.totalQuality / stats.segments;
        stats.avgPriority = stats.avgPriority / stats.segments;
        stats.stallRatio = stats.missingSegments / stats.segments;
    }
    
    // Calculate per-object QoE contribution
    const objectQoE = {};
    for (const [objName, stats] of Object.entries(objectStats)) {
        const objQoe = (
            QOE_WEIGHTS.w1 * stats.avgQuality -
            15.0 * stats.stallRatio * stats.avgPriority
        );
        objectQoE[objName] = {
            qoe: objQoe,
            avgQuality: stats.avgQuality,
            stallRatio: stats.stallRatio,
            qualitySwitches: stats.qualitySwitches
        };
    }
    
    return {
        qoe,
        components: {
            avgQuality,
            globalStallPenalty: QOE_WEIGHTS.w2 * (totalGlobalStall / N),
            perObjectStallPenalty: QOE_WEIGHTS.w6 * (totalObjectStallPenalty / N),
            totalGlobalStall,
            qualityIncreases: qualityIncreases / N,
            qualityDecreases: qualityDecreases / N,
            totalObjectStallPenalty: totalObjectStallPenalty / N
        },
        perObject: objectQoE,
        objectStats,
        summary: {
            ...metrics.summary,
            totalDataMB: (totalBytesTransferred / (1024 * 1024)).toFixed(2),
            avgSegmentSizeMB: (totalBytesTransferred / N / (1024 * 1024)).toFixed(2),
            totalDataGB: (totalBytesTransferred / (1024 * 1024 * 1024)).toFixed(3)
        },
        bufferAnalysis: analyzeBufferHistory(metrics.bufferHistory)
    };
}

function analyzeBufferHistory(bufferHistory) {
    if (!bufferHistory || bufferHistory.length === 0) {
        return null;
    }
    
    const avgMinBuffer = bufferHistory.reduce((sum, b) => sum + b.minLevel, 0) / bufferHistory.length;
    const avgAvgBuffer = bufferHistory.reduce((sum, b) => sum + b.avgLevel, 0) / bufferHistory.length;
    const totalMissingTime = bufferHistory.filter(b => b.missingCount > 0).length;
    
    // Per-object buffer analysis. Snapshots from older runs carry no per-object
    // breakdown at all; iterating it unguarded threw
    // "snapshot.objects is not iterable" for every run past segment 0, which is
    // why no *_qoe.txt was ever produced. The key is objectName (the buffer
    // manager's field), not name.
    const objectBufferStats = {};
    for (const snapshot of bufferHistory) {
        for (const obj of snapshot.objects || []) {
            const objName = obj.objectName || obj.name;
            if (!objName) continue;
            if (!objectBufferStats[objName]) {
                objectBufferStats[objName] = {
                    levels: [],
                    missingCount: 0
                };
            }
            objectBufferStats[objName].levels.push(obj.level);
            if (obj.state === 'MISSING') {
                objectBufferStats[objName].missingCount++;
            }
        }
    }
    
    const perObjectAnalysis = {};
    for (const [name, stats] of Object.entries(objectBufferStats)) {
        perObjectAnalysis[name] = {
            avgLevel: stats.levels.reduce((a, b) => a + b, 0) / stats.levels.length,
            minLevel: Math.min(...stats.levels),
            maxLevel: Math.max(...stats.levels),
            missingRatio: stats.missingCount / stats.levels.length
        };
    }
    
    return {
        avgMinBuffer,
        avgAvgBuffer,
        totalMissingSnapshots: totalMissingTime,
        snapshotCount: bufferHistory.length,
        perObject: perObjectAnalysis
    };
}

module.exports = { calculatePerObjectQoE };

if (require.main === module) {
    if (process.argv.length < 3) {
        console.log('Usage: node calculate-qoe-per-object.js <metrics-file>');
        process.exit(1);
    }
    
    const metricsFile = process.argv[2];
    
    if (!fs.existsSync(metricsFile)) {
        console.error(` Metrics file not found: ${metricsFile}`);
        process.exit(1);
    }
    
    const result = calculatePerObjectQoE(metricsFile);
    
    console.log('\n Per-Object Buffer QoE Results');
    console.log('═'.repeat(70));
    console.log(`QoE Score:                ${result.qoe.toFixed(2)}`);
    console.log(`Avg Quality:              ${result.components.avgQuality.toFixed(2)}`);
    console.log(`Global Stall Penalty:     ${result.components.globalStallPenalty.toFixed(2)}`);
    console.log(`Per-Object Stall Penalty: ${result.components.perObjectStallPenalty.toFixed(2)}`);
    console.log(`Total Global Stall:       ${result.components.totalGlobalStall.toFixed(2)}s`);
    console.log(`Quality Increases:        ${result.components.qualityIncreases.toFixed(2)}`);
    console.log(`Quality Decreases:        ${result.components.qualityDecreases.toFixed(2)}`);
    console.log('─'.repeat(70));
    console.log(`Segments:                 ${result.summary.totalSegments}`);
    console.log(`Rebuffers:                ${result.summary.rebuffers}`);
    console.log(`Total Data:               ${result.summary.totalDataGB} GB`);
    
    if (result.bufferAnalysis) {
        console.log('─'.repeat(70));
        console.log('Buffer Analysis:');
        console.log(`  Avg Min Buffer:         ${result.bufferAnalysis.avgMinBuffer.toFixed(2)}s`);
        console.log(`  Avg Avg Buffer:         ${result.bufferAnalysis.avgAvgBuffer.toFixed(2)}s`);
        console.log(`  Missing Snapshots:      ${result.bufferAnalysis.totalMissingSnapshots}/${result.bufferAnalysis.snapshotCount}`);
    }
    
    console.log('─'.repeat(70));
    console.log('Per-Object Summary:');
    for (const [objName, stats] of Object.entries(result.objectStats)) {
        const stallPct = (stats.stallRatio * 100).toFixed(1);
        console.log(`  ${objName.padEnd(20)} Q:${stats.avgQuality.toFixed(1)} | Stall:${stallPct}% | Switches:${stats.qualitySwitches}`);
    }
    console.log('═'.repeat(70));
}