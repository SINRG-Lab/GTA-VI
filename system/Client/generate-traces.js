// generate-traces.js - 
const fs = require('fs');
const path = require('path');

const TRACES_DIR = path.join(__dirname, 'traces');
const SCALE_FACTOR = 25;

if (!fs.existsSync(TRACES_DIR)) {
    fs.mkdirSync(TRACES_DIR);
}

function generateLTETrace() {
    let trace = 'time,bandwidth\n';
    for (let t = 0; t < 180; t++) {
        const base = 3.5;
        const variation = Math.sin(t / 10) * 1.5 + Math.random() * 0.5;
        const bandwidth = Math.max(1, Math.min(6, base + variation)) * SCALE_FACTOR;
        trace += `${t},${bandwidth.toFixed(2)}\n`;
    }
    fs.writeFileSync(path.join(TRACES_DIR, 'lte.csv'), trace);
    console.log('Generated lte.csv (10-60 Mbps)');
}

function generateCascade5Trace() {
    let trace = 'time,bandwidth\n';
    const levels = [0.5, 1, 2, 4, 7].map(x => x * SCALE_FACTOR);
    let levelIndex = 0;

    for (let t = 0; t < 180; t++) {
        if (t % 5 === 0 && t > 0) {
            levelIndex = (levelIndex + 1) % levels.length;
        }
        trace += `${t},${levels[levelIndex]}\n`;
    }
    fs.writeFileSync(path.join(TRACES_DIR, 'cascade-5.csv'), trace);
    console.log('Generated cascade-5.csv (5, 10, 20, 40, 70 Mbps steps)');
}

function generateCascade20Trace() {
    let trace = 'time,bandwidth\n';
    const levels = [0.5, 1, 2, 4, 7].map(x => x * SCALE_FACTOR);
    let levelIndex = 0;

    for (let t = 0; t < 180; t++) {
        if (t % 20 === 0 && t > 0) {
            levelIndex = (levelIndex + 1) % levels.length;
        }
        trace += `${t},${levels[levelIndex]}\n`;
    }
    fs.writeFileSync(path.join(TRACES_DIR, 'cascade-20.csv'), trace);
    console.log('Generated cascade-20.csv (5, 10, 20, 40, 70 Mbps steps)');
}

function generateGoodWiFiTrace() {
    let trace = 'time,bandwidth\n';
    for (let t = 0; t < 180; t++) {
        const bandwidth = (50 + Math.random() * 5) * SCALE_FACTOR;
        trace += `${t},${bandwidth.toFixed(2)}\n`;
    }
    fs.writeFileSync(path.join(TRACES_DIR, 'good-wifi.csv'), trace);
    console.log('Generated good-wifi.csv (500-550 Mbps)');
}

function generatePoorWiFiTrace() {
    let trace = 'time,bandwidth\n';
    for (let t = 0; t < 180; t++) {
        let bandwidth;
        if (t % 30 < 25) {
            bandwidth = (2 + Math.random() * 1) * SCALE_FACTOR;
        } else {
            bandwidth = (0.5 + Math.random() * 0.5) * SCALE_FACTOR;
        }
        trace += `${t},${bandwidth.toFixed(2)}\n`;
    }
    fs.writeFileSync(path.join(TRACES_DIR, 'poor-wifi.csv'), trace);
    console.log('Generated poor-wifi.csv (5-30 Mbps with drops)');
}

function generateAmazonFCCTrace() {
    let trace = 'time,bandwidth\n';

    let baseline = 4.5 * SCALE_FACTOR; // ~45 Mbps average

    for (let t = 0; t < 180; t++) {
        const slowVariation = Math.sin(t / 20) * 1.5 * SCALE_FACTOR;
        const mediumVariation = Math.sin(t / 8) * 0.8 * SCALE_FACTOR;
        const fastVariation = (Math.random() - 0.5) * 0.5 * SCALE_FACTOR;

        let dropFactor = 1.0;
        if (Math.random() < 0.05) {
            dropFactor = 0.3 + Math.random() * 0.4;
        }

        let bandwidth = baseline + slowVariation + mediumVariation + fastVariation;
        bandwidth = bandwidth * dropFactor;

        bandwidth = Math.max(5, Math.min(80, bandwidth));

        trace += `${t},${bandwidth.toFixed(2)}\n`;
    }

    fs.writeFileSync(path.join(TRACES_DIR, 'amazonfcc.csv'), trace);
    console.log('Generated amazonfcc.csv (5-80 Mbps residential)');
}

console.log(`Generating network traces (${SCALE_FACTOR}x scaled)`);
generateLTETrace();
generateAmazonFCCTrace();
generateCascade5Trace();
generateCascade20Trace();
generateGoodWiFiTrace();
generatePoorWiFiTrace();
console.log('All traces generated in traces/ directory');

// Print summary
console.log('Trace summary:');
console.log('═'.repeat(60));
console.log('Trace         | Bandwidth Range');
console.log('═'.repeat(60));
console.log('lte           | 10-60 Mbps (variable)');
console.log('amazonfcc     | 5-80 Mbps (residential with drops)');
console.log('cascade-5     | 5→10→20→40→70 Mbps (5s steps)');
console.log('cascade-20    | 5→10→20→40→70 Mbps (20s steps)');
console.log('good-wifi     | 500-550 Mbps (stable high)');
console.log('poor-wifi     | 5-30 Mbps (with drops)');
console.log('═'.repeat(60));