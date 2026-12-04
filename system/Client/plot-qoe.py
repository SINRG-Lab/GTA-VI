#!/usr/bin/env python3
# plot-qoe.py - MCKP ABR Results Plotting
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys

TRACES = ['lte', 'amazonfcc', 'cascade-5', 'cascade-20', 'good-wifi', 'poor-wifi']

QOE_WEIGHTS = {
    'w1': 0.8469,      # Quality
    'w2': -28.7959,    # Stall penalty
    'w3': 0.2979,      # Quality increase bonus
    'w4': -1.0610,     # Quality decrease penalty
    'w6': -15.0        # Per-object stall penalty
}

def ensure_results_dir():
    results_dir = Path('results')
    try:
        results_dir.mkdir(exist_ok=True)
    except PermissionError:
        print("Permission denied on results/")
        sys.exit(1)

def load_results():
    """Load all MCKP results"""
    results = {}
    results_dir = Path('results')
    
    for trace in TRACES:
        json_file = results_dir / f'{trace}_mckp.json'
        if json_file.exists():
            try:
                with open(json_file) as f:
                    results[trace] = json.load(f)
                print(f"   Loaded {trace}_mckp.json")
            except Exception as e:
                print(f"   Error loading {json_file}: {e}")
        else:
            print(f"   Not found: {json_file}")
    
    return results

def calculate_per_segment_qoe(metrics):
    """Calculate QoE for each segment"""
    segments = metrics.get('segments', [])
    
    if not segments:
        return []
    
    segment_qoes = []
    prev_qualities = {}
    
    for i, seg in enumerate(segments):
        obj_qualities = seg.get('objectQualities', [])
        if not obj_qualities:
            continue
        
        # Weighted average quality
        total_quality = 0
        total_weight = 0
        quality_increase = 0
        quality_decrease = 0
        
        for obj in obj_qualities:
            quality = obj.get('quality', 50)
            priority = obj.get('priority', 3)
            in_fov = obj.get('inFOV', True)
            obj_name = obj.get('objectName', '')
            
            weight = priority / 5.0 if in_fov else 0.1
            total_quality += quality * weight
            total_weight += weight
            
            # Quality switching
            if obj_name in prev_qualities:
                diff = quality - prev_qualities[obj_name]
                if diff > 5:
                    quality_increase += diff * weight
                elif diff < -5:
                    quality_decrease += abs(diff) * weight
            prev_qualities[obj_name] = quality
        
        avg_quality = total_quality / total_weight if total_weight > 0 else 0
        
        # Stall penalty from buffer state, normalized by the segment's object count
        missing_count = seg.get('missingCount', 0)
        n_objects = max(len(obj_qualities), 1)
        stall_penalty = QOE_WEIGHTS['w6'] * (missing_count / n_objects)
        
        seg_qoe = (
            QOE_WEIGHTS['w1'] * avg_quality +
            QOE_WEIGHTS['w3'] * quality_increase +
            QOE_WEIGHTS['w4'] * quality_decrease +
            stall_penalty
        )
        segment_qoes.append(seg_qoe)
    
    return segment_qoes

def plot_qoe_comparison():
    """Bar chart comparing QoE across traces"""
    results = load_results()
    
    if not results:
        print("No results found")
        return
    
    traces_found = [t for t in TRACES if t in results]
    qoe_means = []
    qoe_stds = []
    
    for trace in traces_found:
        seg_qoes = calculate_per_segment_qoe(results[trace])
        if seg_qoes:
            qoe_means.append(np.mean(seg_qoes))
            qoe_stds.append(np.std(seg_qoes))
        else:
            qoe_means.append(0)
            qoe_stds.append(0)
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    x = np.arange(len(traces_found))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(traces_found)))
    
    bars = ax.bar(x, qoe_means, yerr=qoe_stds, capsize=10,
                  color=colors, edgecolor='black', linewidth=1.5,
                  error_kw={'linewidth': 2, 'ecolor': 'black', 'capthick': 2})
    
    # Add value labels
    for bar, mean in zip(bars, qoe_means):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{mean:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_xlabel('Network Trace', fontsize=13, fontweight='bold')
    ax.set_ylabel('QoE Score', fontsize=13, fontweight='bold')
    ax.set_title('Quality of Experience - MCKP ABR', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace('-', '\n') for t in traces_found], fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig('results/qoe_comparison.png', dpi=300)
    print("Saved: results/qoe_comparison.png")
    plt.close()

def plot_bandwidth_quality_timeline(trace='lte'):
    """Plot bandwidth, quality, and buffer over time for a single trace"""
    results = load_results()
    
    if trace not in results:
        print(f"No results for {trace}")
        return
    
    metrics = results[trace]
    segments = metrics.get('segments', [])
    
    if not segments:
        print(f"No segments for {trace}")
        return
    
    times = [s['timestamp'] / 1000 for s in segments]
    download_speeds = [s.get('downloadSpeed', 0) for s in segments]
    budgets = [s.get('budget', 0) for s in segments]
    selected_bitrates = [s.get('selectedBitrate', 0) for s in segments]
    min_buffer = [s.get('minBufferLevel', 0) for s in segments]
    missing_counts = [s.get('missingCount', 0) for s in segments]
    
    # Calculate average quality per segment
    avg_qualities = []
    for seg in segments:
        objs = seg.get('objectQualities', [])
        if objs:
            avg_q = np.mean([o.get('quality', 0) for o in objs])
            avg_qualities.append(avg_q)
        else:
            avg_qualities.append(0)
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    fig.suptitle(f'MCKP ABR Performance: {trace}', fontsize=16, fontweight='bold')
    
    # Plot 1: Bandwidth
    ax1 = axes[0]
    ax1.plot(times, download_speeds, 'b-', linewidth=2, label='Download Speed', alpha=0.8)
    ax1.plot(times, budgets, 'g--', linewidth=1.5, label='Budget', alpha=0.7)
    ax1.plot(times, selected_bitrates, 'r:', linewidth=1.5, label='Selected Bitrate', alpha=0.7)
    ax1.set_ylabel('Mbps', fontsize=11, fontweight='bold')
    ax1.set_title('Bandwidth & Selection', fontsize=12, fontweight='bold', loc='left')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(alpha=0.3)
    ax1.set_ylim(bottom=0)
    
    # Plot 2: Quality
    ax2 = axes[1]
    ax2.plot(times, avg_qualities, 'purple', linewidth=2)
    ax2.fill_between(times, 0, avg_qualities, alpha=0.3, color='purple')
    ax2.set_ylabel('Quality', fontsize=11, fontweight='bold')
    ax2.set_title('Average Quality Score', fontsize=12, fontweight='bold', loc='left')
    ax2.grid(alpha=0.3)
    ax2.set_ylim(0, 100)
    
    # Plot 3: Buffer Level
    ax3 = axes[2]
    ax3.plot(times, min_buffer, 'orange', linewidth=2)
    ax3.fill_between(times, 0, min_buffer, alpha=0.3, color='orange')
    ax3.axhline(2, color='red', linestyle='--', alpha=0.5, label='Critical (2s)')
    ax3.set_ylabel('Seconds', fontsize=11, fontweight='bold')
    ax3.set_title('Minimum Buffer Level', fontsize=12, fontweight='bold', loc='left')
    ax3.legend(loc='upper right', fontsize=9)
    ax3.grid(alpha=0.3)
    
    # Plot 4: Missing Objects
    ax4 = axes[3]
    ax4.bar(times, missing_counts, width=0.8, color='red', alpha=0.7)
    ax4.set_ylabel('Count', fontsize=11, fontweight='bold')
    ax4.set_xlabel('Time (seconds)', fontsize=11, fontweight='bold')
    ax4.set_title('Missing Objects (Stalls)', fontsize=12, fontweight='bold', loc='left')
    ax4.grid(alpha=0.3)
    ax4.set_ylim(0, 5)
    
    plt.tight_layout()
    plt.savefig(f'results/timeline_{trace}.png', dpi=300)
    print(f"Saved: results/timeline_{trace}.png")
    plt.close()

def plot_bitrate_distribution():
    """Plot bitrate selection distribution across all traces"""
    results = load_results()
    
    if not results:
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, trace in enumerate(TRACES):
        if trace not in results:
            axes[idx].text(0.5, 0.5, f'No data for {trace}', ha='center', va='center')
            axes[idx].set_title(trace)
            continue
        
        counts = results[trace].get('bitrateRequestCounts', {})
        if not counts:
            axes[idx].text(0.5, 0.5, 'No bitrate data', ha='center', va='center')
            axes[idx].set_title(trace)
            continue
        
        # Sort by representation name
        sorted_items = sorted(counts.items(), key=lambda x: x[0])
        reps = [item[0][:15] + '...' if len(item[0]) > 15 else item[0] for item in sorted_items]
        values = [item[1] for item in sorted_items]
        
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(reps)))
        axes[idx].barh(reps, values, color=colors)
        axes[idx].set_xlabel('Count')
        axes[idx].set_title(trace.replace('-', ' ').title(), fontweight='bold')
        axes[idx].grid(axis='x', alpha=0.3)
    
    plt.suptitle('Bitrate Selection Distribution by Trace', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/bitrate_distribution.png', dpi=300)
    print("Saved: results/bitrate_distribution.png")
    plt.close()

def plot_per_object_quality(trace='lte'):
    """Heatmap of quality per object over time"""
    results = load_results()
    
    if trace not in results:
        return
    
    segments = results[trace].get('segments', [])
    if not segments:
        return
    
    # Get object names from first segment
    first_objs = segments[0].get('objectQualities', [])
    if not first_objs:
        return
    
    obj_names = [o.get('objectName', f'obj_{i}') for i, o in enumerate(first_objs)]
    n_objects = len(obj_names)
    n_segments = len(segments)
    
    quality_matrix = np.zeros((n_objects, n_segments))
    
    for seg_idx, seg in enumerate(segments):
        for obj in seg.get('objectQualities', []):
            obj_name = obj.get('objectName', '')
            if obj_name in obj_names:
                obj_idx = obj_names.index(obj_name)
                quality_matrix[obj_idx, seg_idx] = obj.get('quality', 0)
    
    fig, ax = plt.subplots(figsize=(16, 6))
    
    im = ax.imshow(quality_matrix, aspect='auto', cmap='RdYlGn', 
                   interpolation='nearest', vmin=20, vmax=50)
    
    ax.set_yticks(range(n_objects))
    ax.set_yticklabels(obj_names)
    ax.set_xlabel('Segment', fontsize=12, fontweight='bold')
    ax.set_ylabel('Object', fontsize=12, fontweight='bold')
    ax.set_title(f'Per-Object Quality Over Time: {trace}', fontsize=14, fontweight='bold')
    
    plt.colorbar(im, ax=ax, label='Quality Score')
    plt.tight_layout()
    plt.savefig(f'results/object_quality_{trace}.png', dpi=300)
    print(f"Saved: results/object_quality_{trace}.png")
    plt.close()

def plot_summary_stats():
    """Summary statistics table as image"""
    results = load_results()
    
    if not results:
        return
    
    data = []
    for trace in TRACES:
        if trace not in results:
            continue
        
        m = results[trace]
        summary = m.get('summary', {})
        segments = m.get('segments', [])
        
        avg_quality = np.mean([
            np.mean([o.get('quality', 0) for o in s.get('objectQualities', [])])
            for s in segments if s.get('objectQualities')
        ]) if segments else 0
        
        avg_speed = np.mean([s.get('downloadSpeed', 0) for s in segments]) if segments else 0
        
        qoe_scores = calculate_per_segment_qoe(m)
        avg_qoe = np.mean(qoe_scores) if qoe_scores else 0
        
        data.append({
            'Trace': trace,
            'Segments': summary.get('totalSegments', 0),
            'Rebuffers': summary.get('rebuffers', 0),
            'Stall Time (s)': summary.get('totalStallDuration', 0) / 1000,
            'Avg Quality': avg_quality,
            'Avg Speed (Mbps)': avg_speed,
            'QoE': avg_qoe
        })
    
    if not data:
        return
    
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.axis('off')
    
    columns = list(data[0].keys())
    cell_text = [[f"{row[col]:.2f}" if isinstance(row[col], float) else str(row[col]) 
                  for col in columns] for row in data]
    
    table = ax.table(cellText=cell_text, colLabels=columns, loc='center',
                     cellLoc='center', colColours=['#4CAF50']*len(columns))
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)
    
    plt.title('MCKP ABR Performance Summary', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('results/summary_table.png', dpi=300, bbox_inches='tight')
    print("Saved: results/summary_table.png")
    plt.close()

if __name__ == '__main__':
    ensure_results_dir()
    
    print("\nGenerating MCKP ABR plots...\n")
    print("Loading results:")
    
    results = load_results()
    
    if not results:
        print("\nNo results found!")
        print("Run experiments first: sudo ./run-client-experiments.sh")
        sys.exit(1)
    
    print(f"\nGenerating plots for {len(results)} traces...\n")
    
    # Generate all plots
    plot_qoe_comparison()
    plot_bitrate_distribution()
    plot_summary_stats()
    
    # Generate per-trace plots
    for trace in TRACES:
        if trace in results:
            plot_bandwidth_quality_timeline(trace)
            plot_per_object_quality(trace)
    
    print("\nAll plots generated!")
    print("\nFiles created in results/:")
    print("   - qoe_comparison.png")
    print("   - bitrate_distribution.png")
    print("   - summary_table.png")
    print("   - timeline_<trace>.png (per trace)")
    print("   - object_quality_<trace>.png (per trace)")
    print("\nView: open results/*.png")