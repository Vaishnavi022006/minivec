import matplotlib.pyplot as plt

# Your verified SIFT1M benchmark results (k=10, 1M base vectors, nlist=256)
ivf_flat_nprobe = [4, 8, 16, 32]
ivf_flat_recall = [0.8186, 0.9305, 0.9825, 0.9979]
ivf_flat_p50    = [0.85,   1.69,   3.38,   6.75]

ivf_sq8_nprobe  = [4, 8, 16, 32]
ivf_sq8_recall  = [0.7753, 0.8820, 0.9308, 0.9447]
ivf_sq8_p50     = [1.30,   2.56,   4.94,   9.95]

flat_recall     = 1.0000
flat_p50        = 43.83

plt.figure(figsize=(9, 5.5), dpi=150)

# Plot IVF-Flat and IVF-SQ8 curves
plt.plot(ivf_flat_p50, ivf_flat_recall, marker='o', linewidth=2.5, markersize=8,
         color='#2563eb', label='IVF-Flat (488.3 MB)')
plt.plot(ivf_sq8_p50, ivf_sq8_recall, marker='s', linewidth=2.5, markersize=8,
         color='#16a34a', label='IVF-SQ8 (122.1 MB — 4× compressed)')

# Plot Flat exact baseline point
plt.scatter([flat_p50], [flat_recall], color='#dc2626', s=120, zorder=5,
            label=f'Flat Exact Baseline ({flat_p50} ms, 1.0000)')

# Annotate nprobe values along the curves
for np, x, y in zip(ivf_flat_nprobe, ivf_flat_p50, ivf_flat_recall):
    plt.annotate(f'nprobe={np}', (x, y), textcoords="offset points", xytext=(6, -12),
                 fontsize=8.5, color='#1e40af', fontweight='bold')

for np, x, y in zip(ivf_sq8_nprobe, ivf_sq8_p50, ivf_sq8_recall):
    plt.annotate(f'nprobe={np}', (x, y), textcoords="offset points", xytext=(6, 6),
                 fontsize=8.5, color='#15803d', fontweight='bold')

plt.title('MiniVec — SIFT1M Recall@10 vs. p50 Query Latency (1M 128-D Vectors)',
          fontsize=12.5, fontweight='bold', pad=12)
plt.xlabel('p50 Latency (ms / query) — Lower is Faster', fontsize=10.5)
plt.ylabel('Tie-Aware Recall@10 — Higher is More Accurate', fontsize=10.5)
plt.ylim(0.74, 1.02)
plt.xlim(0, 48)
plt.grid(True, linestyle='--', alpha=0.45)
plt.legend(loc='lower right', frameon=True, fontsize=9.5)

plt.tight_layout()
plt.savefig('benchmark.png')
print("Saved benchmark.png successfully!")
