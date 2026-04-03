"""
Visualization Script for Capstone Demo Presentation
Generates publication-quality maps and charts.

Produces:
  1. Map of Costa Rica with grid cells colored by species richness
  2. Satellite image mosaic (Red, NIR, NDVI)
  3. Climate variable maps
  4. Data pipeline summary figure
  5. Correlation heatmap

Author: Uday Agrawal
Project: Multimodal Biodiversity Estimation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
from pathlib import Path

# Better looking plots
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'sans-serif',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': False,
    'figure.dpi': 150,
})

PROCESSED_DIR = Path("data/processed")
OUTPUT_DIR = Path("presentation_figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Load All Data
# ============================================================
print("Loading data...")

# Grid cells
grid_cells = pd.read_csv(PROCESSED_DIR / "costa_rica_grid_cells.csv")

# Climate data
climate_raw = pd.read_csv(PROCESSED_DIR / "climate_raw.csv")

# Satellite patches
sat_data = np.load(PROCESSED_DIR / "satellite_patches.npz")
sat_patches = sat_data['patches']      # (102, 3, 64, 64)
sat_cell_ids = sat_data['cell_ids']    # (102,)

print(f"Grid cells: {len(grid_cells)}")
print(f"Climate cells: {len(climate_raw)}")
print(f"Satellite patches: {sat_patches.shape}")

# Merge grid cells with climate
merged = grid_cells.merge(climate_raw, on='cell_id', how='inner')
print(f"Merged cells (all 3 data sources): {len(merged)}")

# ============================================================
# FIGURE 1: Costa Rica Biodiversity Map
# ============================================================
print("\nGenerating Figure 1: Biodiversity Map...")

fig, ax = plt.subplots(1, 1, figsize=(12, 8))

# Draw grid cell boundaries
GRID_RES = 0.25
for _, row in grid_cells.iterrows():
    rect = Rectangle(
        (row['grid_lon'], row['grid_lat']),
        GRID_RES, GRID_RES,
        linewidth=0.5, edgecolor='gray', facecolor='none', alpha=0.3
    )
    ax.add_patch(rect)

# Plot cells colored by richness
sc = ax.scatter(
    grid_cells['center_lon'], grid_cells['center_lat'],
    c=grid_cells['species_richness'], cmap='YlOrRd',
    s=120, edgecolors='black', linewidth=0.8, zorder=5
)

cbar = plt.colorbar(sc, ax=ax, shrink=0.8, pad=0.02)
cbar.set_label('Species Richness (unique species per cell)', fontsize=12)

ax.set_xlabel('Longitude (°W)', fontsize=13)
ax.set_ylabel('Latitude (°N)', fontsize=13)
ax.set_title('Costa Rica — Observed Species Richness per Grid Cell\n'
             f'(0.25° grid, {len(grid_cells)} cells, GBIF 2015-2024)',
             fontsize=14, fontweight='bold')

# Add text annotations for highest richness cells
top3 = grid_cells.nlargest(3, 'species_richness')
for _, row in top3.iterrows():
    ax.annotate(
        f"{row['species_richness']:,} species",
        xy=(row['center_lon'], row['center_lat']),
        xytext=(10, 10), textcoords='offset points',
        fontsize=9, fontweight='bold',
        arrowprops=dict(arrowstyle='->', color='black', lw=1),
        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8)
    )

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig1_biodiversity_map.png", dpi=200, bbox_inches='tight')
plt.close()
print("  Saved: fig1_biodiversity_map.png")


# ============================================================
# FIGURE 2: Satellite Image Samples
# ============================================================
print("Generating Figure 2: Satellite Samples...")

# Pick 6 diverse cells (high, medium, low richness)
# Match satellite cell_ids with grid cells
sat_df = pd.DataFrame({'cell_id': sat_cell_ids})
sat_merged = sat_df.merge(grid_cells[['cell_id', 'species_richness', 'center_lat', 'center_lon']],
                          on='cell_id')

# Sort by richness and pick evenly spaced samples
sat_merged_sorted = sat_merged.sort_values('species_richness').reset_index(drop=True)
n_samples = 6
indices = np.linspace(0, len(sat_merged_sorted) - 1, n_samples, dtype=int)

fig, axes = plt.subplots(3, n_samples, figsize=(n_samples * 3, 9))

band_names = ['Red Band', 'NIR Band', 'NDVI']
cmaps = ['Reds', 'magma', 'RdYlGn']

for col, idx in enumerate(indices):
    cell_id = sat_merged_sorted.iloc[idx]['cell_id']
    richness = sat_merged_sorted.iloc[idx]['species_richness']

    # Find this cell's patch in the satellite array
    sat_idx = np.where(sat_cell_ids == cell_id)[0][0]
    patch = sat_patches[sat_idx]  # (3, 64, 64)

    for band in range(3):
        ax = axes[band, col]
        im = ax.imshow(patch[band], cmap=cmaps[band])
        ax.axis('off')

        if band == 0:
            ax.set_title(f'Richness: {richness}\n{cell_id}',
                        fontsize=10, fontweight='bold')
        if col == 0:
            ax.set_ylabel(band_names[band], fontsize=11, fontweight='bold')

plt.suptitle('Satellite Image Patches Across Richness Gradient\n'
             '(Sentinel-2 Composite, 2020-2023)',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig2_satellite_samples.png", dpi=200, bbox_inches='tight')
plt.close()
print("  Saved: fig2_satellite_samples.png")


# ============================================================
# FIGURE 3: Climate Variables Map
# ============================================================
print("Generating Figure 3: Climate Variables...")

# Merge climate with coordinates
climate_plot = climate_raw.merge(
    grid_cells[['cell_id', 'center_lat', 'center_lon']],
    on='cell_id'
)

key_vars = [
    ('bio_1', 'Annual Mean\nTemperature (°C×10)', 'RdYlBu_r'),
    ('bio_12', 'Annual\nPrecipitation (mm)', 'YlGnBu'),
    ('bio_4', 'Temperature\nSeasonality', 'PuOr'),
    ('bio_15', 'Precipitation\nSeasonality', 'BrBG'),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for idx, (var, name, cmap) in enumerate(key_vars):
    ax = axes[idx // 2, idx % 2]

    if var in climate_plot.columns:
        sc = ax.scatter(
            climate_plot['center_lon'], climate_plot['center_lat'],
            c=climate_plot[var], cmap=cmap,
            s=80, edgecolors='black', linewidth=0.3
        )
        plt.colorbar(sc, ax=ax, shrink=0.8)

    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title(name, fontsize=12, fontweight='bold')

plt.suptitle('WorldClim Bioclimatic Variables — Costa Rica',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig3_climate_maps.png", dpi=200, bbox_inches='tight')
plt.close()
print("  Saved: fig3_climate_maps.png")


# ============================================================
# FIGURE 4: Data Distribution Summary
# ============================================================
print("Generating Figure 4: Data Summary...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 4a: Species richness distribution
axes[0, 0].hist(grid_cells['species_richness'], bins=25,
                color='#2196F3', edgecolor='black', alpha=0.85)
axes[0, 0].set_xlabel('Species Richness')
axes[0, 0].set_ylabel('Number of Grid Cells')
axes[0, 0].set_title('Distribution of Species Richness')
axes[0, 0].axvline(grid_cells['species_richness'].median(), color='red',
                     linestyle='--', linewidth=2,
                     label=f"Median: {grid_cells['species_richness'].median():.0f}")
axes[0, 0].legend()

# 4b: Log richness (target variable)
axes[0, 1].hist(grid_cells['log_richness'], bins=25,
                color='#4CAF50', edgecolor='black', alpha=0.85)
axes[0, 1].set_xlabel('log(1 + Species Richness)')
axes[0, 1].set_ylabel('Number of Grid Cells')
axes[0, 1].set_title('Target Variable: Log-Transformed Richness')
axes[0, 1].axvline(grid_cells['log_richness'].mean(), color='red',
                     linestyle='--', linewidth=2,
                     label=f"Mean: {grid_cells['log_richness'].mean():.2f}")
axes[0, 1].legend()

# 4c: Richness vs Sampling Effort
axes[1, 0].scatter(grid_cells['total_records'], grid_cells['species_richness'],
                    alpha=0.6, c='#FF9800', edgecolors='black', linewidth=0.3, s=50)
axes[1, 0].set_xlabel('Total Occurrence Records (log scale)')
axes[1, 0].set_ylabel('Species Richness')
axes[1, 0].set_title('Richness vs Sampling Effort')
axes[1, 0].set_xscale('log')

# 4d: NDVI distribution across all patches
all_ndvi = sat_patches[:, 2, :, :]  # band 2 = NDVI
mean_ndvi_per_cell = np.nanmean(all_ndvi, axis=(1, 2))

axes[1, 1].hist(mean_ndvi_per_cell, bins=25,
                color='#8BC34A', edgecolor='black', alpha=0.85)
axes[1, 1].set_xlabel('Mean NDVI per Cell')
axes[1, 1].set_ylabel('Number of Grid Cells')
axes[1, 1].set_title('Vegetation Index (NDVI) Distribution')

plt.suptitle('Dataset Overview — All Modalities',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig4_data_summary.png", dpi=200, bbox_inches='tight')
plt.close()
print("  Saved: fig4_data_summary.png")


# ============================================================
# FIGURE 5: Correlation — NDVI vs Richness
# ============================================================
print("Generating Figure 5: NDVI vs Richness...")

# Match satellite data with richness
ndvi_richness = []
for i, cell_id in enumerate(sat_cell_ids):
    match = grid_cells[grid_cells['cell_id'] == cell_id]
    if len(match) > 0:
        ndvi_richness.append({
            'cell_id': cell_id,
            'mean_ndvi': np.nanmean(sat_patches[i, 2, :, :]),
            'std_ndvi': np.nanstd(sat_patches[i, 2, :, :]),
            'species_richness': match.iloc[0]['species_richness'],
            'log_richness': match.iloc[0]['log_richness'],
        })

ndvi_df = pd.DataFrame(ndvi_richness)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# NDVI vs richness
axes[0].scatter(ndvi_df['mean_ndvi'], ndvi_df['log_richness'],
                alpha=0.6, c='#2E7D32', edgecolors='black', linewidth=0.3, s=60)
axes[0].set_xlabel('Mean NDVI', fontsize=12)
axes[0].set_ylabel('log(1 + Species Richness)', fontsize=12)
axes[0].set_title('Vegetation Greenness vs Biodiversity', fontsize=13, fontweight='bold')

# Add correlation
from scipy import stats
corr, pval = stats.spearmanr(ndvi_df['mean_ndvi'], ndvi_df['log_richness'])
axes[0].text(0.05, 0.95, f'Spearman ρ = {corr:.3f}\np = {pval:.4f}',
             transform=axes[0].transAxes, fontsize=11,
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# NDVI heterogeneity vs richness
axes[1].scatter(ndvi_df['std_ndvi'], ndvi_df['log_richness'],
                alpha=0.6, c='#FF6F00', edgecolors='black', linewidth=0.3, s=60)
axes[1].set_xlabel('NDVI Standard Deviation (Heterogeneity)', fontsize=12)
axes[1].set_ylabel('log(1 + Species Richness)', fontsize=12)
axes[1].set_title('Habitat Heterogeneity vs Biodiversity', fontsize=13, fontweight='bold')

corr2, pval2 = stats.spearmanr(ndvi_df['std_ndvi'], ndvi_df['log_richness'])
axes[1].text(0.05, 0.95, f'Spearman ρ = {corr2:.3f}\np = {pval2:.4f}',
             transform=axes[1].transAxes, fontsize=11,
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.suptitle('Satellite Features vs Biodiversity — Initial Exploration',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig5_ndvi_vs_richness.png", dpi=200, bbox_inches='tight')
plt.close()
print("  Saved: fig5_ndvi_vs_richness.png")


# ============================================================
# FIGURE 6: Project Pipeline Diagram
# ============================================================
print("Generating Figure 6: Pipeline Diagram...")

fig, ax = plt.subplots(1, 1, figsize=(16, 8))
ax.set_xlim(0, 16)
ax.set_ylim(0, 8)
ax.axis('off')

# Title
ax.text(8, 7.5, 'Multimodal Deep Learning Pipeline for Biodiversity Estimation',
        ha='center', fontsize=16, fontweight='bold')

# Data sources (top row)
boxes = [
    (1.5, 5.5, 'GBIF\nSpecies\nOccurrences', '#E3F2FD', '23.9M records'),
    (6.5, 5.5, 'Sentinel-2\nSatellite\nImagery', '#E8F5E9', '102 patches'),
    (11.5, 5.5, 'WorldClim\nClimate\nData', '#FFF3E0', '19 variables'),
]

for x, y, text, color, subtitle in boxes:
    rect = plt.Rectangle((x - 1.3, y - 0.8), 2.6, 1.6,
                          facecolor=color, edgecolor='black', linewidth=2,
                          transform=ax.transData, zorder=2)
    ax.add_patch(rect)
    ax.text(x, y + 0.1, text, ha='center', va='center', fontsize=10, fontweight='bold')
    ax.text(x, y - 0.55, subtitle, ha='center', va='center', fontsize=8, color='gray')

# Processing (middle row)
proc_boxes = [
    (1.5, 3.2, 'Grid Aggregation\nSpecies Richness\nper 25km cell', '#BBDEFB'),
    (6.5, 3.2, 'CNN Encoder\n(Image Features)', '#C8E6C9'),
    (11.5, 3.2, 'MLP Encoder\n(Climate Features)', '#FFE0B2'),
]

for x, y, text, color in proc_boxes:
    rect = plt.Rectangle((x - 1.3, y - 0.7), 2.6, 1.4,
                          facecolor=color, edgecolor='black', linewidth=1.5,
                          transform=ax.transData, zorder=2)
    ax.add_patch(rect)
    ax.text(x, y, text, ha='center', va='center', fontsize=9)

# Arrows from data to processing
for x in [1.5, 6.5, 11.5]:
    ax.annotate('', xy=(x, 3.9), xytext=(x, 4.7),
                arrowprops=dict(arrowstyle='->', lw=2, color='black'))

# Fusion box
rect = plt.Rectangle((5.5, 1.0), 5, 1.2,
                      facecolor='#E1BEE7', edgecolor='black', linewidth=2,
                      transform=ax.transData, zorder=2)
ax.add_patch(rect)
ax.text(8, 1.6, 'Feature Fusion (Concatenation) → Regression Head', 
        ha='center', va='center', fontsize=11, fontweight='bold')

# Arrows to fusion
ax.annotate('', xy=(1.5, 1.6), xytext=(1.5, 2.5),
            arrowprops=dict(arrowstyle='->', lw=2, color='black'))
ax.annotate('', xy=(5.5, 1.6), xytext=(1.5, 1.6),
            arrowprops=dict(arrowstyle='->', lw=2, color='black'))

ax.annotate('', xy=(6.5, 1.6), xytext=(6.5, 2.5),
            arrowprops=dict(arrowstyle='->', lw=2, color='black'))
ax.annotate('', xy=(11.5, 1.6), xytext=(11.5, 2.5),
            arrowprops=dict(arrowstyle='->', lw=2, color='black'))
ax.annotate('', xy=(10.5, 1.6), xytext=(11.5, 1.6),
            arrowprops=dict(arrowstyle='->', lw=2, color='black'))

# Output
ax.text(8, 0.3, '↓  Predicted Species Richness (Biodiversity Proxy)  ↓',
        ha='center', fontsize=12, fontweight='bold', color='#4A148C')

# Target label
ax.annotate('Target\n(Ground Truth)', xy=(1.5, 1.0), xytext=(1.5, 2.5),
            ha='center', fontsize=9, color='red', fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig6_pipeline_diagram.png", dpi=200, bbox_inches='tight')
plt.close()
print("  Saved: fig6_pipeline_diagram.png")


# ============================================================
# FIGURE 7: Dataset Statistics Table (as image)
# ============================================================
print("Generating Figure 7: Statistics Table...")

fig, ax = plt.subplots(1, 1, figsize=(10, 5))
ax.axis('off')

table_data = [
    ['Metric', 'Value'],
    ['Study Region', 'Costa Rica (8°N-11.5°N, 82.5°W-86°W)'],
    ['Grid Resolution', '0.25° (~27.5 km)'],
    ['Total Grid Cells', str(len(grid_cells))],
    ['Cells with All Data', '102'],
    ['GBIF Records Used', '23.9 million'],
    ['Unique Species', '9,221'],
    ['Species Richness Range', f'{grid_cells["species_richness"].min()} — {grid_cells["species_richness"].max()}'],
    ['Satellite Bands', 'Red, NIR, NDVI (64×64 px)'],
    ['Satellite Period', '2020–2023 (median composite)'],
    ['Climate Variables', '19 bioclimatic (WorldClim v2)'],
    ['Target Variable', 'log(1 + species richness)'],
]

table = ax.table(
    cellText=table_data[1:],
    colLabels=table_data[0],
    cellLoc='left',
    colColours=['#1976D2', '#1976D2'],
    loc='center',
)

# Style the table
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.8)

# Header styling
for j in range(2):
    table[0, j].set_text_props(color='white', fontweight='bold')

# Alternate row colors
for i in range(1, len(table_data)):
    color = '#E3F2FD' if i % 2 == 0 else 'white'
    for j in range(2):
        table[i, j].set_facecolor(color)

ax.set_title('Dataset Summary', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig7_dataset_table.png", dpi=200, bbox_inches='tight')
plt.close()
print("  Saved: fig7_dataset_table.png")


# ============================================================
# DONE
# ============================================================
print("\n" + "=" * 60)
print("✅ ALL PRESENTATION FIGURES GENERATED")
print("=" * 60)
print(f"""
All figures saved to: {OUTPUT_DIR}/

  📊 fig1_biodiversity_map.png     — Species richness map of Costa Rica
  🛰️  fig2_satellite_samples.png    — Satellite patches across richness gradient
  🌡️  fig3_climate_maps.png         — Climate variable spatial patterns
  📈 fig4_data_summary.png         — Distribution plots for all modalities
  🔗 fig5_ndvi_vs_richness.png     — NDVI-Biodiversity correlation
  🔧 fig6_pipeline_diagram.png     — Model architecture diagram
  📋 fig7_dataset_table.png        — Dataset statistics table

Use these directly in your presentation slides!
""")