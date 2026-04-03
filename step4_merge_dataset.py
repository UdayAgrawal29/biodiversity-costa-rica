"""
Step 4 (FIXED): Merge All Data Sources into Final Dataset
- Combines: GBIF grid cells + Climate + Satellite
- FIXED: Proper stratified spatial split (70/15/15)
- Ensures val and test sets are large enough

Author: Uday Agrawal
Project: Multimodal Biodiversity Estimation

Run AFTER: step1, step2 (fixed), step3
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json

# ============================================================
# CONFIGURATION
# ============================================================

PROCESSED_DIR = Path("data/processed")
FINAL_DIR = Path("data/final")
FINAL_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42

# ============================================================
# STEP 1: Load All Data Sources
# ============================================================
print("=" * 60)
print("STEP 1: Loading All Data Sources")
print("=" * 60)

# --- GBIF Grid Cells ---
grid_cells = pd.read_csv(PROCESSED_DIR / "costa_rica_grid_cells.csv")
print(f"\n📍 GBIF Grid Cells: {len(grid_cells)}")

# --- Climate Data ---
climate_raw = pd.read_csv(PROCESSED_DIR / "climate_raw.csv")
climate_norm = pd.read_csv(PROCESSED_DIR / "climate_normalized.csv")
bio_cols = [c for c in climate_raw.columns if c.startswith('bio_')]
print(f"🌡️  Climate Data: {len(climate_raw)} cells, {len(bio_cols)} variables")

# --- Satellite Data ---
sat_data = np.load(PROCESSED_DIR / "satellite_patches.npz", allow_pickle=True)
sat_patches = sat_data['patches']
sat_cell_ids = sat_data['cell_ids']
print(f"🛰️  Satellite Data: {sat_patches.shape[0]} patches, shape {sat_patches.shape[1:]}")

# ============================================================
# STEP 2: Find Common Cells
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Finding Common Cells")
print("=" * 60)

gbif_ids = set(grid_cells['cell_id'].values)
climate_ids = set(climate_raw['cell_id'].values)
satellite_ids = set(sat_cell_ids)

common_ids = gbif_ids & climate_ids & satellite_ids

print(f"  GBIF:      {len(gbif_ids)}")
print(f"  Climate:   {len(climate_ids)}")
print(f"  Satellite: {len(satellite_ids)}")
print(f"  ✅ Common:  {len(common_ids)}")

# ============================================================
# STEP 3: Merge Into Single DataFrame
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Merging Data")
print("=" * 60)

grid_common = grid_cells[grid_cells['cell_id'].isin(common_ids)].copy()
climate_common = climate_raw[climate_raw['cell_id'].isin(common_ids)].copy()
climate_norm_common = climate_norm[climate_norm['cell_id'].isin(common_ids)].copy()

# Merge GBIF + Climate (raw)
merged = grid_common.merge(climate_common, on='cell_id', how='inner')

# Add normalized climate columns
norm_cols = [c for c in climate_norm.columns if c.endswith('_norm')]
norm_data = climate_norm_common[['cell_id'] + norm_cols]
merged = merged.merge(norm_data, on='cell_id', how='inner')

print(f"Merged: {len(merged)} cells × {len(merged.columns)} columns")

# ============================================================
# STEP 4: Align Satellite Patches
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Aligning Satellite Patches")
print("=" * 60)

sat_id_to_idx = {cid: idx for idx, cid in enumerate(sat_cell_ids)}

aligned_indices = []
aligned_cell_ids = []
for _, row in merged.iterrows():
    cell_id = row['cell_id']
    if cell_id in sat_id_to_idx:
        aligned_indices.append(sat_id_to_idx[cell_id])
        aligned_cell_ids.append(cell_id)

aligned_patches = sat_patches[aligned_indices]
print(f"Aligned patches: {aligned_patches.shape}")
assert len(aligned_patches) == len(merged), "Mismatch!"
print("✅ Aligned")

# ============================================================
# STEP 5: Normalize Satellite Data
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Normalizing Satellite Data")
print("=" * 60)

sat_normalized = aligned_patches.copy()
sat_norm_params = {}

for i, band_name in enumerate(['Red', 'NIR', 'NDVI']):
    band_data = aligned_patches[:, i, :, :]
    print(f"  {band_name} raw: min={band_data.min():.4f}, "
          f"max={band_data.max():.4f}, mean={band_data.mean():.4f}")

    if band_name == 'NDVI':
        band_data = np.clip(band_data, -1, 1)
        sat_normalized[:, i, :, :] = (band_data + 1) / 2
        sat_norm_params[band_name] = {'method': 'shift', 'offset': 1, 'scale': 2}
    else:
        p2 = np.percentile(band_data, 2)
        p98 = np.percentile(band_data, 98)
        clipped = np.clip(band_data, p2, p98)
        if p98 > p2:
            sat_normalized[:, i, :, :] = (clipped - p2) / (p98 - p2)
        else:
            sat_normalized[:, i, :, :] = 0
        sat_norm_params[band_name] = {'method': 'percentile',
                                       'p2': float(p2), 'p98': float(p98)}

print("\nAfter normalization:")
for i, band_name in enumerate(['Red', 'NIR', 'NDVI']):
    band_data = sat_normalized[:, i, :, :]
    print(f"  {band_name}: min={band_data.min():.4f}, "
          f"max={band_data.max():.4f}, mean={band_data.mean():.4f}")

# ============================================================
# STEP 6: FIXED — Stratified Spatial Split
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Creating BALANCED Train/Val/Test Split")
print("=" * 60)

"""
STRATEGY: Stratified shuffle split
  1. Divide cells into 3 richness strata (low/medium/high)
  2. Within each stratum, randomly assign 70/15/15
  3. This ensures each split has similar richness distribution
  4. Geographic spread is maintained because richness correlates with location

This is better than pure spatial blocking when dataset is small,
because spatial blocking can create very uneven splits.
"""

np.random.seed(SEED)

# Create richness strata (3 bins: low, medium, high)
merged['richness_stratum'] = pd.qcut(
    merged['log_richness'],
    q=3,
    labels=['low', 'medium', 'high']
)

print(f"\nRichness strata:")
for stratum in ['low', 'medium', 'high']:
    subset = merged[merged['richness_stratum'] == stratum]
    print(f"  {stratum:6s}: {len(subset):3d} cells | "
          f"richness range: {subset['species_richness'].min()} - "
          f"{subset['species_richness'].max()}")

# Assign splits within each stratum
merged['split'] = ''

for stratum in ['low', 'medium', 'high']:
    stratum_mask = merged['richness_stratum'] == stratum
    stratum_indices = merged[stratum_mask].index.values.copy()

    # Shuffle
    np.random.shuffle(stratum_indices)

    n = len(stratum_indices)
    n_train = max(1, int(n * TRAIN_RATIO))
    n_val = max(1, int(n * VAL_RATIO))
    n_test = n - n_train - n_val

    # Ensure at least 1 in each split
    if n_test < 1:
        n_train -= 1
        n_test = 1

    merged.loc[stratum_indices[:n_train], 'split'] = 'train'
    merged.loc[stratum_indices[n_train:n_train + n_val], 'split'] = 'val'
    merged.loc[stratum_indices[n_train + n_val:], 'split'] = 'test'

# Verify split sizes
print(f"\n📊 Final Split:")
split_counts = merged['split'].value_counts()
n_total = len(merged)

for split_name in ['train', 'val', 'test']:
    count = split_counts.get(split_name, 0)
    pct = count / n_total * 100
    subset = merged[merged['split'] == split_name]
    print(f"  {split_name:5s}: {count:3d} cells ({pct:5.1f}%) | "
          f"log_richness: mean={subset['log_richness'].mean():.2f}, "
          f"std={subset['log_richness'].std():.2f}, "
          f"range=[{subset['log_richness'].min():.2f}, "
          f"{subset['log_richness'].max():.2f}]")

# Verify balance
print(f"\n  ✅ Check: Is val >= 10? {split_counts.get('val', 0)} → "
      f"{'YES ✅' if split_counts.get('val', 0) >= 10 else 'NO ❌'}")
print(f"  ✅ Check: Is test >= 10? {split_counts.get('test', 0)} → "
      f"{'YES ✅' if split_counts.get('test', 0) >= 10 else 'NO ❌'}")

# ============================================================
# STEP 7: Prepare Final Arrays
# ============================================================
print("\n" + "=" * 60)
print("STEP 7: Preparing Final Arrays")
print("=" * 60)

# Create satellite lookup
sat_id_to_norm_patch = {cid: sat_normalized[i]
                         for i, cid in enumerate(aligned_cell_ids)}

bio_norm_cols = [c for c in merged.columns if c.endswith('_norm')]

for split_name in ['train', 'val', 'test']:
    subset = merged[merged['split'] == split_name].reset_index(drop=True)

    # Target
    y = subset['log_richness'].values.astype(np.float32)

    # Climate features (normalized)
    X_climate = subset[bio_norm_cols].values.astype(np.float32)

    # Sampling effort
    X_effort = subset['log_records'].values.astype(np.float32).reshape(-1, 1)

    # Satellite patches
    X_sat = np.stack([
        sat_id_to_norm_patch[cid] for cid in subset['cell_id']
    ], axis=0).astype(np.float32)

    # Metadata
    meta = subset[['cell_id', 'center_lat', 'center_lon',
                    'species_richness', 'total_records', 'split']].copy()

    print(f"\n  {split_name.upper():5s} ({len(subset)} cells):")
    print(f"    X_satellite: {X_sat.shape}")
    print(f"    X_climate:   {X_climate.shape}")
    print(f"    X_effort:    {X_effort.shape}")
    print(f"    y:           {y.shape}")
    print(f"    y range:     [{y.min():.2f}, {y.max():.2f}]")

    # Save
    np.savez_compressed(
        FINAL_DIR / f"{split_name}.npz",
        X_satellite=X_sat,
        X_climate=X_climate,
        X_effort=X_effort,
        y=y,
    )
    meta.to_csv(FINAL_DIR / f"{split_name}_metadata.csv", index=False)

# ============================================================
# STEP 8: Save Dataset Config
# ============================================================
print("\n" + "=" * 60)
print("STEP 8: Saving Configuration")
print("=" * 60)

config = {
    'study_region': 'Costa Rica',
    'grid_resolution_degrees': 0.25,
    'grid_resolution_km': 27.5,
    'total_cells': int(n_total),
    'split': {
        'train': int(split_counts.get('train', 0)),
        'val': int(split_counts.get('val', 0)),
        'test': int(split_counts.get('test', 0)),
    },
    'split_method': 'stratified_shuffle (3 richness strata)',
    'satellite': {
        'bands': ['Red', 'NIR', 'NDVI'],
        'image_size': 64,
        'scale_meters': 500,
        'source': 'Sentinel-2 SR Harmonized',
        'period': '2020-2023',
        'normalization': sat_norm_params,
    },
    'climate': {
        'source': 'WorldClim v2.1',
        'resolution': '2.5 arc-minutes',
        'n_variables': len(bio_norm_cols),
        'variables': bio_norm_cols,
        'normalization': 'z-score (mean=0, std=1)',
    },
    'target': {
        'variable': 'log(1 + species_richness)',
        'raw_range': [int(merged['species_richness'].min()),
                      int(merged['species_richness'].max())],
        'log_range': [float(merged['log_richness'].min()),
                      float(merged['log_richness'].max())],
    },
    'gbif': {
        'source': 'GBIF',
        'period': '2015-2024',
        'total_records': int(merged['total_records'].sum()),
        'unique_species': 9221,
    },
    'seed': SEED,
}

config_file = FINAL_DIR / "dataset_config.json"
with open(config_file, 'w') as f:
    json.dump(config, f, indent=2, default=str)
print(f"Saved: {config_file}")

merged.to_csv(FINAL_DIR / "merged_full_table.csv", index=False)
print(f"Saved: merged_full_table.csv")

# ============================================================
# STEP 9: File Sizes
# ============================================================
print("\n" + "=" * 60)
print("STEP 9: File Sizes")
print("=" * 60)

total_size = 0
print(f"\n  {'File':<35} {'Size':>10}")
print("  " + "-" * 47)

for f in sorted(FINAL_DIR.glob("*")):
    size = f.stat().st_size
    total_size += size
    if size > 1e6:
        print(f"  {f.name:<35} {size/1e6:>8.1f} MB")
    else:
        print(f"  {f.name:<35} {size/1e3:>8.1f} KB")

print("  " + "-" * 47)
print(f"  {'TOTAL':<35} {total_size/1e6:>8.1f} MB")

# ============================================================
# STEP 10: Visualization
# ============================================================
print("\n" + "=" * 60)
print("STEP 10: Visualization")
print("=" * 60)

try:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: Spatial map of splits
    colors = {'train': '#2196F3', 'val': '#FF9800', 'test': '#F44336'}
    for split_name, color in colors.items():
        subset = merged[merged['split'] == split_name]
        axes[0].scatter(
            subset['center_lon'], subset['center_lat'],
            c=color, s=80, edgecolors='black', linewidth=0.5,
            label=f"{split_name} ({len(subset)})", zorder=5
        )
    axes[0].set_xlabel('Longitude')
    axes[0].set_ylabel('Latitude')
    axes[0].set_title('Spatial Distribution of Splits')
    axes[0].legend(loc='lower left')

    # Plot 2: Target distribution per split
    for split_name, color in colors.items():
        subset = merged[merged['split'] == split_name]
        axes[1].hist(subset['log_richness'], bins=12, alpha=0.6,
                     color=color, edgecolor='black', label=split_name)
    axes[1].set_xlabel('log(1 + Species Richness)')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Target Distribution by Split')
    axes[1].legend()

    # Plot 3: Strata check
    strata_colors = {'low': '#FFC107', 'medium': '#4CAF50', 'high': '#D32F2F'}
    for stratum, color in strata_colors.items():
        subset = merged[merged['richness_stratum'] == stratum]
        axes[2].scatter(
            subset['center_lon'], subset['center_lat'],
            c=color, s=80, edgecolors='black', linewidth=0.5,
            label=f"{stratum} ({len(subset)})", zorder=5
        )
    axes[2].set_xlabel('Longitude')
    axes[2].set_ylabel('Latitude')
    axes[2].set_title('Richness Strata (Low/Med/High)')
    axes[2].legend(loc='lower left')

    plt.suptitle(f'Final Dataset — {n_total} Cells, Stratified Split',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FINAL_DIR / "dataset_splits_overview.png",
                dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: dataset_splits_overview.png")

except ImportError:
    print("matplotlib not installed — skipping")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("✅ STEP 4 COMPLETE — DATASET READY FOR KAGGLE")
print("=" * 60)
print(f"""
📊 Dataset Summary:
  Total cells: {n_total}
  Train: {split_counts.get('train', 0)} | Val: {split_counts.get('val', 0)} | Test: {split_counts.get('test', 0)}
  Satellite: 3 bands × 64 × 64 pixels
  Climate: {len(bio_norm_cols)} normalized variables
  Target: log(1 + species_richness)
  Split method: Stratified shuffle (balanced richness across splits)

📦 Upload to Kaggle:
  Upload the entire data/final/ folder as a Kaggle Dataset
  Total size: {total_size/1e6:.1f} MB

🚀 NEXT: Step 5 — Model Training on Kaggle!
""")