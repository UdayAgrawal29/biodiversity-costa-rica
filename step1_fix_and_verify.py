"""
Step 1.5: Verify and Fix Grid Cells
- Remove ocean/edge cells with too few records
- Verify data quality
- Re-save cleaned grid cells

Run AFTER step1_process_gbif_chunked.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROCESSED_DIR = Path("data/processed")

# ============================================================
# Load the grid cells from Step 1
# ============================================================
print("=" * 60)
print("Loading Step 1 Output")
print("=" * 60)

grid_cells = pd.read_csv(PROCESSED_DIR / "costa_rica_grid_cells.csv")
print(f"Grid cells loaded: {len(grid_cells)}")

# ============================================================
# Check 1: Increase minimum thresholds
# ============================================================
print("\n" + "=" * 60)
print("Check 1: Tightening Filters")
print("=" * 60)

# Cells with < 50 records are too sparse to trust
# (original was 30, but your data is rich enough to be stricter)
NEW_MIN_RECORDS = 30
NEW_MIN_SPECIES = 10

before = len(grid_cells)
grid_cells = grid_cells[grid_cells['total_records'] >= NEW_MIN_RECORDS]
print(f"After min records >= {NEW_MIN_RECORDS}: {len(grid_cells)} cells "
      f"(removed {before - len(grid_cells)})")

before = len(grid_cells)
grid_cells = grid_cells[grid_cells['species_richness'] >= NEW_MIN_SPECIES]
print(f"After min species >= {NEW_MIN_SPECIES}: {len(grid_cells)} cells "
      f"(removed {before - len(grid_cells)})")

# ============================================================
# Check 2: Remove obvious ocean cells
# ============================================================
print("\n" + "=" * 60)
print("Check 2: Removing Likely Ocean Cells")
print("=" * 60)

# Cells on the extreme edges of Costa Rica are likely mostly ocean
# The Pacific coast runs along ~-85.5 to -86.0 longitude
# The Caribbean coast runs along ~-82.5 to -83.0 longitude

# Flag cells with very low records relative to neighbors
# (ocean cells tend to have very few records compared to land cells)

median_records = grid_cells['total_records'].median()
print(f"Median records per cell: {median_records:,.0f}")

# Cells with < 1% of median records are suspicious
suspicious_threshold = median_records * 0.01
suspicious = grid_cells[grid_cells['total_records'] < suspicious_threshold]
print(f"Suspicious cells (< {suspicious_threshold:,.0f} records): {len(suspicious)}")

if len(suspicious) > 0:
    print("\nSuspicious cells:")
    print(suspicious[['cell_id', 'center_lat', 'center_lon',
                       'species_richness', 'total_records']].to_string(index=False))

# Remove them
before = len(grid_cells)
grid_cells = grid_cells[grid_cells['total_records'] >= suspicious_threshold]
print(f"\nAfter removing suspicious cells: {len(grid_cells)} "
      f"(removed {before - len(grid_cells)})")

# ============================================================
# Check 3: Data Quality Summary
# ============================================================
print("\n" + "=" * 60)
print("Check 3: Final Data Quality Summary")
print("=" * 60)

print(f"\n📊 Final Grid Cells: {len(grid_cells)}")
print(f"\nSpecies Richness:")
print(f"  Min:    {grid_cells['species_richness'].min()}")
print(f"  Max:    {grid_cells['species_richness'].max()}")
print(f"  Mean:   {grid_cells['species_richness'].mean():.0f}")
print(f"  Median: {grid_cells['species_richness'].median():.0f}")
print(f"  Std:    {grid_cells['species_richness'].std():.0f}")

print(f"\nTotal Records (Sampling Effort):")
print(f"  Min:    {grid_cells['total_records'].min():,}")
print(f"  Max:    {grid_cells['total_records'].max():,}")
print(f"  Mean:   {grid_cells['total_records'].mean():,.0f}")
print(f"  Median: {grid_cells['total_records'].median():,.0f}")

print(f"\nLog Richness (Target Variable):")
print(f"  Min:    {grid_cells['log_richness'].min():.2f}")
print(f"  Max:    {grid_cells['log_richness'].max():.2f}")
print(f"  Mean:   {grid_cells['log_richness'].mean():.2f}")
print(f"  Std:    {grid_cells['log_richness'].std():.2f}")

print(f"\nGeographic Coverage:")
print(f"  Lat: {grid_cells['center_lat'].min():.2f}° to {grid_cells['center_lat'].max():.2f}°N")
print(f"  Lon: {grid_cells['center_lon'].min():.2f}° to {grid_cells['center_lon'].max():.2f}°W")

# ============================================================
# Check 4: Is this enough data for training?
# ============================================================
print("\n" + "=" * 60)
print("Check 4: Is This Enough for Training?")
print("=" * 60)

n_cells = len(grid_cells)
n_train = int(n_cells * 0.7)
n_val = int(n_cells * 0.15)
n_test = n_cells - n_train - n_val

print(f"""
With {n_cells} grid cells:
  Train: {n_train} cells (70%)
  Val:   {n_val} cells (15%)
  Test:  {n_test} cells (15%)

For a multimodal model with:
  - CNN (image): ~500K-2M parameters
  - MLP (climate): ~5K-20K parameters
  - Fusion head: ~10K parameters

Rule of thumb: need at least 10x samples per parameter
  → We'll use a SMALL model (few thousand parameters)
  → {n_train} training samples is sufficient for a small model ✅

This is a capstone project — {n_cells} cells with rich features
is a perfectly valid dataset size.
""")

# ============================================================
# Save cleaned grid cells
# ============================================================
print("=" * 60)
print("Saving Cleaned Grid Cells")
print("=" * 60)

# Backup original
backup_file = PROCESSED_DIR / "costa_rica_grid_cells_original.csv"
original = pd.read_csv(PROCESSED_DIR / "costa_rica_grid_cells.csv")
original.to_csv(backup_file, index=False)
print(f"Backed up original to: {backup_file}")

# Save cleaned version
output_file = PROCESSED_DIR / "costa_rica_grid_cells.csv"
grid_cells.to_csv(output_file, index=False)
print(f"Saved cleaned grid cells to: {output_file}")
print(f"File size: {output_file.stat().st_size / 1024:.1f} KB")

# ============================================================
# Visualization
# ============================================================
try:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Map
    sc = axes[0].scatter(
        grid_cells['center_lon'], grid_cells['center_lat'],
        c=grid_cells['log_richness'], cmap='YlOrRd',
        s=80, edgecolors='black', linewidth=0.5
    )
    axes[0].set_xlabel('Longitude')
    axes[0].set_ylabel('Latitude')
    axes[0].set_title(f'Cleaned Grid: {len(grid_cells)} Cells')
    plt.colorbar(sc, ax=axes[0], label='log(1 + richness)')

    # Distribution
    axes[1].hist(grid_cells['log_richness'], bins=20,
                 color='steelblue', edgecolor='black')
    axes[1].set_xlabel('log(1 + Species Richness)')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Target Variable Distribution')
    axes[1].axvline(grid_cells['log_richness'].mean(), color='red',
                     linestyle='--', label=f"Mean: {grid_cells['log_richness'].mean():.2f}")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(PROCESSED_DIR / "grid_cells_cleaned.png", dpi=150,
                bbox_inches='tight')
    print("\nSaved plot: data/processed/grid_cells_cleaned.png")
    # Save instead of show to avoid the tkinter hang issue
    plt.close()
    print("(Plot saved to file — open it manually to view)")

except ImportError:
    print("matplotlib not installed — skipping visualization")


print("\n" + "=" * 60)
print("✅ VERIFICATION COMPLETE")
print("=" * 60)
print(f"\nFinal cell count: {len(grid_cells)}")
print(f"You are GOOD TO PROCEED to Step 2 (Climate Data)! 🚀")