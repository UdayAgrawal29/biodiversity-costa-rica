"""
Step 1: Process Large GBIF Data (Chunk-based)
Handles 13GB+ files without running out of memory.
Reads in chunks, filters to Costa Rica, saves only what we need.

Author: Uday Agrawal
Project: Multimodal Biodiversity Estimation
"""

import pandas as pd
import numpy as np
from pathlib import Path
import time

# ============================================================
# CONFIGURATION
# ============================================================

# Costa Rica bounding box
LAT_MIN, LAT_MAX = 8.0, 11.5
LON_MIN, LON_MAX = -86.0, -82.5

# Grid resolution in degrees (~25km at this latitude)
# ⬇️ CHANGED: 0.10° instead of 0.25° (= ~11km cells instead of ~27km)
GRID_RESOLUTION = 0.10

# Minimum thresholds per cell
MIN_RECORDS_PER_CELL = 15
MIN_SPECIES_PER_CELL = 5

# Path to your GBIF download (update this!)
# GBIF "Simple" downloads are tab-separated
GBIF_FILE = "data/raw/gbif_costarica.csv"

# Chunk size: how many rows to read at a time
# 500K rows ≈ 200-400 MB in memory — safe for most machines
CHUNK_SIZE = 500_000

# Columns we actually need (ignore the rest to save memory)
COLUMNS_NEEDED = [
    'species',
    'decimalLatitude',
    'decimalLongitude',
    'year',
    'coordinateUncertaintyInMeters',
    'basisOfRecord'
]

# ============================================================
# STEP 1: Read GBIF in Chunks & Filter
# ============================================================
print("=" * 60)
print("STEP 1: Reading GBIF Data in Chunks")
print("=" * 60)
print(f"File: {GBIF_FILE}")
print(f"Reading {CHUNK_SIZE:,} rows at a time...")
print(f"Filtering to Costa Rica: {LAT_MIN}°-{LAT_MAX}°N, {LON_MIN}°-{LON_MAX}°W")
print()

filtered_chunks = []
total_rows_read = 0
total_rows_kept = 0
chunk_num = 0
start_time = time.time()

# Read the large file in manageable chunks
reader = pd.read_csv(
    GBIF_FILE,
    sep='\t',                    # GBIF uses tab-separated format
    chunksize=CHUNK_SIZE,
    usecols=COLUMNS_NEEDED,      # Only read columns we need
    low_memory=False,
    on_bad_lines='skip'          # Skip malformed rows
)

for chunk in reader:
    chunk_num += 1
    total_rows_read += len(chunk)

    # ---- Apply ALL filters to this chunk ----

    # Filter 1: Must have species name
    chunk = chunk.dropna(subset=['species'])

    # Filter 2: Must have coordinates
    chunk = chunk.dropna(subset=['decimalLatitude', 'decimalLongitude'])

    # Filter 3: Must be within Costa Rica bounding box
    chunk = chunk[
        (chunk['decimalLatitude'] >= LAT_MIN) &
        (chunk['decimalLatitude'] <= LAT_MAX) &
        (chunk['decimalLongitude'] >= LON_MIN) &
        (chunk['decimalLongitude'] <= LON_MAX)
    ]

    # Filter 4: Remove high coordinate uncertainty (>10 km)
    if 'coordinateUncertaintyInMeters' in chunk.columns:
        mask = (chunk['coordinateUncertaintyInMeters'] < 10000) | \
               (chunk['coordinateUncertaintyInMeters'].isna())
        chunk = chunk[mask]

    # Filter 5: Year range 2015-2024
    if 'year' in chunk.columns:
        chunk = chunk[(chunk['year'] >= 2015) & (chunk['year'] <= 2024)]

    total_rows_kept += len(chunk)

    if len(chunk) > 0:
        filtered_chunks.append(chunk)

    # Progress update every 5 chunks
    if chunk_num % 5 == 0:
        elapsed = time.time() - start_time
        print(f"  Chunk {chunk_num}: Read {total_rows_read:,} rows | "
              f"Kept {total_rows_kept:,} | "
              f"Time: {elapsed:.0f}s")

elapsed = time.time() - start_time
print(f"\nDone reading! Total time: {elapsed:.0f}s")
print(f"  Total rows read: {total_rows_read:,}")
print(f"  Total rows kept: {total_rows_kept:,}")
print(f"  Compression ratio: {total_rows_read / max(total_rows_kept, 1):.0f}x smaller")

# Combine all filtered chunks into one dataframe
df = pd.concat(filtered_chunks, ignore_index=True)
print(f"\nCombined dataframe: {len(df):,} records")
print(f"Unique species: {df['species'].nunique():,}")
print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

# Free memory
del filtered_chunks

# ============================================================
# STEP 2: Create Spatial Grid
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Creating Spatial Grid")
print("=" * 60)

# Assign each record to a grid cell
df['grid_lat'] = np.floor(df['decimalLatitude'] / GRID_RESOLUTION) * GRID_RESOLUTION
df['grid_lon'] = np.floor(df['decimalLongitude'] / GRID_RESOLUTION) * GRID_RESOLUTION
df['cell_id'] = df['grid_lat'].astype(str) + '_' + df['grid_lon'].astype(str)

print(f"Total grid cells with data: {df['cell_id'].nunique()}")

# ============================================================
# STEP 3: Compute Species Richness Per Cell
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Computing Species Richness per Grid Cell")
print("=" * 60)

cell_stats = df.groupby('cell_id').agg(
    species_richness=('species', 'nunique'),
    total_records=('species', 'count'),
    grid_lat=('grid_lat', 'first'),
    grid_lon=('grid_lon', 'first'),
    # Also store a list of top species for inspection
).reset_index()

# Add center coordinates (for satellite & climate data extraction)
cell_stats['center_lat'] = cell_stats['grid_lat'] + GRID_RESOLUTION / 2
cell_stats['center_lon'] = cell_stats['grid_lon'] + GRID_RESOLUTION / 2

print(f"\nAll cells: {len(cell_stats)}")
print(f"\nSpecies richness stats (before filtering):")
print(cell_stats['species_richness'].describe().to_string())

# ============================================================
# STEP 4: Filter Under-sampled Cells
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Filtering Under-sampled Cells")
print("=" * 60)

print(f"Before filtering: {len(cell_stats)} cells")

cell_stats = cell_stats[cell_stats['total_records'] >= MIN_RECORDS_PER_CELL]
print(f"After min records filter (>={MIN_RECORDS_PER_CELL}): {len(cell_stats)} cells")

cell_stats = cell_stats[cell_stats['species_richness'] >= MIN_SPECIES_PER_CELL]
print(f"After min species filter (>={MIN_SPECIES_PER_CELL}): {len(cell_stats)} cells")

# ============================================================
# STEP 5: Compute Target & Features
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Computing Target Variable")
print("=" * 60)

# Target: log-transformed species richness
cell_stats['log_richness'] = np.log1p(cell_stats['species_richness'])

# Feature: sampling effort (will be used as model input)
cell_stats['log_records'] = np.log1p(cell_stats['total_records'])

print(f"\nFinal Dataset:")
print(f"  Grid cells: {len(cell_stats)}")
print(f"  Richness range: {cell_stats['species_richness'].min()} - "
      f"{cell_stats['species_richness'].max()}")
print(f"  Log richness range: {cell_stats['log_richness'].min():.2f} - "
      f"{cell_stats['log_richness'].max():.2f}")
print(f"  Mean log richness: {cell_stats['log_richness'].mean():.2f}")

# ============================================================
# STEP 6: Save Everything
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Saving Processed Data")
print("=" * 60)

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

# Save grid cells
output_file = output_dir / "costa_rica_grid_cells.csv"
cell_stats.to_csv(output_file, index=False)
print(f"Saved grid cells to: {output_file}")
print(f"File size: {output_file.stat().st_size / 1024:.1f} KB")

# Also save the full filtered occurrence data (for verification)
occurrence_file = output_dir / "costa_rica_occurrences_filtered.csv"
df[['species', 'decimalLatitude', 'decimalLongitude', 'year', 'cell_id']].to_csv(
    occurrence_file, index=False
)
print(f"Saved filtered occurrences to: {occurrence_file}")
print(f"File size: {occurrence_file.stat().st_size / 1e6:.1f} MB")

# ============================================================
# STEP 7: Print Sample for Verification
# ============================================================
print("\n" + "=" * 60)
print("STEP 7: Sample Data (Verify This Looks Right)")
print("=" * 60)

print("\nTop 10 cells by species richness:")
top_cells = cell_stats.nlargest(10, 'species_richness')[
    ['cell_id', 'center_lat', 'center_lon', 'species_richness',
     'total_records', 'log_richness']
]
print(top_cells.to_string(index=False))

print("\nBottom 5 cells by species richness:")
bottom_cells = cell_stats.nsmallest(5, 'species_richness')[
    ['cell_id', 'center_lat', 'center_lon', 'species_richness',
     'total_records', 'log_richness']
]
print(bottom_cells.to_string(index=False))

# ============================================================
# STEP 8: Visualization
# ============================================================
print("\n" + "=" * 60)
print("STEP 8: Generating Visualizations")
print("=" * 60)

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Plot 1: Map of grid cells colored by richness
    sc = axes[0, 0].scatter(
        cell_stats['center_lon'], cell_stats['center_lat'],
        c=cell_stats['log_richness'], cmap='YlOrRd',
        s=15, edgecolors='black', linewidth=0.2, zorder=5
    )
    # Draw grid lines
    for lat in np.arange(LAT_MIN, LAT_MAX + GRID_RESOLUTION, GRID_RESOLUTION):
        axes[0, 0].axhline(y=lat, color='gray', linewidth=0.3, alpha=0.5)
    for lon in np.arange(LON_MIN, LON_MAX + GRID_RESOLUTION, GRID_RESOLUTION):
        axes[0, 0].axvline(x=lon, color='gray', linewidth=0.3, alpha=0.5)
    axes[0, 0].set_xlabel('Longitude')
    axes[0, 0].set_ylabel('Latitude')
    axes[0, 0].set_title('Grid Cells: Species Richness (log scale)')
    plt.colorbar(sc, ax=axes[0, 0], label='log(1 + richness)')

    # Plot 2: Histogram of species richness
    axes[0, 1].hist(cell_stats['species_richness'], bins=25,
                     color='steelblue', edgecolor='black', alpha=0.8)
    axes[0, 1].set_xlabel('Species Richness')
    axes[0, 1].set_ylabel('Number of Grid Cells')
    axes[0, 1].set_title(f'Distribution of Species Richness (n={len(cell_stats)} cells)')
    axes[0, 1].axvline(cell_stats['species_richness'].median(), color='red',
                         linestyle='--', label=f"Median: {cell_stats['species_richness'].median():.0f}")
    axes[0, 1].legend()

    # Plot 3: Richness vs Sampling Effort
    axes[1, 0].scatter(cell_stats['total_records'], cell_stats['species_richness'],
                        alpha=0.6, color='coral', edgecolors='black', linewidth=0.3)
    axes[1, 0].set_xlabel('Total Records (Sampling Effort)')
    axes[1, 0].set_ylabel('Species Richness')
    axes[1, 0].set_title('Richness vs Sampling Effort')
    axes[1, 0].set_xscale('log')
    axes[1, 0].set_yscale('log')

    # Plot 4: Log-transformed target distribution
    axes[1, 1].hist(cell_stats['log_richness'], bins=25,
                     color='mediumseagreen', edgecolor='black', alpha=0.8)
    axes[1, 1].set_xlabel('log(1 + Species Richness)')
    axes[1, 1].set_ylabel('Number of Grid Cells')
    axes[1, 1].set_title('Distribution of Target Variable')

    plt.suptitle('Costa Rica Biodiversity Grid — GBIF Data Summary',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "gbif_data_summary.png", dpi=150, bbox_inches='tight')
    print("Saved plot to: data/processed/gbif_data_summary.png")
    plt.show()

except ImportError:
    print("matplotlib not installed. Run: pip install matplotlib")


# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("✅ STEP 1 COMPLETE — GBIF DATA PROCESSED")
print("=" * 60)
print(f"""
What we produced:
  📄 data/processed/costa_rica_grid_cells.csv
     → {len(cell_stats)} grid cells with species richness

Each cell has:
  • cell_id          — unique grid cell identifier
  • center_lat/lon   — coordinates for satellite & climate download
  • species_richness — raw count of unique species
  • total_records    — sampling effort
  • log_richness     — TARGET variable for model training
  • log_records      — sampling effort feature

Estimated data sizes for next steps:
  🛰️  Satellite images: ~{len(cell_stats) * 48 / 1024:.1f} MB (64x64 patches)
  🌡️  Climate data:     ~{len(cell_stats) * 19 * 4 / 1024:.1f} KB (19 variables)
  📊  Total project:    < 50 MB (fits easily on Kaggle)

NEXT STEP: Run step2_download_satellite.py
""")