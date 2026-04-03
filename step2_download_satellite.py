"""
Step 2: Download and Extract Climate Data (WorldClim v2)
- Downloads 19 bioclimatic variables
- Extracts values at each grid cell center
- Saves climate features per cell

Author: Uday Agrawal
Project: Multimodal Biodiversity Estimation

Run AFTER step1_process_gbif_chunked.py
(or after manually creating grid cells)
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
import urllib.request
import zipfile
import time

# ============================================================
# CONFIGURATION
# ============================================================

# Costa Rica bounding box
LAT_MIN, LAT_MAX = 8.0, 11.5
LON_MIN, LON_MAX = -86.0, -82.5
GRID_RESOLUTION = 0.10

# Paths
PROCESSED_DIR = Path("data/processed")
CLIMATE_DIR = Path("data/climate")
CLIMATE_DIR.mkdir(parents=True, exist_ok=True)

# WorldClim v2.1 - Bioclimatic variables at 2.5 arc-minute resolution
# (~4.5 km resolution — more than enough for our 25km grid)
WORLDCLIM_URL = "https://biogeo.ucdavis.edu/data/worldclim/v2.1/base/wc2.1_2.5m_bio.zip"
WORLDCLIM_ZIP = CLIMATE_DIR / "wc2.1_2.5m_bio.zip"
WORLDCLIM_EXTRACT_DIR = CLIMATE_DIR / "wc2.1_2.5m"

# The 19 bioclimatic variable names (for reference)
BIO_VARIABLE_NAMES = {
    1: "Annual Mean Temperature",
    2: "Mean Diurnal Range",
    3: "Isothermality",
    4: "Temperature Seasonality",
    5: "Max Temperature of Warmest Month",
    6: "Min Temperature of Coldest Month",
    7: "Temperature Annual Range",
    8: "Mean Temperature of Wettest Quarter",
    9: "Mean Temperature of Driest Quarter",
    10: "Mean Temperature of Warmest Quarter",
    11: "Mean Temperature of Coldest Quarter",
    12: "Annual Precipitation",
    13: "Precipitation of Wettest Month",
    14: "Precipitation of Driest Month",
    15: "Precipitation Seasonality",
    16: "Precipitation of Wettest Quarter",
    17: "Precipitation of Driest Quarter",
    18: "Precipitation of Warmest Quarter",
    19: "Precipitation of Coldest Quarter",
}

# ============================================================
# STEP 0: Install Required Library
# ============================================================
try:
    import rasterio
except ImportError:
    print("Installing rasterio (needed to read climate raster files)...")
    os.system("pip install rasterio")
    import rasterio

# ============================================================
# STEP 1: Load Grid Cells (from Step 1 output)
# ============================================================
print("=" * 60)
print("STEP 1: Loading Grid Cells")
print("=" * 60)

grid_file = PROCESSED_DIR / "costa_rica_grid_cells.csv"

if grid_file.exists():
    # If Step 1 has been run, load the actual grid cells
    grid_cells = pd.read_csv(grid_file)
    print(f"Loaded {len(grid_cells)} grid cells from Step 1 output")
else:
    # If Step 1 hasn't been run yet, create ALL possible grid cells
    # We'll filter later after Step 1 produces the actual cell list
    print("Step 1 output not found — creating ALL possible grid cells")
    print("(Will be filtered after GBIF processing)\n")

    lats = np.arange(LAT_MIN, LAT_MAX, GRID_RESOLUTION)
    lons = np.arange(LON_MIN, LON_MAX, GRID_RESOLUTION)

    cells = []
    for lat in lats:
        for lon in lons:
            cells.append({
                'cell_id': f"{lat}_{lon}",
                'grid_lat': lat,
                'grid_lon': lon,
                'center_lat': lat + GRID_RESOLUTION / 2,
                'center_lon': lon + GRID_RESOLUTION / 2,
            })

    grid_cells = pd.DataFrame(cells)
    print(f"Created {len(grid_cells)} potential grid cells")

print(f"Lat range: {grid_cells['center_lat'].min():.2f} - "
      f"{grid_cells['center_lat'].max():.2f}")
print(f"Lon range: {grid_cells['center_lon'].min():.2f} - "
      f"{grid_cells['center_lon'].max():.2f}")

# ============================================================
# STEP 2: Download WorldClim Data
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Downloading WorldClim Bioclimatic Data")
print("=" * 60)

if WORLDCLIM_ZIP.exists():
    print(f"Already downloaded: {WORLDCLIM_ZIP}")
else:
    print(f"Downloading from: {WORLDCLIM_URL}")
    print("File size: ~130 MB — this may take a few minutes...\n")

    def download_progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        percent = min(100, downloaded * 100 / total_size)
        mb_downloaded = downloaded / 1e6
        mb_total = total_size / 1e6
        print(f"\r  Progress: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)",
              end='', flush=True)

    urllib.request.urlretrieve(WORLDCLIM_URL, WORLDCLIM_ZIP, download_progress)
    print(f"\n  Downloaded to: {WORLDCLIM_ZIP}")

# Extract zip
WORLDCLIM_EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

# Check if already extracted
tif_files = list(WORLDCLIM_EXTRACT_DIR.glob("*.tif"))
if len(tif_files) >= 19:
    print(f"Already extracted: {len(tif_files)} files")
else:
    print("Extracting zip file...")
    with zipfile.ZipFile(WORLDCLIM_ZIP, 'r') as z:
        z.extractall(WORLDCLIM_EXTRACT_DIR)
    tif_files = list(WORLDCLIM_EXTRACT_DIR.glob("*.tif"))
    print(f"Extracted {len(tif_files)} files")

# ============================================================
# STEP 3: Extract Climate Values at Grid Cell Locations
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Extracting Climate Values for Each Grid Cell")
print("=" * 60)

# Sort tif files to ensure bio_1 through bio_19 are in order
tif_files = sorted(WORLDCLIM_EXTRACT_DIR.glob("wc2.1_2.5m_bio_*.tif"))
print(f"Found {len(tif_files)} bioclimatic variable files\n")

# Prepare coordinates
lats = grid_cells['center_lat'].values
lons = grid_cells['center_lon'].values

# Extract values for each bioclimatic variable
climate_data = {}

for tif_file in tif_files:
    # Extract variable number from filename
    # Filename format: wc2.1_2.5m_bio_1.tif, wc2.1_2.5m_bio_10.tif, etc.
    var_name = tif_file.stem  # e.g., "wc2.1_2.5m_bio_1"
    var_num = int(var_name.split('_')[-1])  # e.g., 1
    col_name = f"bio_{var_num}"

    print(f"  Reading {col_name}: {BIO_VARIABLE_NAMES.get(var_num, 'Unknown')}")

    with rasterio.open(tif_file) as src:
        values = []
        for lat, lon in zip(lats, lons):
            # Convert lat/lon to pixel row/col
            row, col = src.index(lon, lat)

            # Read the value at this pixel
            try:
                window = rasterio.windows.Window(col, row, 1, 1)
                data = src.read(1, window=window)
                val = data[0, 0]

                # Check for nodata
                if val == src.nodata or val < -1e30:
                    values.append(np.nan)
                else:
                    values.append(float(val))
            except Exception:
                values.append(np.nan)

        climate_data[col_name] = values

# Create climate dataframe
climate_df = pd.DataFrame(climate_data)
climate_df['cell_id'] = grid_cells['cell_id'].values

print(f"\nExtracted {len(climate_df.columns) - 1} climate variables "
      f"for {len(climate_df)} cells")

# Check for missing values
missing = climate_df.isnull().sum()
if missing.sum() > 0:
    print(f"\n⚠️ Missing values found:")
    for col, count in missing.items():
        if count > 0:
            print(f"  {col}: {count} missing")

    # Remove cells with ANY missing climate data
    # (these are likely ocean cells)
    before = len(climate_df)
    climate_df = climate_df.dropna()
    print(f"\nRemoved {before - len(climate_df)} cells with missing data")
    print(f"Remaining cells: {len(climate_df)}")

# ============================================================
# STEP 4: Normalize Climate Variables
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Normalizing Climate Variables")
print("=" * 60)

bio_columns = [c for c in climate_df.columns if c.startswith('bio_')]

# Store raw statistics for reference
climate_stats = climate_df[bio_columns].describe()
print("\nRaw climate statistics:")
print(climate_stats.to_string())

# Z-score normalization: (x - mean) / std
# Save mean and std for later use during inference
climate_means = climate_df[bio_columns].mean()
climate_stds = climate_df[bio_columns].std()

# Create normalized version
climate_normalized = climate_df.copy()
for col in bio_columns:
    climate_normalized[f"{col}_norm"] = (
        (climate_df[col] - climate_means[col]) / climate_stds[col]
    )

print("\nNormalized statistics (should be mean≈0, std≈1):")
norm_cols = [c for c in climate_normalized.columns if c.endswith('_norm')]
print(climate_normalized[norm_cols].describe().loc[['mean', 'std']].to_string())

# ============================================================
# STEP 5: Save Climate Data
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Saving Climate Data")
print("=" * 60)

# Save raw climate data
raw_output = PROCESSED_DIR / "climate_raw.csv"
climate_df.to_csv(raw_output, index=False)
print(f"Saved raw climate data: {raw_output}")

# Save normalized climate data
norm_output = PROCESSED_DIR / "climate_normalized.csv"
climate_normalized.to_csv(norm_output, index=False)
print(f"Saved normalized climate data: {norm_output}")

# Save normalization parameters (needed for inference)
norm_params = pd.DataFrame({
    'variable': bio_columns,
    'mean': [climate_means[c] for c in bio_columns],
    'std': [climate_stds[c] for c in bio_columns],
    'description': [BIO_VARIABLE_NAMES.get(int(c.split('_')[1]), '') for c in bio_columns]
})
params_output = PROCESSED_DIR / "climate_normalization_params.csv"
norm_params.to_csv(params_output, index=False)
print(f"Saved normalization params: {params_output}")

# ============================================================
# STEP 6: Visualization
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Visualization")
print("=" * 60)

try:
    import matplotlib.pyplot as plt

    # Select 4 key variables to visualize
    key_vars = ['bio_1', 'bio_4', 'bio_12', 'bio_15']
    key_names = [
        'Annual Mean Temp (°C×10)',
        'Temp Seasonality',
        'Annual Precip (mm)',
        'Precip Seasonality'
    ]

    # Merge with coordinates for plotting
    plot_df = climate_df.merge(
        grid_cells[['cell_id', 'center_lat', 'center_lon']],
        on='cell_id'
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for idx, (var, name) in enumerate(zip(key_vars, key_names)):
        ax = axes[idx // 2, idx % 2]
        sc = ax.scatter(
            plot_df['center_lon'], plot_df['center_lat'],
            c=plot_df[var], cmap='viridis',
            s=60, edgecolors='black', linewidth=0.3
        )
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title(f'{name} ({var})')
        plt.colorbar(sc, ax=ax)

    plt.suptitle('Climate Variables Across Costa Rica Grid Cells',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(PROCESSED_DIR / "climate_overview.png", dpi=150, bbox_inches='tight')
    print("Saved plot: data/processed/climate_overview.png")
    plt.show()

except ImportError:
    print("matplotlib not installed — skipping visualization")


# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("✅ STEP 2 COMPLETE — CLIMATE DATA READY")
print("=" * 60)
print(f"""
Files produced:
  📄 data/processed/climate_raw.csv           — Raw bioclimatic values
  📄 data/processed/climate_normalized.csv    — Z-score normalized values
  📄 data/processed/climate_normalization_params.csv — Mean/std for each variable

Stats:
  Grid cells with climate data: {len(climate_df)}
  Climate variables: {len(bio_columns)} (BIO1 through BIO19)

Variable descriptions:
""")

for var_num, desc in sorted(BIO_VARIABLE_NAMES.items()):
    print(f"  bio_{var_num:2d} : {desc}")

print(f"\nNEXT STEP: Run step3_download_satellite.py")