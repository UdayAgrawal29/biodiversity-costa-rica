"""
Step 2 FIX: Re-extract Climate Data with Multi-Point Sampling
Recovers coastal cells that were lost due to center-point falling on ocean.

Author: Uday Agrawal
Project: Multimodal Biodiversity Estimation

Run AFTER: step2_download_climate.py (uses already-downloaded WorldClim files)
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path

try:
    import rasterio
except ImportError:
    os.system("pip install rasterio")
    import rasterio

# ============================================================
# CONFIGURATION
# ============================================================
PROCESSED_DIR = Path("data/processed")
CLIMATE_DIR = Path("data/climate")
WORLDCLIM_EXTRACT_DIR = CLIMATE_DIR / "wc2.1_2.5m"

GRID_RESOLUTION = 0.10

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
# STEP 1: Load Grid Cells
# ============================================================
print("=" * 60)
print("STEP 1: Loading Grid Cells")
print("=" * 60)

grid_cells = pd.read_csv(PROCESSED_DIR / "costa_rica_grid_cells.csv")
print(f"Total grid cells: {len(grid_cells)}")

# ============================================================
# STEP 2: Define Multi-Point Sampling Function
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Multi-Point Sampling Strategy")
print("=" * 60)

def get_sample_points(center_lat, center_lon, grid_res):
    """
    Generate 9 sample points within a grid cell.
    If center is ocean, one of the offset points may be on land.

    Returns list of (lat, lon) tuples:
        Center + 8 surrounding points at 1/4 grid resolution offset

        7  8  9
        4  C  6      C = center
        1  2  3      Numbers = offset points
    """
    offset = grid_res * 0.3  # 30% offset from center (stays within cell)

    points = [
        (center_lat, center_lon),                         # Center (try first)
        (center_lat - offset, center_lon - offset),       # SW
        (center_lat - offset, center_lon),                # S
        (center_lat - offset, center_lon + offset),       # SE
        (center_lat, center_lon - offset),                # W
        (center_lat, center_lon + offset),                # E
        (center_lat + offset, center_lon - offset),       # NW
        (center_lat + offset, center_lon),                # N
        (center_lat + offset, center_lon + offset),       # NE
    ]
    return points


def extract_value_multipoint(src, points):
    """
    Try extracting a value from a raster at multiple points.
    Returns the first valid (non-NoData) value found.
    """
    for lat, lon in points:
        try:
            row, col = src.index(lon, lat)
            window = rasterio.windows.Window(col, row, 1, 1)
            data = src.read(1, window=window)
            val = data[0, 0]

            # Check for nodata
            if val is not None and val != src.nodata and val > -1e30:
                return float(val)
        except Exception:
            continue

    return np.nan  # All points failed


print("Strategy: 9 sample points per cell (center + 8 offsets)")
print(f"Offset: ±{GRID_RESOLUTION * 0.3:.3f}° from center")

# ============================================================
# STEP 3: Re-extract Climate Data
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Extracting Climate Data (Multi-Point)")
print("=" * 60)

tif_files = sorted(WORLDCLIM_EXTRACT_DIR.glob("wc2.1_2.5m_bio_*.tif"))
print(f"Found {len(tif_files)} bioclimatic variable files\n")

climate_data = {}

for tif_file in tif_files:
    var_name = tif_file.stem
    var_num = int(var_name.split('_')[-1])
    col_name = f"bio_{var_num}"

    print(f"  Reading {col_name}: {BIO_VARIABLE_NAMES.get(var_num, 'Unknown')} ...",
          end=' ', flush=True)

    values = []
    n_recovered = 0

    with rasterio.open(tif_file) as src:
        for _, row in grid_cells.iterrows():
            lat = row['center_lat']
            lon = row['center_lon']

            # First try center point (fast)
            center_val = np.nan
            try:
                r, c = src.index(lon, lat)
                window = rasterio.windows.Window(c, r, 1, 1)
                data = src.read(1, window=window)
                val = data[0, 0]
                if val is not None and val != src.nodata and val > -1e30:
                    center_val = float(val)
            except Exception:
                pass

            if not np.isnan(center_val):
                values.append(center_val)
            else:
                # Center failed — try multi-point sampling
                points = get_sample_points(lat, lon, GRID_RESOLUTION)
                multi_val = extract_value_multipoint(src, points[1:])  # Skip center
                values.append(multi_val)
                if not np.isnan(multi_val):
                    n_recovered += 1

    climate_data[col_name] = values
    n_valid = sum(1 for v in values if not np.isnan(v))
    print(f"valid: {n_valid}/{len(grid_cells)}, recovered: {n_recovered}")

# Create climate dataframe
climate_df = pd.DataFrame(climate_data)
climate_df['cell_id'] = grid_cells['cell_id'].values

# ============================================================
# STEP 4: Check Results
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Results Comparison")
print("=" * 60)

# Count cells with complete climate data
bio_cols = [c for c in climate_df.columns if c.startswith('bio_')]
climate_df['has_all_climate'] = ~climate_df[bio_cols].isnull().any(axis=1)

n_complete = climate_df['has_all_climate'].sum()
n_missing = len(climate_df) - n_complete

print(f"\n  Before fix (original Step 2): 79 cells with climate data")
print(f"  After fix  (multi-point):     {n_complete} cells with climate data")
print(f"  Recovered: {n_complete - 79} additional cells! 🎉")

# Show which cells are still missing
still_missing = climate_df[~climate_df['has_all_climate']]
if len(still_missing) > 0:
    print(f"\n  Still missing ({len(still_missing)} cells):")
    for _, row in still_missing.iterrows():
        print(f"    {row['cell_id']}")
    print("  (These are likely deep ocean cells — safe to exclude)")

# Remove cells with missing data
climate_df = climate_df[climate_df['has_all_climate']].drop(columns=['has_all_climate'])
print(f"\n  Final climate cells: {len(climate_df)}")

# ============================================================
# STEP 5: Normalize and Save
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Normalizing and Saving")
print("=" * 60)

bio_columns = [c for c in climate_df.columns if c.startswith('bio_')]

# Z-score normalization
climate_means = climate_df[bio_columns].mean()
climate_stds = climate_df[bio_columns].std()

climate_normalized = climate_df.copy()
for col in bio_columns:
    climate_normalized[f"{col}_norm"] = (
        (climate_df[col] - climate_means[col]) / climate_stds[col]
    )

# Save everything (overwrite old files)
climate_df.to_csv(PROCESSED_DIR / "climate_raw.csv", index=False)
print(f"Saved: climate_raw.csv ({len(climate_df)} cells)")

climate_normalized.to_csv(PROCESSED_DIR / "climate_normalized.csv", index=False)
print(f"Saved: climate_normalized.csv ({len(climate_normalized)} cells)")

# Save normalization params
norm_params = pd.DataFrame({
    'variable': bio_columns,
    'mean': [climate_means[c] for c in bio_columns],
    'std': [climate_stds[c] for c in bio_columns],
    'description': [BIO_VARIABLE_NAMES.get(int(c.split('_')[1]), '') for c in bio_columns]
})
norm_params.to_csv(PROCESSED_DIR / "climate_normalization_params.csv", index=False)
print(f"Saved: climate_normalization_params.csv")

# ============================================================
# STEP 6: Preview Final Numbers
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Updated Dataset Preview")
print("=" * 60)

# Load satellite cell IDs
sat_data = np.load(PROCESSED_DIR / "satellite_patches.npz", allow_pickle=True)
sat_cell_ids = set(sat_data['cell_ids'])

gbif_ids = set(grid_cells['cell_id'].values)
climate_ids = set(climate_df['cell_id'].values)

new_common = gbif_ids & climate_ids & sat_cell_ids

print(f"""
  GBIF cells:      {len(gbif_ids)}
  Climate cells:   {len(climate_ids)}  (was 79, now {len(climate_ids)})
  Satellite cells: {len(sat_cell_ids)}

  ✅ Common cells:  {len(new_common)}  (was 79, now {len(new_common)})

  Split preview:
    Train (70%): ~{int(len(new_common) * 0.70)} cells
    Val   (15%): ~{int(len(new_common) * 0.15)} cells
    Test  (15%): ~{int(len(new_common) * 0.15)} cells
""")

if len(new_common) >= 90:
    print("  ✅ This is enough data for your capstone! Proceed to Step 4.")
elif len(new_common) >= 79:
    print("  ⚠️ Improved but still tight. Proceed — it will work for capstone.")
else:
    print("  ❌ Something went wrong. Share the output with me.")

print(f"\n🚀 Now re-run step4_merge_dataset.py with the updated climate data!")