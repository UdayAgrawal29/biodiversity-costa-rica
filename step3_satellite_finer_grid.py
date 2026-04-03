"""
Step 3 (UPDATED): Download Satellite Imagery for 0.10° Grid
Optimized for ~473 cells — faster downloads with error handling.

Author: Uday Agrawal
Project: Multimodal Biodiversity Estimation
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
import time

# ============================================================
# CONFIGURATION
# ============================================================
PROCESSED_DIR = Path("data/processed")
SATELLITE_DIR = Path("data/satellite")
SATELLITE_DIR.mkdir(parents=True, exist_ok=True)

# Image settings — optimized for 0.10° grid
IMAGE_SIZE = 64
SCALE = 250               # 250m per pixel (finer for smaller cells)
YEAR_START = '2019-01-01'  # Wider window for more cloud-free pixels
YEAR_END = '2024-12-31'
MAX_CLOUD_PERCENT = 30     # Slightly more lenient

# ============================================================
# Setup Earth Engine
# ============================================================
try:
    import ee
except ImportError:
    os.system("pip install earthengine-api")
    import ee

try:
    ee.Initialize(project="gen-lang-client-0470950303")
    print("✅ Earth Engine initialized")
except Exception:
    ee.Authenticate()
    ee.Initialize()
    print("✅ Earth Engine authenticated and initialized")

# ============================================================
# Load Grid Cells (from updated Step 1)
# ============================================================
print("=" * 60)
print("Loading Grid Cells")
print("=" * 60)

grid_cells = pd.read_csv(PROCESSED_DIR / "costa_rica_grid_cells.csv")
print(f"Total grid cells: {len(grid_cells)}")

# Also load climate cells to only download for cells that HAVE climate data
climate_cells = pd.read_csv(PROCESSED_DIR / "climate_raw.csv")
climate_ids = set(climate_cells['cell_id'].values)

# Only download satellite for cells that have BOTH GBIF and climate data
grid_cells = grid_cells[grid_cells['cell_id'].isin(climate_ids)]
print(f"Cells with climate data: {len(grid_cells)}")
print(f"These are the only cells we need satellite data for.\n")

# ============================================================
# Remove already-downloaded patches (resume capability)
# ============================================================
# Clear old 0.25° satellite files if they exist
old_patches = list(SATELLITE_DIR.glob("*.npy"))
if len(old_patches) > 0 and len(old_patches) < 150:
    # These are likely old 0.25° files — check one
    sample_name = old_patches[0].stem
    # Old files have names like "10.25_-85.0" (0.25 grid)
    # New files will have names like "10.25_-85.0" but more of them
    print(f"Found {len(old_patches)} existing .npy files in satellite folder")
    print(f"Sample: {sample_name}")

    # Check if they match new grid
    new_ids = set(grid_cells['cell_id'].values)
    old_ids = set(f.stem for f in old_patches)
    matching = old_ids & new_ids

    if len(matching) < len(old_patches) * 0.5:
        print(f"⚠️ Only {len(matching)} old patches match new grid.")
        print(f"Deleting old satellite patches...")
        for f in old_patches:
            f.unlink()
        print(f"Deleted {len(old_patches)} old files.")
    else:
        print(f"{len(matching)} patches still valid — will skip these.")

# ============================================================
# Satellite Functions
# ============================================================
def mask_s2_clouds(image):
    qa = image.select('QA60')
    cloud_bit_mask = 1 << 10
    cirrus_bit_mask = 1 << 11
    mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(
        qa.bitwiseAnd(cirrus_bit_mask).eq(0)
    )
    return image.updateMask(mask)


def get_sentinel2_composite(center_lat, center_lon, buffer_meters=6000):
    point = ee.Geometry.Point([center_lon, center_lat])
    region = point.buffer(buffer_meters).bounds()

    collection = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterBounds(region)
        .filterDate(YEAR_START, YEAR_END)
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', MAX_CLOUD_PERCENT))
        .map(mask_s2_clouds)
    )

    composite = collection.median()

    red = composite.select('B4').rename('Red')
    nir = composite.select('B8').rename('NIR')
    ndvi = nir.subtract(red).divide(nir.add(red)).rename('NDVI')

    image = red.addBands(nir).addBands(ndvi)
    return image, region


def download_patch(image, region, cell_id, scale=SCALE, size=IMAGE_SIZE):
    try:
        result = image.sample(
            region=region, scale=scale,
            numPixels=size * size, seed=42, geometries=False
        ).getInfo()

        if result['features'] is None or len(result['features']) == 0:
            return None

        reds, nirs, ndvis = [], [], []
        for feature in result['features']:
            props = feature['properties']
            reds.append(props.get('Red', 0))
            nirs.append(props.get('NIR', 0))
            ndvis.append(props.get('NDVI', 0))

        n_pixels = len(reds)
        if n_pixels < size * size * 0.3:
            return None

        # Pad or truncate
        for lst in [reds, nirs, ndvis]:
            while len(lst) < size * size:
                lst.append(0)

        reds = reds[:size * size]
        nirs = nirs[:size * size]
        ndvis = ndvis[:size * size]

        patch = np.array([
            np.array(reds).reshape(size, size),
            np.array(nirs).reshape(size, size),
            np.array(ndvis).reshape(size, size)
        ], dtype=np.float32)

        patch = np.nan_to_num(patch, nan=0.0, posinf=1.0, neginf=0.0)
        return patch

    except Exception as e:
        return None


# ============================================================
# Download All Patches
# ============================================================
print("\n" + "=" * 60)
print(f"Downloading Satellite Patches ({len(grid_cells)} cells)")
print("=" * 60)
print(f"Image: {IMAGE_SIZE}×{IMAGE_SIZE} | Scale: {SCALE}m | Period: {YEAR_START} to {YEAR_END}")
print(f"Estimated time: ~{len(grid_cells) * 3 / 60:.0f} minutes\n")

all_patches = {}
failed_cells = []
start_time = time.time()

for idx, row in grid_cells.iterrows():
    cell_id = row['cell_id']
    lat = row['center_lat']
    lon = row['center_lon']

    # Skip if already downloaded
    patch_file = SATELLITE_DIR / f"{cell_id}.npy"
    if patch_file.exists():
        all_patches[cell_id] = np.load(patch_file)
        continue

    cell_num = len(all_patches) + len(failed_cells) + 1
    print(f"  [{cell_num}/{len(grid_cells)}] {cell_id} "
          f"(lat={lat:.2f}, lon={lon:.2f}) ... ", end='', flush=True)

    try:
        image, region = get_sentinel2_composite(lat, lon)
        patch = download_patch(image, region, cell_id)

        if patch is not None:
            np.save(patch_file, patch)
            all_patches[cell_id] = patch
            print(f"✓ NDVI=[{patch[2].min():.2f}, {patch[2].max():.2f}]")
        else:
            failed_cells.append(cell_id)
            print("✗ NO DATA")
    except Exception as e:
        failed_cells.append(cell_id)
        print(f"✗ ERROR: {str(e)[:50]}")

    # Rate limiting — GEE has quotas
    time.sleep(0.5)

    # Progress every 25 cells
    if cell_num % 25 == 0:
        elapsed = time.time() - start_time
        rate = cell_num / elapsed * 60
        remaining = (len(grid_cells) - cell_num) / max(rate / 60, 0.01)
        print(f"\n  --- Progress: {cell_num}/{len(grid_cells)} | "
              f"{rate:.0f} cells/min | ~{remaining/60:.0f} min remaining ---\n")

elapsed = time.time() - start_time
print(f"\n{'='*60}")
print(f"Download complete! Time: {elapsed/60:.1f} minutes")
print(f"  Successful: {len(all_patches)}")
print(f"  Failed: {len(failed_cells)}")

# ============================================================
# Save Combined Dataset
# ============================================================
print("\n" + "=" * 60)
print("Saving Combined Dataset")
print("=" * 60)

if len(all_patches) > 0:
    cell_ids = sorted(all_patches.keys())
    patches = np.stack([all_patches[cid] for cid in cell_ids], axis=0)

    print(f"Combined array shape: {patches.shape}")

    combined_file = PROCESSED_DIR / "satellite_patches.npz"
    np.savez_compressed(combined_file, patches=patches, cell_ids=np.array(cell_ids))
    print(f"Saved: {combined_file} ({combined_file.stat().st_size / 1e6:.1f} MB)")

    # Save cell ID list
    pd.DataFrame({'cell_id': cell_ids}).to_csv(
        PROCESSED_DIR / "satellite_cell_ids.csv", index=False
    )

# ============================================================
# Preview
# ============================================================
print(f"\n{'='*60}")
print("Updated Dataset Preview")
print(f"{'='*60}")

gbif_ids = set(grid_cells['cell_id'].values)
climate_ids_set = set(climate_cells['cell_id'].values)
satellite_ids = set(all_patches.keys())

common = gbif_ids & climate_ids_set & satellite_ids
print(f"""
  GBIF cells:      {len(gbif_ids)}
  Climate cells:   {len(climate_ids_set)}
  Satellite cells: {len(satellite_ids)}
  ✅ Common cells:  {len(common)}

  Expected splits:
    Train (70%): ~{int(len(common) * 0.70)} cells
    Val   (15%): ~{int(len(common) * 0.15)} cells
    Test  (15%): ~{int(len(common) * 0.15)} cells
""")

if len(common) >= 200:
    print("  ✅ ENOUGH FOR DEEP LEARNING! Proceed to Step 4.")
elif len(common) >= 100:
    print("  ⚠️ Borderline — DL may still struggle but worth trying.")
else:
    print("  ❌ Still too few. Check what went wrong.")

print(f"\n🚀 Now run step4_merge_dataset_fixed.py")