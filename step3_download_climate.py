"""
Step 3: Download Satellite Imagery (Sentinel-2 via Google Earth Engine)
- Downloads cloud-free composite for each grid cell
- Extracts Red, NIR, NDVI bands
- Saves as numpy arrays

Author: Uday Agrawal
Project: Multimodal Biodiversity Estimation

PREREQUISITES:
  1. Google Earth Engine account (free): https://earthengine.google.com/
  2. pip install earthengine-api
  3. Run: earthengine authenticate
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
import time

# ============================================================
# CONFIGURATION
# ============================================================

LAT_MIN, LAT_MAX = 8.0, 11.5
LON_MIN, LON_MAX = -86.0, -82.5
GRID_RESOLUTION = 0.25

PROCESSED_DIR = Path("data/processed")
SATELLITE_DIR = Path("data/satellite")
SATELLITE_DIR.mkdir(parents=True, exist_ok=True)

# Image settings
IMAGE_SIZE = 64           # 64x64 pixel patches
SCALE = 500               # 500 meters per pixel (so 64*500 = 32km coverage)
YEAR_START = '2020-01-01'
YEAR_END = '2023-12-31'   # Multi-year composite for cloud-free result
MAX_CLOUD_PERCENT = 20    # Max cloud cover percentage per scene

# ============================================================
# STEP 0: Setup Earth Engine
# ============================================================
print("=" * 60)
print("STEP 0: Setting Up Google Earth Engine")
print("=" * 60)

try:
    import ee
except ImportError:
    print("Installing earthengine-api...")
    os.system("pip install earthengine-api")
    import ee

# Authenticate and initialize
try:
    ee.Initialize(project="gen-lang-client-0470950303")
    print("Earth Engine initialized successfully!")
except Exception:
    print("Authenticating with Earth Engine...")
    print("A browser window will open — log in with your Google account.\n")
    ee.Authenticate()
    ee.Initialize()
    print("Earth Engine authenticated and initialized!")

# ============================================================
# STEP 1: Load Grid Cells
# ============================================================
print("\n" + "=" * 60)
print("STEP 1: Loading Grid Cells")
print("=" * 60)

grid_file = PROCESSED_DIR / "costa_rica_grid_cells.csv"

if grid_file.exists():
    grid_cells = pd.read_csv(grid_file)
    print(f"Loaded {len(grid_cells)} grid cells from Step 1")
else:
    # Create all possible cells (will filter later)
    print("Step 1 output not found — creating ALL possible grid cells")
    lats = np.arange(LAT_MIN, LAT_MAX, GRID_RESOLUTION)
    lons = np.arange(LON_MIN, LON_MAX, GRID_RESOLUTION)

    cells = []
    for lat in lats:
        for lon in lons:
            cells.append({
                'cell_id': f"{lat}_{lon}",
                'center_lat': lat + GRID_RESOLUTION / 2,
                'center_lon': lon + GRID_RESOLUTION / 2,
            })
    grid_cells = pd.DataFrame(cells)
    print(f"Created {len(grid_cells)} potential grid cells")

print(f"Will download {len(grid_cells)} satellite patches")

# ============================================================
# STEP 2: Define Satellite Image Functions
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Preparing Satellite Image Pipeline")
print("=" * 60)


def mask_s2_clouds(image):
    """
    Mask clouds in Sentinel-2 image using the QA60 band.
    QA60 has bit 10 (opaque clouds) and bit 11 (cirrus).
    """
    qa = image.select('QA60')
    # Bits 10 and 11 are clouds and cirrus
    cloud_bit_mask = 1 << 10
    cirrus_bit_mask = 1 << 11
    # Both flags should be zero = clear conditions
    mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(
        qa.bitwiseAnd(cirrus_bit_mask).eq(0)
    )
    return image.updateMask(mask)


def get_sentinel2_composite(center_lat, center_lon, buffer_meters=16000):
    """
    Get a cloud-free Sentinel-2 composite for a given location.

    Returns a 3-band image: [Red, NIR, NDVI]

    Args:
        center_lat: Center latitude of the grid cell
        center_lon: Center longitude of the grid cell
        buffer_meters: Half-width of the area to cover (default 16km = 32km total)
    """
    # Define the area of interest
    point = ee.Geometry.Point([center_lon, center_lat])
    region = point.buffer(buffer_meters).bounds()

    # Get Sentinel-2 Surface Reflectance collection
    collection = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterBounds(region)
        .filterDate(YEAR_START, YEAR_END)
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', MAX_CLOUD_PERCENT))
        .map(mask_s2_clouds)
    )

    # Create median composite (reduces remaining cloud artifacts)
    composite = collection.median()

    # Select Red (B4) and NIR (B8) bands
    red = composite.select('B4').rename('Red')
    nir = composite.select('B8').rename('NIR')

    # Compute NDVI
    ndvi = nir.subtract(red).divide(nir.add(red)).rename('NDVI')

    # Combine into 3-band image
    image = red.addBands(nir).addBands(ndvi)

    return image, region


def download_patch(image, region, cell_id, scale=SCALE, size=IMAGE_SIZE):
    """
    Download an image patch as a numpy array.

    Returns:
        numpy array of shape (3, size, size) — [Red, NIR, NDVI]
        or None if download fails
    """
    try:
        # Sample the image at the specified scale
        # getRegion returns a list of [lon, lat, band1, band2, ...]
        result = image.sample(
            region=region,
            scale=scale,
            numPixels=size * size,
            seed=42,
            geometries=False
        ).getInfo()

        if result['features'] is None or len(result['features']) == 0:
            return None

        # Extract band values
        reds = []
        nirs = []
        ndvis = []

        for feature in result['features']:
            props = feature['properties']
            reds.append(props.get('Red', 0))
            nirs.append(props.get('NIR', 0))
            ndvis.append(props.get('NDVI', 0))

        n_pixels = len(reds)

        if n_pixels < size * size * 0.5:
            # Too few valid pixels (>50% missing)
            return None

        # Pad if needed
        while len(reds) < size * size:
            reds.append(0)
            nirs.append(0)
            ndvis.append(0)

        # Truncate if too many
        reds = reds[:size * size]
        nirs = nirs[:size * size]
        ndvis = ndvis[:size * size]

        # Reshape to (3, H, W)
        patch = np.array([
            np.array(reds).reshape(size, size),
            np.array(nirs).reshape(size, size),
            np.array(ndvis).reshape(size, size)
        ], dtype=np.float32)

        # Handle NaN/Inf
        patch = np.nan_to_num(patch, nan=0.0, posinf=1.0, neginf=0.0)

        return patch

    except Exception as e:
        print(f"    Error for {cell_id}: {e}")
        return None


# ============================================================
# ALTERNATIVE: Use getDownloadURL for more reliable downloads
# ============================================================
def download_patch_v2(image, region, cell_id, scale=SCALE, size=IMAGE_SIZE):
    """
    Alternative download method using getThumbUrl.
    More reliable but slightly different approach.

    Returns numpy array of shape (3, size, size)
    """
    try:
        # Use reduceRegion for the entire cell area
        # This gives us a single mean value per band for simplicity
        # OR we can use getRegion for full spatial detail

        # For the CNN approach, we want spatial detail, so use sampleRectangle
        patch_data = image.sampleRectangle(
            region=region,
            defaultValue=0
        ).getInfo()

        # Extract arrays
        red = np.array(patch_data['properties']['Red'], dtype=np.float32)
        nir = np.array(patch_data['properties']['NIR'], dtype=np.float32)
        ndvi = np.array(patch_data['properties']['NDVI'], dtype=np.float32)

        # Resize to target size
        from skimage.transform import resize
        red = resize(red, (size, size), preserve_range=True)
        nir = resize(nir, (size, size), preserve_range=True)
        ndvi = resize(ndvi, (size, size), preserve_range=True)

        # Stack into (3, H, W)
        patch = np.stack([red, nir, ndvi], axis=0).astype(np.float32)

        # Handle NaN/Inf
        patch = np.nan_to_num(patch, nan=0.0, posinf=1.0, neginf=0.0)

        return patch

    except Exception as e:
        print(f"    Error (v2) for {cell_id}: {e}")
        return None


# ============================================================
# STEP 3: Download All Patches
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Downloading Satellite Patches")
print("=" * 60)
print(f"Total cells to process: {len(grid_cells)}")
print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE} pixels, 3 bands (Red, NIR, NDVI)")
print(f"Scale: {SCALE}m per pixel")
print(f"Date range: {YEAR_START} to {YEAR_END}")
print()

all_patches = {}
failed_cells = []
start_time = time.time()

for idx, row in grid_cells.iterrows():
    cell_id = row['cell_id']
    lat = row['center_lat']
    lon = row['center_lon']

    # Check if already downloaded
    patch_file = SATELLITE_DIR / f"{cell_id}.npy"
    if patch_file.exists():
        print(f"  [{idx+1}/{len(grid_cells)}] {cell_id} — already downloaded, skipping")
        all_patches[cell_id] = np.load(patch_file)
        continue

    print(f"  [{idx+1}/{len(grid_cells)}] {cell_id} "
          f"(lat={lat:.2f}, lon={lon:.2f}) ... ", end='', flush=True)

    # Get the composite image
    image, region = get_sentinel2_composite(lat, lon)

    # Try download method 1
    patch = download_patch(image, region, cell_id)

    # If method 1 fails, try method 2
    if patch is None:
        patch = download_patch_v2(image, region, cell_id)

    if patch is not None:
        # Save individual patch
        np.save(patch_file, patch)
        all_patches[cell_id] = patch
        print(f"✓ shape={patch.shape}, "
              f"NDVI range=[{patch[2].min():.2f}, {patch[2].max():.2f}]")
    else:
        failed_cells.append(cell_id)
        print("✗ FAILED")

    # Respect GEE rate limits
    time.sleep(1)

    # Progress update every 10 cells
    if (idx + 1) % 10 == 0:
        elapsed = time.time() - start_time
        rate = (idx + 1) / elapsed * 60  # cells per minute
        remaining = (len(grid_cells) - idx - 1) / (rate / 60)
        print(f"\n  --- Progress: {idx+1}/{len(grid_cells)} | "
              f"{rate:.1f} cells/min | "
              f"~{remaining:.0f}s remaining ---\n")

elapsed = time.time() - start_time
print(f"\nDownload complete! Time: {elapsed:.0f}s")
print(f"  Successful: {len(all_patches)}")
print(f"  Failed: {len(failed_cells)}")

if failed_cells:
    print(f"\n  Failed cells: {failed_cells}")

# ============================================================
# STEP 4: Combine and Save All Patches
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Saving Combined Dataset")
print("=" * 60)

if len(all_patches) > 0:
    # Save as a single npz file (efficient for Kaggle upload)
    cell_ids = list(all_patches.keys())
    patches = np.stack([all_patches[cid] for cid in cell_ids], axis=0)

    print(f"Combined array shape: {patches.shape}")
    print(f"  → ({len(cell_ids)} cells, 3 bands, {IMAGE_SIZE}px, {IMAGE_SIZE}px)")

    # Save combined file
    combined_file = PROCESSED_DIR / "satellite_patches.npz"
    np.savez_compressed(
        combined_file,
        patches=patches,
        cell_ids=np.array(cell_ids)
    )
    print(f"Saved to: {combined_file}")
    print(f"File size: {combined_file.stat().st_size / 1e6:.1f} MB")

    # Save list of successful cell IDs
    success_df = pd.DataFrame({'cell_id': cell_ids})
    success_df.to_csv(PROCESSED_DIR / "satellite_cell_ids.csv", index=False)

# ============================================================
# STEP 5: Visualization
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Visualization")
print("=" * 60)

try:
    import matplotlib.pyplot as plt

    # Show sample patches
    n_show = min(8, len(all_patches))
    sample_ids = list(all_patches.keys())[:n_show]

    fig, axes = plt.subplots(3, n_show, figsize=(n_show * 3, 9))

    band_names = ['Red', 'NIR', 'NDVI']

    for col, cell_id in enumerate(sample_ids):
        patch = all_patches[cell_id]

        for band in range(3):
            ax = axes[band, col] if n_show > 1 else axes[band]
            im = ax.imshow(patch[band], cmap='viridis' if band < 2 else 'RdYlGn')
            ax.set_title(f"{band_names[band]}\n{cell_id}" if band == 0 else '')
            ax.axis('off')

            if col == 0:
                ax.set_ylabel(band_names[band], fontsize=12)

    plt.suptitle('Sample Satellite Patches (Red, NIR, NDVI)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(PROCESSED_DIR / "satellite_sample_patches.png",
                dpi=150, bbox_inches='tight')
    print("Saved plot: data/processed/satellite_sample_patches.png")
    plt.show()

except ImportError:
    print("matplotlib not installed — skipping visualization")


# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("✅ STEP 3 COMPLETE — SATELLITE DATA READY")
print("=" * 60)
print(f"""
Files produced:
  📦 data/processed/satellite_patches.npz  — All patches combined
  📄 data/processed/satellite_cell_ids.csv — Cell IDs with valid patches
  📁 data/satellite/*.npy                  — Individual patches (backup)

Stats:
  Cells with satellite data: {len(all_patches)}
  Patch shape per cell: (3, {IMAGE_SIZE}, {IMAGE_SIZE})
  Bands: Red, NIR, NDVI
  Total size: ~{len(all_patches) * IMAGE_SIZE * IMAGE_SIZE * 3 * 4 / 1e6:.1f} MB

NEXT STEP: Run step4_merge_dataset.py to combine all data
""")