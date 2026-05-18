"""
convert_nhabe_to_nc.py
----------------------
Converts Nha Be IRIS/Sigmet radar files (.RAW*) to the NetCDF4 patch
format used by the c4dl-multi model.

Usage (run from scripts/ directory):
    python convert_nhabe_to_nc.py

Output:
    ../data/nhabe/patches_RZC_nhabe.nc
"""

import os
import sys
import glob
import datetime
import numpy as np
import netCDF4
from scipy.interpolate import griddata

# Add project root so c4dlmulti is importable
SCRIPTS_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
sys.path.insert(0, PROJECT_ROOT)

try:
    import wradlib as wrl
except ImportError:
    print("Installing wradlib...")
    os.system(f"{sys.executable} -m pip install wradlib --break-system-packages -q")
    import wradlib as wrl

# -----------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------
RADAR_LAT   = 10.659610088914633
RADAR_LON   = 106.72833329066634
RADAR_ALT   = 10.0        # metres
RANGE_RES   = 600.0       # metres per bin (60000 cm = 600m)
NBINS       = 500
GRID_SIZE   = 256         # pixels (256 km × 256 km at 1km resolution)
GRID_RES    = 1000        # metres per pixel
PATCH_SIZE  = 32          # pixels per patch (32 km × 32 km)
N_SCALE     = 65536       # number of quantization levels

# Z-R relationship: Z = a * R^b
ZR_A = 200.0
ZR_B = 1.6

# Input/output directories
DATA_DIR   = os.path.join(PROJECT_ROOT, "data", "nhabe")
OUTPUT_DIR = DATA_DIR
os.makedirs(OUTPUT_DIR, exist_ok=True)


# -----------------------------------------------------------------------
# STEP 1: Build rain-rate scale (same method as author's utils.py)
# -----------------------------------------------------------------------
def make_rzc_scale(n=N_SCALE, r_min=0.01, r_max=200.0):
    """Build log-spaced rain rate lookup table matching Swiss RZC format."""
    scale = np.zeros(n, dtype=np.float32)
    scale[1:] = np.logspace(np.log10(r_min), np.log10(r_max), n-1)
    return scale


def quantize_rain(R, scale):
    """Convert rain rate array to uint16 indices into scale."""
    out = np.zeros(R.shape, dtype=np.uint16)
    log_scale = np.log10(scale[1:])  # skip zero entry
    log_R = np.where(R > scale[1], np.log10(np.maximum(R, scale[1])), -np.inf)
    for idx in np.ndindex(R.shape):
        r = R[idx]
        if r < scale[1]:
            out[idx] = 0
            continue
        lr = np.log10(r)
        if lr >= log_scale[-1]:
            out[idx] = len(log_scale)
        else:
            pos = np.searchsorted(log_scale, lr)
            out[idx] = pos + 1  # +1 to leave space for zero
    return out


# -----------------------------------------------------------------------
# STEP 2: Read one IRIS file and return 2D rain-rate grid
# -----------------------------------------------------------------------
def read_iris_to_grid(filepath):
    """Read IRIS RAW file, convert to Cartesian rain rate grid."""
    result = wrl.io.read_iris(filepath)

    # Use lowest elevation sweep
    sweep  = result['data'][1]['sweep_data']
    dbz    = sweep['DB_DBZ2']   # (nrays, nbins)
    azi    = sweep['azimuth']   # degrees
    el     = sweep['elevation'].mean()

    # Get scan timestamp
    ic   = result['ingest_header']['ingest_configuration']
    t    = ic['volume_scan_start_time']
    ts   = int(t.timestamp())

    ranges = (np.arange(NBINS) + 0.5) * RANGE_RES

    # Polar → Cartesian (AEQD projection centred on radar)
    coords_xyz, _ = wrl.georef.spherical_to_xyz(
        ranges, azi, el, (RADAR_LON, RADAR_LAT, RADAR_ALT)
    )
    coords_xyz = coords_xyz[0]
    x = coords_xyz[..., 0]  # easting (m)
    y = coords_xyz[..., 1]  # northing (m)

    # Build Cartesian grid
    half = GRID_SIZE * GRID_RES / 2
    xi   = np.linspace(-half, half, GRID_SIZE)
    yi   = np.linspace(-half, half, GRID_SIZE)
    Xi, Yi = np.meshgrid(xi, yi)

    # Grid interpolation (nearest neighbour)
    valid   = dbz > -300
    grid_dbz = griddata(
        (x[valid].ravel(), y[valid].ravel()),
        dbz[valid].ravel(),
        (Xi, Yi),
        method='nearest',
        fill_value=np.nan
    )

    # DBZ → rain rate
    R = wrl.zr.z_to_r(wrl.trafo.idecibel(grid_dbz), a=ZR_A, b=ZR_B)
    R = np.where(np.isnan(grid_dbz), 0.0, R)
    R = np.clip(R, 0, 500).astype(np.float32)

    return R, ts


# -----------------------------------------------------------------------
# STEP 3: Split grid into 32×32 patches
# -----------------------------------------------------------------------
def grid_to_patches(grid, timestamp, scale):
    """
    Split a 256×256 grid into 32×32 patches.
    Returns patches (uint16), coords, times for non-zero and zero patches.
    """
    n_patches_per_side = GRID_SIZE // PATCH_SIZE  # 8
    patches      = []
    patch_coords = []
    patch_times  = []
    zero_coords  = []
    zero_times   = []

    for i in range(n_patches_per_side):
        for j in range(n_patches_per_side):
            patch = grid[
                i*PATCH_SIZE:(i+1)*PATCH_SIZE,
                j*PATCH_SIZE:(j+1)*PATCH_SIZE
            ]

            # Quantize patch to uint16
            patch_q = quantize_rain(patch, scale)

            if patch_q.max() > 0:
                patches.append(patch_q)
                patch_coords.append([i, j])
                patch_times.append(timestamp)
            else:
                zero_coords.append([i, j])
                zero_times.append(timestamp)

    return patches, patch_coords, patch_times, zero_coords, zero_times


# -----------------------------------------------------------------------
# STEP 4: Main — process all files and save .nc
# -----------------------------------------------------------------------
def main():
    # Find all IRIS files in nhabe directory
    patterns = [
        os.path.join(DATA_DIR, "*.RAW*"),
        os.path.join(DATA_DIR, "*.raw*"),
        os.path.join(DATA_DIR, "NHB*"),
    ]
    files = []
    for pat in patterns:
        files.extend(glob.glob(pat))
    files = sorted(set(files))

    if not files:
        print(f"ERROR: No IRIS radar files found in {DATA_DIR}")
        print("Expected files like: NHB220101000013.RAWY31F")
        sys.exit(1)

    print(f"Found {len(files)} radar files in {DATA_DIR}")

    # Build scale lookup table
    scale = make_rzc_scale()
    print(f"Scale: {N_SCALE} levels from {scale[1]:.4f} to {scale[-1]:.1f} mm/h")

    # Process all files
    all_patches      = []
    all_patch_coords = []
    all_patch_times  = []
    all_zero_coords  = []
    all_zero_times   = []

    for (k, fp) in enumerate(files):
        print(f"  [{k+1}/{len(files)}] {os.path.basename(fp)}", end=' ... ')
        try:
            R, ts = read_iris_to_grid(fp)
            patches, p_coords, p_times, z_coords, z_times = grid_to_patches(
                R, ts, scale
            )
            all_patches.extend(patches)
            all_patch_coords.extend(p_coords)
            all_patch_times.extend(p_times)
            all_zero_coords.extend(z_coords)
            all_zero_times.extend(z_times)
            print(f"OK ({len(patches)} patches, {len(z_coords)} zero patches)")
        except Exception as e:
            print(f"FAILED: {e}")
            continue

    if not all_patches:
        print("ERROR: No patches extracted from any file.")
        sys.exit(1)

    # Stack arrays
    patches_arr = np.stack(all_patches).astype(np.uint16)  # (N, 32, 32)
    coords_arr  = np.array(all_patch_coords, dtype=np.uint16)
    times_arr   = np.array(all_patch_times,  dtype=np.int64)

    if all_zero_coords:
        z_coords_arr = np.array(all_zero_coords, dtype=np.uint16)
        z_times_arr  = np.array(all_zero_times,  dtype=np.int64)
    else:
        z_coords_arr = np.empty((0, 2), dtype=np.uint16)
        z_times_arr  = np.empty(0,      dtype=np.int64)

    print(f"\nTotal patches:      {len(all_patches)}")
    print(f"Total zero patches: {len(all_zero_coords)}")
    print(f"Patches array:      {patches_arr.shape} {patches_arr.dtype}")

    # Save to NetCDF4
    out_path = os.path.join(OUTPUT_DIR, "patches_RZC_nhabe.nc")
    with netCDF4.Dataset(out_path, 'w') as ds:
        ds.zero_value = np.float32(0.0)

        # Dimensions
        ds.createDimension('patch',  patches_arr.shape[0])
        ds.createDimension('pi',     PATCH_SIZE)
        ds.createDimension('pj',     PATCH_SIZE)
        ds.createDimension('coord',  2)
        ds.createDimension('scale',  N_SCALE)

        if z_coords_arr.shape[0] > 0:
            ds.createDimension('zero_patch', z_coords_arr.shape[0])
        else:
            ds.createDimension('zero_patch', 0)

        # Variables
        v = ds.createVariable('patches', 'u2', ('patch', 'pi', 'pj'),
                               zlib=True, complevel=4)
        v[:] = patches_arr

        v = ds.createVariable('patch_coords', 'u2', ('patch', 'coord'))
        v[:] = coords_arr

        v = ds.createVariable('patch_times', 'i8', ('patch',))
        v[:] = times_arr

        v = ds.createVariable('zero_patch_coords', 'u2', ('zero_patch', 'coord'))
        if z_coords_arr.shape[0] > 0:
            v[:] = z_coords_arr

        v = ds.createVariable('zero_patch_times', 'i8', ('zero_patch',))
        if z_times_arr.shape[0] > 0:
            v[:] = z_times_arr

        v = ds.createVariable('scale', 'f4', ('scale',))
        v[:] = scale

    print(f"\nSaved: {out_path}")
    print("Done! Now run the model with --data_dir ../data/nhabe")


if __name__ == "__main__":
    main()
