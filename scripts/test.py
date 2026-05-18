
import os, netCDF4, glob

data_dir = '../data/2020/'
files = sorted(glob.glob(data_dir + 'patches_*.nc'))
for fn in files:
    try:
        with netCDF4.Dataset(fn, 'r') as ds:
            _ = ds['patch_times'][:]
        print(f'OK: {os.path.basename(fn)}')
    except Exception as e:
        print(f'CORRUPTED: {os.path.basename(fn)} -> {e}')