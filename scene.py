import rasterio
from pathlib import Path
from rasterio.windows import Window
import glob

# Find the first band file in your downloaded .SAFE folder
safe_dirs = glob.glob(r"E:\TRUSTWORTHYAI\project\data\satellite\raw\*.SAFE")
print(f"Found {len(safe_dirs)} SAFE folders")

if safe_dirs:
    safe = Path(safe_dirs[0])
    print(f"Inspecting: {safe.name}")
    
    # Find B04 (Red) band
    b04_files = list(safe.glob("**/IMG_DATA/R10m/*_B04_10m.jp2"))
    if not b04_files:
        b04_files = list(safe.glob("**/IMG_DATA/R20m/*_B04_20m.jp2"))
    
    if b04_files:
        b04 = b04_files[0]
        print(f"Band file: {b04}")
        
        with rasterio.open(b04) as src:
            print(f"  CRS: {src.crs}")
            print(f"  Shape: {src.height} x {src.width}")
            print(f"  Bounds: {src.bounds}")
            print(f"  NoData value: {src.nodata}")
            
            # Try to read a pixel at your first sample coordinate
            lat, lon = 5.6359, 5.4687  # SAMPLE_0001
            try:
                row, col = src.index(lon, lat)
                print(f"  Sample coordinate ({lat}, {lon}) -> row={row}, col={col}")
                
                if 0 <= row < src.height and 0 <= col < src.width:
                    window = Window(col, row, 1, 1)
                    val = src.read(1, window=window)
                    print(f"  Raw pixel value: {val}")
                else:
                    print(f"  Coordinate is OUTSIDE raster bounds")
            except Exception as e:
                print(f"  Error: {e}")
    else:
        print("No B04 band file found")