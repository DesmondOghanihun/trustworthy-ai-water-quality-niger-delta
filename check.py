import pandas as pd
df = pd.read_csv("data/processed/combined_with_real_satellite.csv")
bands = ["B02","B03","B04","B05","B06","B07","B08","B8A","B11","B12"]
clean = df[(df[bands] <= 1.0).all(axis=1)]
print(f"Before: {len(df)}, After glint filter: {len(clean)}")