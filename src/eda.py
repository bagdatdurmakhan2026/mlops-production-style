from pathlib import Path

import pandas as pd

data_path = Path(__file__).resolve().parent.parent / "data" / "yelp-restaurants.csv"
df = pd.read_csv(data_path)
print(df.info())
print(df.head())
print(df["stars"].head(10))
print(df["categories"].value_counts().head(20))
