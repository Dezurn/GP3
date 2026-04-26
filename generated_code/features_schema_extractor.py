import pandas as pd
import json

INPUT_PATH = "/Users/dezurn/Desktop/СМАДиМО/ГП3/artifacts/features_dataset.csv"
OUTPUT_PATH = "/Users/dezurn/Desktop/СМАДиМО/ГП3/artifacts/features_schema.json"

df = pd.read_csv(INPUT_PATH)

schema = []

for col in df.columns:
    schema.append({
        "column": col,
        "sample_values": df[col].dropna()[:3].tolist()
    })

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(schema, f, ensure_ascii=False, indent=2)

print("Schema saved:", OUTPUT_PATH)