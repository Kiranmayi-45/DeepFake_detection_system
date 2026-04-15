import pandas as pd
import os

csv_path = r"c:\Users\Kiranmayi\Major_Porject'26\DeepFake_detection_system\datasets\fakeavceleb_100.csv"
df = pd.read_csv(csv_path)

print(f"Total entries in CSV: {len(df)}")
for path in df['video_path'][:10]:
    exists = os.path.exists(path)
    print(f"Path: {path} | Exists: {exists}")
