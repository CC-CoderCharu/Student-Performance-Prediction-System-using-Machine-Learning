import urllib.request
import pandas as pd
import os

url = "https://raw.githubusercontent.com/arunk13/MSDA-Assignments/master/IS607Fall2015/Assignment3/student-mat.csv"
target_dir = "Student_Performance_Prediction_System/Dataset"
target_path = os.path.join(target_dir, "student-mat.csv")

print(f"Downloading dataset from {url}...")
urllib.request.urlretrieve(url, target_path)
print("Download complete. Verifying content...")

# Verify by loading
df = pd.read_csv(target_path, sep=";")
print(f"Dataset successfully loaded!")
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("First 3 rows:")
print(df.head(3))
