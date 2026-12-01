import pandas as pd

file_path = r"C:\Users\ALI TRADER\Downloads\mental-heath-in-tech-2016_20161114.csv\mental-heath-in-tech-2016_20161114.csv"

df = pd.read_csv(file_path)

target = "Have you ever sought treatment for a mental health issue from a mental health professional?"

# Remove target and obvious leakage-risk questions
excluded_words = [
    "treatment",
    "diagnos",
    "medical leave",
    "anonymity",
    "previous employer",
    "mental health disorder"
]

excluded_columns = [
    col for col in df.columns
    if any(word in col.lower() for word in excluded_words)
]

# Keep target separate
X = df.drop(columns=[target] + excluded_columns, errors="ignore")
y = df[target]

print("Feature shape:", X.shape)
print("Target shape:", y.shape)
print("Target counts:")
print(y.value_counts())

print("\nExcluded columns:")
for col in excluded_columns:
    print("-", col)
    