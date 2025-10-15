import pandas as pd

# Load the CSV file
df = pd.read_csv("../data/telugu_romanized_sentiraama.csv", header=None, names=['comment', 'label'])

# Keep only 'comment' column and remove duplicates
df_unique = df[['comment']].drop_duplicates()

# Save to a new CSV
df_unique.to_csv("../data/pure_unique_telugu_comments.csv", index=False)

print("Filtered and unique comments saved to 'pure_unique_telugu_comments.csv'")
