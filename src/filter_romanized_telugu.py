# src/filter_romanized_telugu.py

import pandas as pd
import re
import os

# Function to check if text is Romanized Telugu
def is_romanized_telugu(text):
    # Keep only English letters and spaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    if not words:
        return False

    # Minimal English stopwords
    english_stopwords = set([
        'the', 'is', 'in', 'and', 'of', 'to', 'a', 'for', 'on', 'it', 'this', 'that', 'with'
    ])
    
    english_words_count = sum(1 for w in words if w.lower() in english_stopwords)
    ratio = english_words_count / len(words)
    
    # If less than 30% words are English, assume Romanized Telugu
    return ratio < 0.3

# Get the folder where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Input CSV path (absolute)
input_file = os.path.join(script_dir, "../data/youtube_telugu_comments.csv")

# Load CSV
df = pd.read_csv(input_file)

# Filter only Romanized Telugu
df_romanized = df[df['clean_text'].apply(is_romanized_telugu)]

# Keep only 'clean_text' column
df_romanized = df_romanized[['clean_text']]

# Ensure output folder exists
output_folder = os.path.join(script_dir, "../data")
os.makedirs(output_folder, exist_ok=True)

# Output CSV path (absolute)
output_file = os.path.join(output_folder, "youtube_telugu_romanized.csv")

# Save CSV
df_romanized.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"Saved {len(df_romanized)} Romanized Telugu comments to {output_file}")
