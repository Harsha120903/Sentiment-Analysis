# src/collect_youtube_comments.py

from youtube_comment_downloader import YoutubeCommentDownloader
import pandas as pd
import re
import os
import time
from requests.exceptions import ConnectionError

# Function to clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)  # remove URLs
    text = re.sub(r'[^a-z\u0C00-\u0C7F\s]', '', text)  # keep English and Telugu letters
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Initialize downloader
downloader = YoutubeCommentDownloader()

# Replace with your YouTube video URL
video_url = "https://www.youtube.com/watch?v=GWNrPJyRTcA&list=RDGWNrPJyRTcA&start_radio=1"

comments_list = []

print("Downloading comments...")

# Maximum number of comments to download
max_comments = 20000

for i, comment in enumerate(downloader.get_comments_from_url(video_url)):
    if i >= max_comments:
        break
    try:
        text = comment.get('text', '')
        cleaned = clean_text(text)
        if cleaned:
            comments_list.append({'original': text, 'clean_text': cleaned})
        if (i+1) % 100 == 0:
            print(f"{i+1} comments downloaded...")
    except ConnectionError:
        print("Connection error encountered. Retrying in 5 seconds...")
        time.sleep(5)
        continue
    except Exception as e:
        print(f"Skipped a comment due to error: {e}")
        continue

print(f"Collected {len(comments_list)} comments")

# Convert to DataFrame
df = pd.DataFrame(comments_list)

# Ensure the folder exists relative to this script
script_dir = os.path.dirname(os.path.abspath(__file__))
output_folder = os.path.join(script_dir, "../data")
os.makedirs(output_folder, exist_ok=True)

# Save to CSV
output_file = os.path.join(output_folder, "youtube_telugu_comments.csv")
df.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"Saved to {output_file}")
