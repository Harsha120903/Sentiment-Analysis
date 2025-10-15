import pandas as pd

# Load reviews
df = pd.read_csv("../data/reviews.csv")  # Make sure reviews.csv is in the same folder
reviews = df['Review'].astype(str).tolist()

# Updated keyword lists based on your 100 reviews
positive_words = [
    "chakkaga", "super", "strong", "intense", "gripping", "thrilling", "bagundhi" , "nachindhi"
    "stylish", "impressive", "emotional", "fresh", "catchy", "smooth",
    "soothing", "neat", "impactful", "memorable", "exciting" ,"bagunayi"
]

negative_words = [
    "weak", "thin", "slow", "predictable", "dragging", "baagaledhu", "baledhu" , "nachaledhu",
    "short", "confusing", "dull", "ledhu" ,"worst" ]

neutral_words = [
    "simple", "ok", "average", "proper", "expected", "manchiga ledhu", "standard","konchem"
    "normal", "konchem weak", "koncham slow", "konchem dragging", "konchem predictable" , "ok ga undi", "undi" , "unayi"
]

# Function to generate label
def get_sentiment(review):
    review_lower = review.lower()
    pos_count = sum(word in review_lower for word in positive_words)
    neg_count = sum(word in review_lower for word in negative_words)
    neu_count = sum(word in review_lower for word in neutral_words)

    if pos_count > neg_count and pos_count >= neu_count:
        return "Positive"
    elif neg_count > pos_count and neg_count >= neu_count:
        return "Negative"
    else:
        return "Neutral"

# Apply function
df['Sentiment'] = df['Review'].apply(get_sentiment)

# Save results
df.to_csv("../data/reviews_with_labels.csv", index=False)
print("CSV saved with sentiment labels!")
