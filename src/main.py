# main.py
import pandas as pd
import re
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from sklearn.model_selection import train_test_split

# 1. Load dataset (our provided balanced Romanized Telugu dataset)
df = pd.read_csv("../data/telugu_romanized_sentiraama.csv")  # <-- update path if needed

# 2. Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)  # remove non-alphabetic chars
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_text'] = df['sentence_romanized'].apply(clean_text)

# 3. Encode labels
label_map = {'Positive': 2, 'Neutral': 1, 'Negative': 0}  # matches our dataset labels
df['label'] = df['sentiment'].map(label_map)

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

# 5. Tokenization
tokenizer = Tokenizer(num_words=5000, oov_token='<OOV>')
tokenizer.fit_on_texts(X_train)
# Save tokenizer
import pickle
with open("../models/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)
print("Tokenizer saved!")

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

# 6. Padding sequences
max_len = 20
X_train_pad = pad_sequences(X_train_seq, maxlen=max_len, padding='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=max_len, padding='post')

# 7. Build LSTM model
vocab_size = len(tokenizer.word_index) + 1
model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=100, input_length=max_len),
    LSTM(128, dropout=0.2, recurrent_dropout=0.2),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(3, activation='softmax')  # 3 classes: Negative, Neutral, Positive
])

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# 8. Train model
history = model.fit(
    X_train_pad, y_train, 
    validation_split=0.2, 
    epochs=10, 
    batch_size=32
)

# 9. Save model
model.save("../models/telugu_sentiment_lstm.h5")

print("Model training completed and saved!")
