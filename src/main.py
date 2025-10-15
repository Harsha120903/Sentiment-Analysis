# main.py
import pandas as pd
import re
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import pickle

# 1. Load dataset
df = pd.read_csv("../data/reviews_with_labels.csv")  # Update path if needed

# 2. Clean text (must match preprocessing used in prediction)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)  # remove non-alphabetic chars
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_text'] = df['Review'].apply(clean_text)

# 3. Encode labels
label_map = {'Positive': 2, 'Neutral': 1, 'Negative': 0}
df['label'] = df['Sentiment'].map(label_map)

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

# 5. Tokenization
tokenizer = Tokenizer(num_words=5000, oov_token='<OOV>')
tokenizer.fit_on_texts(X_train)

# Save tokenizer
with open("../models/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)
print("Tokenizer saved!")

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

# 6. Padding sequences
max_len = 25  # slightly longer to capture more context
X_train_pad = pad_sequences(X_train_seq, maxlen=max_len, padding='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=max_len, padding='post')

# 7. Compute class weights to handle Neutral bias
class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weights_dict = dict(enumerate(class_weights))
print("Class weights:", class_weights_dict)

# 8. Build LSTM model (Bidirectional LSTM helps capture context better)
vocab_size = len(tokenizer.word_index) + 1
model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=100, input_length=max_len),
    Bidirectional(LSTM(64, dropout=0.2, recurrent_dropout=0.2)),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(3, activation='softmax')
])

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# 9. Train model with class weights
history = model.fit(
    X_train_pad, y_train,
    validation_split=0.2,
    epochs=20,           # increased epochs to let model learn
    batch_size=16,       # smaller batch size for small dataset
    class_weight=class_weights_dict
)

# 10. Save model
model.save("../models/telugu_sentiment_lstm.h5")
print("Model training completed and saved!")
