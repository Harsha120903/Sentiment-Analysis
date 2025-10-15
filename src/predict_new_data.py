# src/predict_new_data.py
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# Paths
MODEL_PATH = "../models/telugu_sentiment_lstm.h5"  # your trained model
TOKENIZER_PATH = "../models/tokenizer.pkl"         # saved tokenizer

# Load model
model = load_model(MODEL_PATH)
print("Model loaded!")

# Load tokenizer
with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)
print("Tokenizer loaded!")

# Preprocessing function (same as training)
def clean_text(text):
    text = text.lower()
    # Add any additional cleaning steps you used during training
    return text
    
# Max length used in training
MAX_LEN = 20

print("Enter Telugu sentences (Romanized). Type 'exit' to quit.")

while True:
    sentence = input(">> ")
    if sentence.lower() in ['exit', 'quit']:
        print("Exiting...")
        break

    cleaned = clean_text(sentence)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post')

    prediction = model.predict(padded)[0]
    predicted_class = prediction.argmax()  # for multi-class classification
    label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
    sentiment = label_map[predicted_class]

    print(f"Predicted sentiment: {sentiment}\n")
