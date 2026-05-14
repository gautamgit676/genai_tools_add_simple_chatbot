from google import genai

client = genai.Client(api_key='AIzaSyBQPoNqAqNDRP3lHeS5xnO1XPeVobs-1zM')
model="gemini-3-flash-preview",
import json

import json

FILE = "chat.json"

def load_history():
    try:
        with open(FILE, "r") as f:
            return json.load(f)
    except:
        return []

def save_history(history):
    with open(FILE, "w") as f:
        json.dump(history, f)

history = load_history()

while True:
    user_input = input("You: ")

    history.append({"role": "user", "parts": [user_input]})

    response = model.generate_content(history)
    reply = response.text

    print("AI:", reply)

    history.append({"role": "model", "parts": [reply]})

    save_history(history)