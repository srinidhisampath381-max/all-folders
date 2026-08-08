from flask import Flask, render_template, request
import random
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

app = Flask(__name__)

# Load the T5 model and tokenizer with the correct identifier
tokenizer = AutoTokenizer.from_pretrained("t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("t5-base")

# Load word list
def load_word_list():
    with open("data/word_list.txt") as file:
        words = file.readlines()
    return [word.strip() for word in words]

# Generate definition and example sentence using T5
def generate_word_details(word):
    # Format prompt for T5 model
    definition_prompt = f"Define the word: {word}"
    example_prompt = f"Use the word {word} in a sentence"

    # Encode and generate definition
    inputs = tokenizer(definition_prompt, return_tensors="pt")
    outputs = model.generate(**inputs)
    definition = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Encode and generate example
    inputs = tokenizer(example_prompt, return_tensors="pt")
    outputs = model.generate(**inputs)
    example = tokenizer.decode(outputs[0], skip_special_tokens=True)

    phonetic = "ˈfəˈnɛtɪk"  # Placeholder phonetic representation
    return definition, example, phonetic

# Placeholder quiz generation
def generate_quiz(word):
    question = f"What does '{word}' mean?"
    options = ["Option A", "Option B", "Option C", "Option D"]
    return question, options

# Routes
@app.route("/")
def home():
    words = load_word_list()
    word = random.choice(words)
    definition, example, phonetic = generate_word_details(word)
    return render_template("home.html", word=word, definition=definition, example=example, phonetic=phonetic)

@app.route("/quiz")
def quiz():
    word = random.choice(load_word_list())
    question, options = generate_quiz(word)
    return render_template("quiz.html", question=question, options=options)

if __name__ == "__main__":
    app.run(debug=True)
