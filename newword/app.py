from flask import Flask, render_template, request, redirect, url_for, session
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import random

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Load the T5 model
tokenizer = AutoTokenizer.from_pretrained("google/t5-v1_1-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/t5-v1_1-base")

def generate_text(prompt, max_length=50):
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(inputs.input_ids, max_length=max_length, num_return_sequences=1)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/age', methods=['GET', 'POST'])
def age():
    if request.method == 'POST':
        age_group = request.form.get('age')
        session['age_group'] = age_group
        return redirect(url_for('level'))
    return render_template('age.html')

@app.route('/level', methods=['GET', 'POST'])
def level():
    if request.method == 'POST':
        english_level = request.form.get('level')
        session['english_level'] = english_level
        return redirect(url_for('new_word'))
    return render_template('level.html')

@app.route('/newword', methods=['GET', 'POST'])
def new_word():
    if 'new_word' not in session:
        # Generate a new word
        word_prompt = "Generate a unique word that is appropriate for vocabulary learning."
        word_response = model.generate(tokenizer.encode(word_prompt, return_tensors="pt"), max_length=10)
        word = tokenizer.decode(word_response[0], skip_special_tokens=True).strip()
        
        # Generate a definition for the word
        def_prompt = f"Provide a precise definition for the word '{word}'."
        def_response = model.generate(tokenizer.encode(def_prompt, return_tensors="pt"), max_length=50)
        definition = tokenizer.decode(def_response[0], skip_special_tokens=True).strip()
        
        # Generate synonyms for the word
        syn_prompt = f"List three synonyms for the word '{word}'."
        syn_response = model.generate(tokenizer.encode(syn_prompt, return_tensors="pt"), max_length=20)
        synonyms = tokenizer.decode(syn_response[0], skip_special_tokens=True).strip().split(", ")
        
        # Store in session
        session['new_word'] = word
        session['word_def'] = definition
        session['synonyms'] = synonyms

    return render_template('newword.html', word=session['new_word'], definition=session['word_def'], synonyms=session['synonyms'])


@app.route('/sentences', methods=['GET', 'POST'])
def sentences():
    if request.method == 'POST':
        return redirect(url_for('quiz'))
    
    sentence_prompt = f"Generate example sentences for the word {session['new_word']}."
    sentences = [generate_text(sentence_prompt) for _ in range(2)]
    
    return render_template('sentences.html', sentences=sentences)

@app.route('/quiz', methods=['GET', 'POST'])
def quiz():
    if request.method == 'POST':
        correct_answers = 0
        # Calculate the score based on user's answers
        for i in range(3):
            answer = request.form.get(f'answer_{i}')
            if answer == "correct":
                correct_answers += 1
        session['score'] = correct_answers
        return redirect(url_for('result'))

    # Generate quiz questions
    questions = [
        {
            "question": f"What is the meaning of the word {session['new_word']}?",
            "options": [
                session['word_def'],  # Correct answer
                "Option B",
                "Option C",
                "Option D"
            ],
            "correct": session['word_def']
        },
        {
            "question": f"Which word is closest in meaning to {session['new_word']}?",
            "options": session['synonyms'][:4],
            "correct": session['synonyms'][0]
        },
        {
            "question": f"Use {session['new_word']} correctly in a sentence:",
            "options": ["Sentence A", "Sentence B", "Sentence C", "Sentence D"],
            "correct": "Sentence A"  # Placeholder
        }
    ]
    return render_template('quiz.html', questions=questions)

@app.route('/result', methods=['GET'])
def result():
    score = session.get('score', 0)
    feedback = ["Try again later", "Can do much better", "Well done", "Great job!"][score]
    return render_template('result.html', score=score, feedback=feedback)

@app.route('/restart')
def restart():
    session.clear()
    return redirect(url_for('home'))

if __name__ == '__main__':
    app.run(debug=True)
