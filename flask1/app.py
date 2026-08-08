from flask import Flask, render_template, request, redirect, session
import joblib
app = Flask(__name__)
app.secret_key = 'your_secret_key'
model = joblib.load('model1.pk1')
if __name__ == '__main__':
    app.run(debug=True)
