// This function validates the age selection form
function validateAgeForm() {
    const ageOptions = document.querySelectorAll('input[name="age"]');
    let selected = false;

    ageOptions.forEach(option => {
        if (option.checked) {
            selected = true;
        }
    });

    if (!selected) {
        alert('Please select your age group.');
        return false; // Prevent form submission
    }
    return true; // Allow form submission
}

// This function validates the level selection form
function validateLevelForm() {
    const levelOptions = document.querySelectorAll('input[name="level"]');
    let selected = false;

    levelOptions.forEach(option => {
        if (option.checked) {
            selected = true;
        }
    });

    if (!selected) {
        alert('Please select your English level.');
        return false; // Prevent form submission
    }
    return true; // Allow form submission
}

// This function validates the quiz submission form
function validateQuizForm() {
    const quizQuestions = document.querySelectorAll('.quiz-question');
    let allAnswered = true;

    quizQuestions.forEach(question => {
        const options = question.querySelectorAll('input[type="radio"]');
        let answered = false;

        options.forEach(option => {
            if (option.checked) {
                answered = true;
            }
        });

        if (!answered) {
            allAnswered = false;
        }
    });

    if (!allAnswered) {
        alert('Please answer all quiz questions before submitting.');
        return false; // Prevent form submission
    }
    return true; // Allow form submission
}

// Attach validation functions to the respective forms
document.addEventListener("DOMContentLoaded", () => {
    const ageForm = document.querySelector('form[action="/age"]');
    const levelForm = document.querySelector('form[action="/level"]');
    const quizForm = document.querySelector('form[action="/quiz"]');

    if (ageForm) {
        ageForm.onsubmit = function() {
            return validateAgeForm();
        };
    }

    if (levelForm) {
        levelForm.onsubmit = function() {
            return validateLevelForm();
        };
    }

    if (quizForm) {
        quizForm.onsubmit = function() {
            return validateQuizForm();
        };
    }
});
