from flask import Flask, render_template, request
from transformers import pipeline

app = Flask(__name__)

# ---------- Hugging Face Model Setup ----------
# BART is much better than FLAN or T5 for explanation rewriting
MODEL_NAME = "facebook/bart-large-cnn"

simplifier = pipeline(
    "summarization",
    model=MODEL_NAME
)

# ---------- Heuristic fallback (business language rewrite) ----------

def heuristic_user_message(technical_text: str) -> str:
    t = technical_text.lower()

    # Default messaging
    area = "Some parts of our application"
    impact = "may not work properly or may be slower than usual."
    cause = ""

    # Payment failures
    if any(k in t for k in ["payment", "checkout", "card", "gateway", "authorization"]):
        area = "Payment and checkout"
        impact = "may fail or take longer than expected."
        cause = "This is due to issues in the payment processing system."

    # Order / queue delays
    elif any(k in t for k in ["kafka", "queue", "lag", "backlog", "consumer"]):
        area = "Order updates or background tasks"
        impact = "may be delayed."
        cause = "This is due to congestion in processing queues."

    # Login / authentication failures
    elif any(k in t for k in ["auth", "authentication", "login", "identity", "token"]):
        area = "Login access"
        impact = "may not work for some users."
        cause = "This is due to an issue in our sign-in process."

    # Profile/user issues
    elif any(k in t for k in ["profile", "user-profile", "account"]):
        area = "Profile and account features"
        impact = "may be slow or unavailable."
        cause = "This is due to system overload."

    # UI failures
    elif any(k in t for k in ["frontend", "ui", "react", "angular", "browser", "screen"]):
        area = "Some pages"
        impact = "may not display correctly."
        cause = "This is due to a loading issue."

    # Database delays
    elif any(k in t for k in ["database", "db", "latency", "timeout", "sql"]):
        area = "Some services"
        impact = "may be slow or error-prone."
        cause = "This is due to slow responses from our database."

    return (
        f"{area} {impact} "
        f"{cause} "
        f"Our team is working to restore normal service. "
        f"No action is required from users."
    )


# ---------- LLM + fallback explanation ----------

def simplify_error_description(technical_text: str) -> str:
    """
    Converts technical descriptions into business-friendly wording.
    1. Try model rewriting
    2. If jargon remains, fallback to heuristic rewrite
    """
    technical_text = (technical_text or "").strip()
    if not technical_text:
        return "No description provided."

    # Business rewrite prompt
    prompt = (
        f"Rewrite this IT incident for non-technical users. "
        f"Do NOT repeat technical words like node, queue saturation, exception, API, or retry count. "
        f"Explain: what users experience, what area is affected, and that the team is fixing it. "
        f"Use 3 short sentences.\n\nIncident:\n{technical_text}"
    )

    try:
        result = simplifier(prompt, max_length=128, min_length=40, do_sample=False)
        simplified = result[0]["summary_text"].strip()
    except Exception:
        return heuristic_user_message(technical_text)

    simplified_low = simplified.lower()

    banned_terms = [
        "queue", "kafka", "node", "saturation", "consumer",
        "retry", "latency", "api", "cpu", "503", "500",
        "processing", "thread", "anomaly", "correlation", "dynatrace"
    ]

    # If output STILL contains technical language, fallback
    if any(term in simplified_low for term in banned_terms):
        return heuristic_user_message(technical_text)

    return simplified


# ---------- Routes ----------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/mycto", methods=["GET"])
def mycto():
    return render_template("mycto.html")


@app.route("/process", methods=["POST"])
def process():
    technical_description = request.form.get("technical_description", "")
    ticket_title = request.form.get("ticket_title", "")
    impact_scope = request.form.get("impact_scope", "")
    start_time = request.form.get("start_time", "")
    end_time = request.form.get("end_time", "")

    simplified_description = simplify_error_description(technical_description)

    return render_template(
        "result.html",
        ticket_title=ticket_title,
        technical_description=technical_description,
        simplified_description=simplified_description,
        impact_scope=impact_scope,
        start_time=start_time,
        end_time=end_time,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
