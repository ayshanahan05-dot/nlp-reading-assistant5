from functools import lru_cache
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

from simplifier import LexicalSimplifier


app = Flask(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def get_simplifier():
    return LexicalSimplifier()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/assets/fonts/<path:filename>")
def fonts(filename):
    return send_from_directory(PROJECT_ROOT, filename)


@app.post("/api/simplify")
def simplify():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()

    if not text:
        return jsonify({"error": "Please enter some text first."}), 400

    try:
        simplifier = get_simplifier()
        analysis = simplifier.analyze_sentence(text)
        simplified_text, replacements = simplifier.simplify_sentence(text)

        return jsonify(
            {
                "original_text": text,
                "analysis": analysis,
                "simplified_text": simplified_text,
                "replacements": replacements,
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Simplification failed: {exc}"}), 500


if __name__ == "__main__":
    app.run(debug=True)
