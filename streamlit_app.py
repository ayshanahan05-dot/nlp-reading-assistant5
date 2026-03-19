from html import escape

import streamlit as st

from simplifier import LexicalSimplifier


st.set_page_config(
    page_title="Dyslexia Text Simplifier",
    page_icon="📖",
    layout="wide",
)

st.title("📖 Dyslexia Text Simplifier")
st.markdown(
    """
This tool highlights complex words and suggests simpler alternatives while
keeping the sentence meaning as close as possible.
"""
)


def render_highlighted_text(text: str, analysis: list[dict]) -> str:
    if not analysis:
        return f"<p class='annotated-text'>{escape(text)}</p>"

    parts = []
    cursor = 0

    for item in analysis:
        start = item["start"]
        end = item["end"]
        simpler_words = item.get("simpler_alternatives", [])
        simpler_label = ", ".join(simpler_words) if simpler_words else "No simpler alternative found yet"

        parts.append(escape(text[cursor:start]))
        parts.append(
            """
            <span class='complex-word-wrap'>
                <span class='complex-word'>{word}</span>
                <span class='word-card'>
                    <span class='card-label'>Syllables</span>
                    <span class='card-value'>{syllables}</span>
                    <span class='card-label'>Simpler words</span>
                    <span class='card-value'>{simpler}</span>
                </span>
            </span>
            """.format(
                word=escape(text[start:end]),
                syllables=escape(item["syllables"]),
                simpler=escape(simpler_label),
            )
        )
        cursor = end

    parts.append(escape(text[cursor:]))
    return f"<p class='annotated-text'>{''.join(parts)}</p>"


st.markdown(
    """
    <style>
    .annotated-text {
        font-size: 1.05rem;
        line-height: 1.8;
        color: #1f2937;
        background: #f8fafc;
        border: 1px solid #e5e7eb;
        border-radius: 0.75rem;
        padding: 1rem;
    }
    .complex-word {
        background: linear-gradient(transparent 58%, #fde68a 58%);
        border-radius: 0.2rem;
        cursor: help;
        padding: 0 0.08rem;
    }
    .complex-word-wrap {
        display: inline-block;
        position: relative;
    }
    .word-card {
        position: absolute;
        left: 50%;
        bottom: calc(100% + 0.6rem);
        transform: translateX(-50%) translateY(0.35rem);
        min-width: 220px;
        max-width: 280px;
        background: #111827;
        color: #f9fafb;
        border-radius: 0.8rem;
        padding: 0.75rem 0.85rem;
        box-shadow: 0 16px 36px rgba(15, 23, 42, 0.22);
        opacity: 0;
        pointer-events: none;
        transition: opacity 0.18s ease, transform 0.18s ease;
        z-index: 20;
        white-space: normal;
    }
    .word-card::after {
        content: "";
        position: absolute;
        top: 100%;
        left: 50%;
        transform: translateX(-50%);
        border-width: 8px;
        border-style: solid;
        border-color: #111827 transparent transparent transparent;
    }
    .complex-word-wrap:hover .word-card {
        opacity: 1;
        transform: translateX(-50%) translateY(0);
    }
    .card-label {
        display: block;
        font-size: 0.72rem;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #fbbf24;
        margin-bottom: 0.18rem;
    }
    .card-value {
        display: block;
        font-size: 0.95rem;
        line-height: 1.45;
        margin-bottom: 0.55rem;
    }
    .card-value:last-child {
        margin-bottom: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_simplifier():
    with st.spinner("Loading Transformer model... This may take a moment."):
        simplifier = LexicalSimplifier()
    st.success("Model loaded successfully.")
    return simplifier


simplifier = load_simplifier()

st.subheader("Enter your text")
user_text = st.text_area(
    "Paste or type the text you want to simplify:",
    placeholder="Example: The esoteric nature of the manuscript perplexed the students.",
    height=150,
)

if user_text.strip() and st.button("Simplify Text", type="primary"):
    analysis = simplifier.analyze_sentence(user_text)
    simplified_text, replacements = simplifier.simplify_sentence(user_text)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Text")
        st.markdown(render_highlighted_text(user_text, analysis), unsafe_allow_html=True)
        if analysis:
            st.caption("Hover over highlighted words to open a detail card with syllables and simpler alternatives.")
        else:
            st.info("No complex words were highlighted in the original text.")

    with col2:
        st.subheader("Simplified Text")
        st.success(simplified_text)

    if replacements:
        st.subheader("Word Replacements")
        replacement_data = [
            {
                "Complex Word": r["original"],
                "Simple Word": r["replaced_with"],
            }
            for r in replacements
        ]
        st.table(replacement_data)
    else:
        st.info("No complex words found to replace.")
