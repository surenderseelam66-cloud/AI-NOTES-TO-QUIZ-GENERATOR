"""
AI Notes to Quiz Generator  (PY-013 - Python Hackathon A.Y. 2026-27)

Paste study notes or upload a text file -> Gemini creates 10 MCQs (JSON)
-> take the quiz with radio buttons -> instant score + explanations for
wrong answers -> attempts saved to CSV -> charts of scores and weak topics
-> flashcards generated from wrong answers.

Run:  streamlit run app.py
"""

import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
ATTEMPTS_FILE = Path(__file__).parent / "attempts.csv"
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
NUM_QUESTIONS = 10
MAX_NOTE_CHARS = 30000  # keep the prompt a sensible size

PROMPT_TEMPLATE = """You are a teacher creating a practice quiz from a student's study notes.

Create exactly {n} multiple-choice questions based ONLY on the notes below.

Return ONLY valid JSON (no markdown, no extra text) in this exact format:
{{
  "questions": [
    {{
      "question": "Question text",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer_index": 0,
      "explanation": "Short explanation of why the correct answer is right",
      "topic": "Short topic name (2-4 words) this question belongs to"
    }}
  ]
}}

Rules:
- Each question has exactly 4 options and exactly one correct answer.
- "answer_index" is the 0-based index of the correct option.
- Do not put letters like "A)" in the options.
- Use consistent, short topic names so weak topics can be grouped.

NOTES:
\"\"\"
{notes}
\"\"\"
"""


# ----------------------------------------------------------------------------
# Gemini helpers
# ----------------------------------------------------------------------------
def get_api_key():
    """The key lives in an environment variable - never in the code."""
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def validate_quiz(data):
    """Keep only well-formed questions from the model's JSON."""
    items = data.get("questions", []) if isinstance(data, dict) else data
    clean = []
    for q in items:
        try:
            options = [str(o).strip() for o in q["options"]]
            idx = int(q["answer_index"])
            if len(options) == 4 and 0 <= idx < 4 and str(q["question"]).strip():
                clean.append(
                    {
                        "question": str(q["question"]).strip(),
                        "options": options,
                        "answer_index": idx,
                        "explanation": str(q.get("explanation", "")).strip(),
                        "topic": str(q.get("topic", "General")).strip() or "General",
                    }
                )
        except (KeyError, TypeError, ValueError):
            continue
    return clean[:NUM_QUESTIONS]


def generate_quiz(notes: str):
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "No API key found. Set the GEMINI_API_KEY environment variable "
            "(see the instructions in the sidebar)."
        )

    client = genai.Client(api_key=api_key)
    prompt = PROMPT_TEMPLATE.format(n=NUM_QUESTIONS, notes=notes[:MAX_NOTE_CHARS])

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.4,
        ),
    )

    text = (response.text or "").strip()
    # Safety: strip ``` fences if the model adds them anyway
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    data = json.loads(text)
    quiz = validate_quiz(data)
    if not quiz:
        raise ValueError("The model returned no usable questions. Try again.")
    return quiz


# ----------------------------------------------------------------------------
# CSV storage
# ----------------------------------------------------------------------------
def save_attempt(score, total, wrong_topics):
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "score": score,
        "total": total,
        "percent": round(score / total * 100, 1),
        "weak_topics": ";".join(wrong_topics),
    }
    df = pd.DataFrame([row])
    df.to_csv(ATTEMPTS_FILE, mode="a", header=not ATTEMPTS_FILE.exists(), index=False)


def load_attempts():
    if not ATTEMPTS_FILE.exists():
        return pd.DataFrame(
            columns=["timestamp", "score", "total", "percent", "weak_topics"]
        )
    return pd.read_csv(ATTEMPTS_FILE).fillna("")


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
def init_state():
    defaults = {
        "quiz": None,
        "quiz_id": 0,
        "result": None,  # dict after submission
        "card_idx": 0,
        "show_back": False,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def reset_result():
    st.session_state.result = None
    st.session_state.card_idx = 0
    st.session_state.show_back = False
    st.session_state.quiz_id += 1  # new widget keys -> radio buttons cleared


# ----------------------------------------------------------------------------
# UI sections
# ----------------------------------------------------------------------------
def sidebar():
    with st.sidebar:
        st.header("Setup")
        if get_api_key():
            st.success("API key found")
        else:
            st.error("API key not found")
            st.markdown(
                "Get a free key from **Google AI Studio**, then set it as an "
                "environment variable and restart the app:\n\n"
                "**Windows (PowerShell)**\n```\n$env:GEMINI_API_KEY=\"your_key\"\n```\n"
                "**Mac / Linux**\n```\nexport GEMINI_API_KEY=\"your_key\"\n```"
            )
        st.caption(f"Model: {MODEL_NAME}")
        st.divider()
        st.caption("PY-013 · Python Hackathon · A.Y. 2026-27")


def input_section():
    st.subheader("1. Add your notes")
    notes_text = st.text_area(
        "Paste your notes here",
        height=220,
        placeholder="Paste the notes you want to be quizzed on...",
    )
    uploaded = st.file_uploader("...or upload a text file", type=["txt", "md"])

    notes = notes_text
    if uploaded is not None:
        try:
            notes = uploaded.getvalue().decode("utf-8", errors="ignore")
            st.caption(f"Loaded {uploaded.name} ({len(notes)} characters)")
        except Exception as e:  # pragma: no cover
            st.error(f"Could not read the file: {e}")

    if st.button("Generate Quiz", type="primary"):
        if len(notes.strip()) < 100:
            st.warning("Please give at least a few sentences of notes (100+ characters).")
            return
        with st.spinner("Gemini is writing your quiz..."):
            try:
                st.session_state.quiz = generate_quiz(notes)
                reset_result()
                st.rerun()
            except json.JSONDecodeError:
                st.error("The AI reply was not valid JSON. Please try again.")
            except Exception as e:
                st.error(f"Could not generate the quiz: {e}")


def quiz_form():
    quiz = st.session_state.quiz
    qid = st.session_state.quiz_id
    st.subheader("2. Take the quiz")

    with st.form(f"quiz_form_{qid}"):
        for i, q in enumerate(quiz):
            st.markdown(f"**Q{i + 1}. {q['question']}**")
            st.radio(
                "Choose one",
                q["options"],
                index=None,
                key=f"q_{qid}_{i}",
                label_visibility="collapsed",
            )
            st.write("")
        submitted = st.form_submit_button("Submit answers", type="primary")

    if submitted:
        answers = [st.session_state.get(f"q_{qid}_{i}") for i in range(len(quiz))]
        if any(a is None for a in answers):
            st.warning("Please answer every question before submitting.")
            return

        score, wrong = 0, []
        details = []
        for q, a in zip(quiz, answers):
            correct_text = q["options"][q["answer_index"]]
            is_correct = a == correct_text
            score += is_correct
            if not is_correct:
                wrong.append(q)
            details.append({"q": q, "chosen": a, "correct": is_correct})

        save_attempt(score, len(quiz), [q["topic"] for q in wrong])
        st.session_state.result = {
            "score": score,
            "total": len(quiz),
            "details": details,
            "wrong": wrong,
        }
        st.rerun()


def results_section():
    res = st.session_state.result
    st.subheader("3. Your result")

    pct = res["score"] / res["total"] * 100
    c1, c2 = st.columns(2)
    c1.metric("Score", f"{res['score']} / {res['total']}")
    c2.metric("Percentage", f"{pct:.0f}%")
    if pct == 100:
        st.balloons()

    for i, d in enumerate(res["details"], start=1):
        q = d["q"]
        correct_text = q["options"][q["answer_index"]]
        if d["correct"]:
            st.success(f"Q{i}. {q['question']}\n\nYour answer: **{d['chosen']}** ✅")
        else:
            st.error(
                f"Q{i}. {q['question']}\n\n"
                f"Your answer: **{d['chosen']}** ❌\n\n"
                f"Correct answer: **{correct_text}**\n\n"
                f"Explanation: {q['explanation']}"
            )

    b1, b2 = st.columns(2)
    if b1.button("Retake this quiz"):
        reset_result()
        st.rerun()
    if b2.button("New notes / new quiz"):
        st.session_state.quiz = None
        reset_result()
        st.rerun()

    if res["wrong"]:
        flashcards_section(res["wrong"])


def flashcards_section(wrong):
    """Level up: flashcards built from the questions you got wrong."""
    st.divider()
    st.subheader("Flashcards from your wrong answers")

    idx = st.session_state.card_idx % len(wrong)
    card = wrong[idx]
    st.caption(f"Card {idx + 1} of {len(wrong)} · Topic: {card['topic']}")

    with st.container(border=True):
        if not st.session_state.show_back:
            st.markdown(f"### {card['question']}")
        else:
            st.markdown(f"### ✅ {card['options'][card['answer_index']]}")
            st.write(card["explanation"])

    f1, f2, f3 = st.columns(3)
    if f1.button("⬅ Previous"):
        st.session_state.card_idx = (idx - 1) % len(wrong)
        st.session_state.show_back = False
        st.rerun()
    if f2.button("Flip card"):
        st.session_state.show_back = not st.session_state.show_back
        st.rerun()
    if f3.button("Next ➡"):
        st.session_state.card_idx = (idx + 1) % len(wrong)
        st.session_state.show_back = False
        st.rerun()


def progress_tab():
    st.subheader("Your progress")
    df = load_attempts()
    if df.empty:
        st.info("No attempts yet. Take a quiz and your scores will show up here.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Attempts", len(df))
    c2.metric("Average score", f"{df['percent'].mean():.0f}%")
    c3.metric("Best score", f"{df['percent'].max():.0f}%")

    st.markdown("**Score per attempt (%)**")
    chart_df = df.reset_index(drop=True).copy()
    chart_df.index = chart_df.index + 1
    chart_df.index.name = "Attempt"
    st.line_chart(chart_df["percent"])

    st.markdown("**Weak topics (times answered wrong)**")
    topics = []
    for cell in df["weak_topics"]:
        topics += [t for t in str(cell).split(";") if t]
    if topics:
        counts = pd.Series(topics).value_counts()
        st.bar_chart(counts)
    else:
        st.success("No weak topics yet - great job!")

    with st.expander("See all attempts"):
        st.dataframe(df, use_container_width=True)
    st.download_button(
        "Download attempts.csv",
        df.to_csv(index=False),
        file_name="attempts.csv",
        mime="text/csv",
    )


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="AI Notes to Quiz Generator", page_icon="📝")
    init_state()
    sidebar()

    st.title("📝 AI Notes to Quiz Generator")
    st.write("Turn any study notes into a 10-question practice quiz.")

    tab_quiz, tab_progress = st.tabs(["Quiz", "Progress"])

    with tab_quiz:
        if st.session_state.quiz is None:
            input_section()
        elif st.session_state.result is None:
            quiz_form()
        else:
            results_section()

    with tab_progress:
        progress_tab()


if __name__ == "__main__":
    main()
