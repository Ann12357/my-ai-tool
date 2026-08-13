"""
LLM Classification Evaluation Dashboard

A simple in-class exercise dashboard: label 5 credit union reviews by hand,
then have an LLM label the same reviews with an editable prompt, and compare
the two label sets side by side.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import anthropic

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_PATH = Path("data/credit_union_reviews.xlsx")

# Support for exactly one model for now, as requested. Swap this string to
# try a different model (e.g. "claude-haiku-4-5" for a cheaper/faster run).
MODEL_ID = "claude-opus-5"

SENTIMENT_OPTIONS = ["positive", "negative", "mixed"]
TOPIC_OPTIONS = [
    "auto loan",
    "mortgage",
    "student-loan refinance",
    "small-business lending",
    "deposit accounts",
    "fraud/dispute handling",
    "other",
]

DEFAULT_PROMPT = """You are an analyst classifying customer reviews for a credit union.

For EACH review below, classify:
1. sentiment: one of "positive", "negative", "mixed"
2. topic: the single PRIMARY product or issue the review is about — one of
   "auto loan", "mortgage", "student-loan refinance", "small-business lending",
   "deposit accounts", "fraud/dispute handling", "other"

Base each classification only on the text of that review. If a review touches
more than one product, choose the one that is the main focus."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "review_number": {"type": "integer"},
                    "sentiment": {"type": "string", "enum": SENTIMENT_OPTIONS},
                    "topic": {"type": "string", "enum": TOPIC_OPTIONS},
                },
                "required": ["review_number", "sentiment", "topic"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["results"],
    "additionalProperties": False,
}

st.set_page_config(page_title="Review Classification Evaluation", layout="wide")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@st.cache_data
def load_reviews() -> pd.DataFrame:
    df = pd.read_excel(DATA_PATH)
    df.columns = [str(c).strip() for c in df.columns]
    return df


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "human_labels" not in st.session_state:
    st.session_state.human_labels = {}  # {review_num: {"sentiment": ..., "topic": ...}}
if "labels_saved" not in st.session_state:
    st.session_state.labels_saved = False
if "model_results" not in st.session_state:
    st.session_state.model_results = None  # {review_num: {"sentiment": ..., "topic": ...}}
if "last_prompt_used" not in st.session_state:
    st.session_state.last_prompt_used = None


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def classify_with_llm(api_key: str, prompt: str, reviews_df: pd.DataFrame) -> dict:
    """Send all reviews to the model in one call and return {review_num: {...}}."""
    client = anthropic.Anthropic(api_key=api_key)

    review_block_lines = []
    for _, row in reviews_df.iterrows():
        review_block_lines.append(f"Review {row['#']}: {row['Review Text']}")
    review_block = "\n\n".join(review_block_lines)

    full_message = f"{prompt}\n\nReviews:\n\n{review_block}"

    response = client.messages.create(
        model=MODEL_ID,
        max_tokens=2048,
        output_config={
            "effort": "low",
            "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA},
        },
        messages=[{"role": "user", "content": full_message}],
    )

    text = next(block.text for block in response.content if block.type == "text")
    parsed = json.loads(text)

    results = {}
    for item in parsed["results"]:
        results[int(item["review_number"])] = {
            "sentiment": item["sentiment"],
            "topic": item["topic"],
        }
    return results


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.title("Review Classification Evaluation Dashboard")
st.caption(
    "Label 5 reviews by hand, then have an LLM label the same reviews and see "
    "how well it agrees with you."
)

if not DATA_PATH.exists():
    st.error(f"Could not find {DATA_PATH}. Add your reviews file there and reload.")
    st.stop()

reviews_df = load_reviews()

if not {"#", "Review Text"}.issubset(reviews_df.columns):
    st.error("The Excel file must have columns named '#' and 'Review Text'.")
    st.stop()

# --- Step 1: human labeling (must happen before any model output) ---------

st.header("Step 1 — Label the reviews yourself")
st.write("These are your ground-truth labels. Save them before running the model.")

with st.form("labeling_form"):
    for _, row in reviews_df.iterrows():
        num = int(row["#"])
        text = row["Review Text"]
        existing = st.session_state.human_labels.get(num, {})

        st.markdown(f"**Review {num}**")
        st.write(text)

        col1, col2 = st.columns(2)
        with col1:
            sentiment = st.radio(
                "Sentiment",
                SENTIMENT_OPTIONS,
                index=SENTIMENT_OPTIONS.index(existing["sentiment"])
                if existing.get("sentiment") in SENTIMENT_OPTIONS
                else None,
                key=f"human_sentiment_{num}",
                horizontal=True,
            )
        with col2:
            topic = st.selectbox(
                "Primary topic",
                TOPIC_OPTIONS,
                index=TOPIC_OPTIONS.index(existing["topic"])
                if existing.get("topic") in TOPIC_OPTIONS
                else None,
                key=f"human_topic_{num}",
                placeholder="Choose a topic",
            )
        st.divider()

    save_clicked = st.form_submit_button("Save my labels as ground truth")

if save_clicked:
    new_labels = {}
    incomplete = []
    for _, row in reviews_df.iterrows():
        num = int(row["#"])
        sentiment = st.session_state.get(f"human_sentiment_{num}")
        topic = st.session_state.get(f"human_topic_{num}")
        if not sentiment or not topic:
            incomplete.append(num)
        new_labels[num] = {"sentiment": sentiment, "topic": topic}

    if incomplete:
        st.error(
            f"Please choose both a sentiment and a topic for review(s): "
            f"{', '.join(str(n) for n in incomplete)} before saving."
        )
    else:
        st.session_state.human_labels = new_labels
        st.session_state.labels_saved = True
        st.success("Your ground-truth labels are saved.")

all_labeled = st.session_state.labels_saved and len(st.session_state.human_labels) == len(reviews_df)

if all_labeled:
    st.info("Ground truth labels saved. You can edit and re-save them any time — the model step below won't touch them.")

st.divider()

# --- Step 2: configure and run the LLM -------------------------------------

st.header("Step 2 — Classify with an LLM")

if not all_labeled:
    st.warning("Save your ground-truth labels above before running the model.")

api_key = st.text_input(
    "Anthropic API key",
    type="password",
    help="Used only for this session's requests. It is never written to disk, "
    "logged, or included in any export.",
)

prompt = st.text_area(
    "Classification prompt (editable)",
    value=DEFAULT_PROMPT,
    height=220,
    help="Edit this and re-run the model as many times as you like — your "
    "saved human labels are kept.",
)

run_clicked = st.button("Run model", disabled=not all_labeled)

if run_clicked:
    if not api_key:
        st.error("Enter your Anthropic API key first.")
    elif not prompt.strip():
        st.error("The classification prompt can't be empty.")
    else:
        with st.spinner(f"Calling {MODEL_ID}..."):
            try:
                results = classify_with_llm(api_key, prompt, reviews_df)
                st.session_state.model_results = results
                st.session_state.last_prompt_used = prompt
                st.success("Model classification complete.")
            except anthropic.AuthenticationError:
                st.error("Authentication failed — check that your API key is correct.")
            except anthropic.RateLimitError:
                st.error("Rate limited by the API. Wait a moment and try again.")
            except anthropic.APIStatusError as e:
                st.error(f"API error ({e.status_code}): {e.message}")
            except anthropic.APIConnectionError:
                st.error("Could not connect to the Anthropic API. Check your network.")
            except (KeyError, ValueError, json.JSONDecodeError):
                st.error("The model's response wasn't in the expected format. Try running again.")

st.divider()

# --- Step 3: comparison ------------------------------------------------------

st.header("Step 3 — Compare human vs. model labels")

if st.session_state.model_results is None:
    st.info("Run the model above to see the comparison.")
else:
    rows = []
    for _, row in reviews_df.iterrows():
        num = int(row["#"])
        human = st.session_state.human_labels.get(num, {})
        model = st.session_state.model_results.get(num, {})

        sentiment_match = human.get("sentiment") == model.get("sentiment")
        topic_match = human.get("topic") == model.get("topic")
        overall_match = sentiment_match and topic_match

        rows.append(
            {
                "Review #": num,
                "Review Text": row["Review Text"],
                "Human Sentiment": human.get("sentiment", ""),
                "Model Sentiment": model.get("sentiment", ""),
                "Sentiment Match": "✅" if sentiment_match else "❌",
                "Human Topic": human.get("topic", ""),
                "Model Topic": model.get("topic", ""),
                "Topic Match": "✅" if topic_match else "❌",
                "Overall Match": "✅" if overall_match else "❌",
            }
        )

    results_df = pd.DataFrame(rows)

    total = len(results_df)
    sentiment_agreement = (results_df["Sentiment Match"] == "✅").sum() / total * 100
    topic_agreement = (results_df["Topic Match"] == "✅").sum() / total * 100
    overall_agreement = (results_df["Overall Match"] == "✅").sum() / total * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Sentiment agreement", f"{sentiment_agreement:.0f}%")
    m2.metric("Topic agreement", f"{topic_agreement:.0f}%")
    m3.metric("Overall agreement", f"{overall_agreement:.0f}%")
    st.caption("Overall agreement = reviews where both sentiment AND topic matched.")

    st.dataframe(results_df, use_container_width=True, hide_index=True)

    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download results as CSV",
        data=csv_bytes,
        file_name="review_classification_results.csv",
        mime="text/csv",
    )

    with st.expander("Prompt used for this run"):
        st.code(st.session_state.last_prompt_used, language=None)
