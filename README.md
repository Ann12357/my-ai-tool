# my-ai-tool
Tools built with Claude Code

## Review classification evaluation dashboard

An in-class Streamlit exercise for comparing human-labeled reviews against an
LLM's classification of the same reviews.

**Files:**

- `app.py` — the Streamlit app.
- `requirements.txt` — Python dependencies.
- `data/credit_union_reviews.xlsx` — 5 sample reviews with columns `#` and
  `Review Text`. Replace this file with your own data (same two column
  names) if you want to use different reviews.

**Run it:**

```bash
pip install -r requirements.txt
streamlit run app.py
```

**How it works:**

1. Label all 5 reviews yourself (sentiment + primary topic) and click
   **Save my labels as ground truth**. The model step is locked until this
   is done, so you always label before seeing any model output.
2. Paste an Anthropic API key (password field — held in memory for the
   browser session only; never written to disk, logged, or included in the
   CSV export) and optionally edit the classification prompt.
3. Click **Run model** to send all 5 reviews to Claude in one request and
   get back structured JSON (guaranteed valid via the API's structured
   outputs feature).
4. Review the side-by-side comparison table, sentiment/topic/overall
   agreement percentages, and download the results as CSV.
5. Edit the prompt and click **Run model** again as many times as you like —
   your saved ground-truth labels are untouched.

The app currently supports one model (set as `MODEL_ID` near the top of
`app.py`, default `claude-opus-5`) — change that constant to try a
different model.
