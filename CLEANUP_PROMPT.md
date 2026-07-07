# Prompt to finish cleaning the notebooks

The repo structure, README, training script, and Streamlit app are already
fixed. What's left needs your judgment on which analysis to keep, so it's
written here as a prompt you can hand to Claude (or Claude Code, pointed at
this repo) to execute.

---

**Prompt:**

> I have a data science repo for a CSAT (customer satisfaction) prediction
> project at [repo path]. Two notebooks need cleanup before this goes on
> GitHub for my resume: `notebooks/01_eda.ipynb` and `notebooks/02_modeling.ipynb`.
>
> Please do the following:
>
> 1. **Remove all bootcamp/course template scaffolding** — headers like
>    "General Guidelines," "Provide your GitHub Link here," "Contribution -
>    Individual," and any grading-rubric text. This is a personal project now,
>    not a course submission.
> 2. **Rewrite every markdown insight cell in my own analytical voice.** Several
>    cells currently start with "Gemini said" followed by AI-generated text
>    that was never edited — replace these with genuine first-person analysis:
>    what the chart shows, why it matters, and what I'd act on if I were
>    Shopzilla. Keep it concise (3-5 sentences per insight), specific to the
>    actual numbers in the data (e.g., "69% of tickets score 5, only 1.5% score
>    2"), and free of hedging filler.
> 3. **Remove all `google.colab.drive.mount(...)` calls and hardcoded
>    `/content/drive/...` paths.** Replace with a relative path read:
>    `pd.read_csv("../data/eCommerce_Customer_support_data.csv")`. The notebook
>    should run top-to-bottom on a fresh clone with no Colab dependency.
> 4. **In `02_modeling.ipynb`, delete the cells that train on
>    `sklearn.datasets.make_classification`** (synthetic random data) — these
>    were an error in the original notebook where the "final" saved model was
>    never actually trained on the real Shopzilla data. Replace the modeling
>    section with a walkthrough of `src/train.py`'s logic (or import and call
>    it directly), so the notebook and the production script tell the same
>    story. Keep the ANN (Keras) attempt only if you want to present a
>    baseline comparison; otherwise cut it to reduce clutter — pick whichever
>    keeps the modeling narrative honest and easy to follow, and tell me which
>    one you chose and why.
> 5. **Add a proper title cell and 2-3 sentence project summary at the top of
>    each notebook** (no placeholder text), and a "Key Takeaways" markdown
>    cell at the end of `02_modeling.ipynb` summarizing model performance,
>    including the honest limitation that minority CSAT classes (2, 3, 4) are
>    hard to predict given the class imbalance — don't inflate this.
> 6. **Re-run both notebooks end-to-end** after edits and confirm every cell
>    executes without error before saving, so a recruiter opening the GitHub
>    preview sees real, executed output (not blank cells).
> 7. Do NOT delete genuinely useful EDA charts/insights that are accurate —
>    only remove template junk, unedited AI text, and the synthetic-data bug.
>    If you're unsure whether a cell is worth keeping, ask me rather than
>    silently dropping it.

---

## Why this is split out

The repo scaffolding (folder layout, README, working `train.py`, fixed
`app.py`, `.gitignore`, pinned requirements) is something I can produce
directly with high confidence. Rewriting 233 notebook cells of analysis in
your authentic voice, and deciding which charts/insights are worth keeping,
is a judgment call that should reflect what you actually noticed in the data
— an agent (or I) can execute it well once you point it at this prompt, but
you should skim the diff before pushing, since it'll be presented as your
own analysis.
