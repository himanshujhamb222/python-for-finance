---
name: teaching-notebooks
description: >-
  Builds and revises interactive, Google Colab-ready Jupyter teaching notebooks
  (.ipynb) in the Teaching workspace with nested collapsible headings,
  Colab-safe <details> answer dropdowns, crisp 5–7 word build-on-top question
  lines, try-it scratch cells, and coherent question placement. Use when
  creating, structuring, or editing lecture or workshop notebooks (.ipynb) in
  this workspace.
---

# Teaching Notebooks Standard

Reference notebooks: `LBSIM/workshop/01_python_basics.ipynb` through `05_ai_reporting.ipynb` (and their `*_solutions.ipynb` counterparts). Follow these conventions whenever creating or revising teaching `.ipynb` files in this workspace.

## Nested Collapsible Cell Hierarchy

Structure every notebook using two Markdown heading levels (`##` and `###`) so **both Google Colab and Jupyter / VS Code / Cursor** fold sections cleanly:

- **Every `##` and `###` heading must live alone in its own standalone Markdown cell.** Never combine a heading with body text in the same cell, or collapsing the heading will leave the body visible.
- **Top concept (`## <Concept>`)** collapses **everything** underneath it (`Task`, `Fundamentals`, `Code`, and `Question`).
- **Subsections (`### ...`)** make each part **independently collapsible**.

### Concept Cell Order

```text
## <Concept Name>          (standalone H2 cell — hides the entire concept)
  ### Reference data       (optional standalone H3 cell -> table cell)
  ### Task                 (standalone H3 cell -> 1-sentence task cell)
  ### Fundamentals         (standalone H3 cell -> 2–3 short bullets cell)
  ### Question             (BEFORE Code only for finance/domain recall)
  ### Code                 (standalone H3 cell -> commented Python code cell)
  ### Question             (AFTER Code for build-on-top or conceptual questions)
    # Try your answer here (scratch code cell right after coding questions)
```

For standalone notebooks that load external CSVs (e.g., Notebooks 02–05), place the data loader under its own collapsible section right after the title cell:

```text
# <N>. <Notebook Title>    (title + short 1-sentence bullet lines)
## Setup: Load data        (standalone H2 cell)
  ### Code                 (standalone H3 cell -> load_csv / setup cell)
```

## Colab-Safe Collapsible Answer Dropdowns

Hide every answer inside an HTML `<details>` block inside the Question body cell. For coding questions, show the short solution in a fenced `python` block plus the expected output, and place a `# Try your answer here` code cell immediately below the Question cell (in both student and `*_solutions.ipynb` notebooks so projector answers stay hidden until clicked and students do not overwrite downstream variables in `### Code`):

```markdown
- Use only `revenues` without typed numbers.
- Print TCS's FY2021–FY2025 rupee revenue gain.

<details>
<summary><b>Click to reveal answer</b></summary>

```python
print(revenues[-1] - revenues[0])
```

Output: `91147`

</details>
```

- **Do not repeat `**Question:**` inside the Question body cell** — the standalone `### Question` heading cell above already labels it.
- **Always include a blank line right after `</summary>` and right before `</details>`.** Without these blank lines, Google Colab renders backticks and Markdown inside `<details>` as raw text.
- Never leave plain `**Answer:**` lines visible in Markdown cells.
- Make sure solution snippets in `<details>` never overwrite variables or functions needed by later cells (e.g., define `strict_screen` rather than overwriting `screen_profit_margin`).

## Coherent, Build-on-Top, Short-Line Questions

1. **Keep every question line to ~5–7 words (no redundant `**Question:**` prefix)**: Never write a long 2–3 line wrapped sentence that is hard to scan, and never repeat `**Question:**` since the `### Question` heading cell is already above it.
   - If the question fits in **5–7 words**, write it directly on one line (e.g., `What is the formula for current ratio?`).
   - If the question is longer, **split it into 2–3 short single-sentence bullet lines** (`- ...`, ~5–7 words per line) directly in the Question body cell so Colab and Jupyter render every short sentence on its own line.
2. **Never ask "What does this code print?"**: Do not give students an exact Python statement to execute and ask what it outputs (e.g., avoid `What does print(revenues[-3:]) output?` or `What does profit_margin(...) print?`).
3. **Build-on-top coding questions (`### Question` *after* `### Code`)**: Ask students to write or tweak a few lines building directly on the variables, functions, or DataFrame from `### Code`—requiring a little thinking to choose the logic/syntax, yet easy to solve with 1–3 lines or a small edit (e.g., extending `screen_profit_margin` with a `"Weak"` tier, adding a `"profit_margin"` key to `row`, filtering `statements` by a revenue threshold).
4. **Conceptual / edge-case questions (`### Question` *after* `### Code`)**: Also valid when testing reasoning rather than literal output evaluation (e.g., why `fit_transform` runs only on `X_tr`, why `build_prompt` says `"Do not invent numbers."`, or why rounding breaks exact substring checks in `check_numbers`).
5. **Finance / domain recall (`### Question` *before* `### Code`)**: Use only when students can answer from domain knowledge before seeing code (e.g., YoY revenue growth formula, current ratio formula, FCF formula, PV formula, why `WACC > g`, effect of raising WACC).
6. **Never spoil the question in `### Fundamentals`**: Keep `### Fundamentals` general and language-level. Do not state the question's answer inside Fundamentals.
7. **Never ask redundant questions**: If a formula or fact was already introduced in an earlier table or section, do not ask for it again later.

## Crisp, Code-First Writing Style

- **Max 1 sentence per line**: No Markdown line, question, or code comment may contain more than one sentence.
- **Render every sentence on its own line**: Use bullet lists (`- ...`) for multi-line intros, notes, and Fundamentals so Colab and Jupyter do not merge consecutive lines into a paragraph.
- **Keep prose minimal; let code lead**: Write a 1-sentence `Task` and 2–3 short `Fundamentals` bullets. Place syntax details (such as numeric underscores `2_55_324`, index meanings, or step explanations) as short 1-sentence `# comments` directly inside `### Code`.
- **Split crowded content**: Put reference tables (e.g., sample CSV rows) into their own `### Reference data` subsection rather than crowding `### Task` or `### Fundamentals`.

## Google Colab Compatibility & Paired Files

- Save notebooks in valid `nbformat` 4.5 JSON with unique cell `id`s and clean unexecuted state (`execution_count: null`, `outputs: []`) for distribution.
- For standalone notebooks using local CSVs, include a `load_csv(filename)` helper that checks `data/` locally and falls back to a shared Google Drive `FOLDER_ID` in Colab.
- Keep student notebooks (`NN_topic.ipynb`), solution notebooks (`NN_topic_solutions.ipynb`), slides, and `RUN_OF_SHOW.md` synchronized on headings, questions, function names, and expected outputs.

## Verification Checklist

Run these checks after creating or editing notebooks:

1. **Valid structure & syntax**: Parse every `.ipynb` as JSON and run `ast.parse` on every code cell.
2. **Standalone headings**: Confirm every cell containing a `## ` or `### ` heading has exactly 1 line.
3. **Hidden Colab-safe answers & no redundant labels**: Confirm zero occurrences of `**Answer:**` and `**Question:**` in Markdown cells, and confirm every `<details>` block contains `</summary>\n\n` and `\n\n</details>`.
4. **Short-line questions (5–7 words max per line)**: Confirm every question line has at most ~7 words (long questions split into 2–3 short single-sentence bullet lines directly under the `### Question` heading cell) and none ask "What does `...` print/output?".
5. **Try-it cells & safe execution**: Confirm every coding question has a `# Try your answer here` cell right below it, and execute every `*_solutions.ipynb` top-to-bottom (with `MPLBACKEND=Agg`) while injecting every `<details>` Python snippet into its try-it cell to confirm exact outputs and zero downstream side effects.
6. **One sentence per line**: Check every Markdown prose line (excluding tables, headings, HTML tags, and backticked literals) for multiple sentences on one line.
