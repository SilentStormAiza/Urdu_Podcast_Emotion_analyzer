# Submission steps (do them in this order)

## 0. What is where
| File | Purpose |
|---|---|
| `notebook_final.ipynb` | Your v3 notebook, cleaned (see "What changed") + 2 new cells (Task 1b, app parity test) |
| `Report_IEEE.docx` | 4-page IEEE two-column report, real numbers filled in, yellow = you must fill |
| `app/app.py`, `app/utils.py`, `app/requirements.txt`, `app/.gitignore` | Streamlit app (Task 5) |

## 1. Kaggle (GPU T4 – the one you already used)
1. kaggle.com → *Create → New Notebook → File → Import notebook* → `notebook_final.ipynb`.
2. Right panel: **Accelerator = GPU T4 x2 or P100/T4**, **Internet = ON**, *Add Input* → your **private** dataset with `cleaned_dataset.xlsx` (same one as before; the notebook checks its SHA-1).
3. **Task 1b (original vs corrected transcript):** also add your **Phase-1 CSV file(s)** as a private input (they still contain `transcript` + `human_transcript`). If you have none, the cell just prints a message; then delete the yellow Task 1b sentence in the report and say it was not possible because the merged file has only `human_transcript`.
4. *Run All* (about 1 h; the long part is Step B tuning, ~18 min, and embeddings, ~7 min). Do not edit other cells. Use *Save Version → Save & Run All (Commit)* so the outputs are stored.
5. Note from the two new cells: Task 1b table/numbers and the parity cell numbers (clips, seconds, % agreement) → fill the yellow places in the report.
6. Output tab → download `model_export.zip` (contains `emotion_model.pt`, `model_card.json`, `sample_test_episode.csv`) and `phase2_outputs.zip`.

## 2. GitHub repo for the app (code + weights ONLY)
Repo contents: `app.py`, `utils.py`, `requirements.txt`, `.gitignore`, `emotion_model.pt` (≈1 MB). **Never commit any CSV/audio/labels** (`sample_test_episode.csv` stays on your PC; `.gitignore` blocks `*.csv`). Optional local test: `pip install -r requirements.txt && streamlit run app.py`.

## 3. Deploy (free) – Streamlit Community Cloud
1. share.streamlit.io → *New app* → your repo, branch `main`, main file `app.py`.
2. *Advanced settings → Python 3.11*.
3. First start downloads LaBSE (~1.9 GB) – wait a few minutes. The app keeps LaBSE's word-embedding table in fp16 so it fits the ~2.7 GB limit.
4. Open the public link, upload `sample_test_episode.csv` (a held-out test episode), click *Predict emotions*, take the **screenshot** for Fig. 4, note the processing time.
5. Also test a CSV without `start_s` → you must see the red error message (required by the task).

**If the app shows "Oh no / over its resource limits":** (a) Colab tunnel (allowed by the project): new Colab notebook, upload app files, then
```
!pip -q install streamlit transformers
!npm -q install -g localtunnel
!streamlit run app.py &>/content/logs.txt &
!curl ipv4.icanhazip.com        # this IP is the tunnel password
!npx localtunnel --port 8501
```
(b) or a Hugging Face Space (Docker, CPU basic, 16 GB RAM) with the same files.

## 4. Report (`Report_IEEE.docx`)
Fill every yellow field: names/roll numbers, department, app URL, Task 1b numbers (N, X, Y, 0.9xx, a, b), parity numbers (N, T, A), contribution statement (one paragraph, who did what), and paste the screenshot into the Fig. 4 frame. Then *Save as PDF* and check it is still ≤ 4 pages (there is about half a column free).

## 5. Final checklist (Day 16 = 6/12/26)
- [ ] Notebook `.ipynb` with outputs (Save & Run All version)
- [ ] Report PDF (≤ 4 pages, IEEE two-column)
- [ ] Streamlit link + repo link (no data in repo)
- [ ] Contribution statement (in the report)
- [ ] Viva: both of you can explain **focal loss, balanced sampler, MLP/LR in PyTorch, episode split, validation-only selection, why Qwen-as-prediction beats text models, the 7↔12 mapping assumption, the reviewed-blank assumption**

## What changed in the notebook (nothing executable in your cells)
- Removed: change-log cell and the "v2 stale results" archive cell (not part of the project).
- Rewritten text only: title cell, "out of scope" cell (now points to Task 1b), and the five "write from the outputs" cells → now filled (Task 1 discussion, Task 4 conclusions, Task 5 intro, error analysis, negative results).
- Removed the `[CHANGED v3]` / `[ADDED v3]` tags. All 31 original code cells are identical in code (checked by comparing the parsed syntax trees); only comments lost the tags. Original outputs are kept.
- Added: **Task 1b** (original vs corrected transcript) and **app parity + speed test**. These two cells could not be executed here (no GPU/data) – only syntax-checked, so run them once on Kaggle.
- Left as is (extra but harmless, other cells depend on them): max-length Step A, tuning grid, logit adjustment, dedup audit, run_config export.

