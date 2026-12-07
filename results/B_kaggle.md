# E55: Kaggle late submission (second result, not used for any decision)

Prepared by B. The upload is done by hand; nothing was submitted from this repository.

| Field | Value |
|---|---|
| Competition | WiDS Datathon 2025 (Kaggle), late submission |
| File | `outputs/submission.csv` (304 rows, columns `participant_id`, `ADHD_Outcome`, `Sex_F`, 0/1 integers, no index) |
| sha256 of the file as it is on disk (Windows working copy, CRLF line endings) | `f9f86775a0b6edd13df27bc385d52cf0782c8158dddc7f7c3d3d4d67de4ddb28` |
| sha256 of the same file with LF line endings (as stored in git) | `bab00a6066addcf70ee0f2af6eed80be057f52452d1c35b62841ae9c48fce20d` |
| Commit the model code was taken from | `944a927ca84bbc6a513775ebdde613d125d41c10` (`src/ensemble.py` and `results/FINAL_CONFIG.json` have the same content as at the held-out scoring, commit `2cc56d1`) |
| Model | frozen final model, `fit_final()` on the 970 train-dev children, thresholds ADHD 0.50 and Sex 0.22 |
| Public score | |
| Private score | |
| Date uploaded | |

Label for these scores: **second result, not used for any decision**. The model, the thresholds and the held-out result are
frozen and do not change with whatever Kaggle returns.

## Steps for the late submission

1. Sign in to Kaggle and open the WiDS Datathon 2025 competition page. If you have not joined it, press "Join" (or "Late
   Submission") and accept the rules.
2. Open the "Submit Predictions" button (top right of the competition page; for a closed competition it is labelled "Late
   Submission").
3. Upload `outputs/submission.csv` from this repository. It must be a CSV with exactly the columns `participant_id`,
   `ADHD_Outcome`, `Sex_F`, one row per test child (304), values 0 or 1.
4. Add a short description, for example "B final model, frozen, thresholds 0.50 / 0.22", and submit.
5. When the score appears, copy the public and private scores into the table above. Both are only a second result.

Late submissions are normally scored but do not appear on the leaderboard. The page layout can differ from this
description; the file requirements above are the part that matters.
