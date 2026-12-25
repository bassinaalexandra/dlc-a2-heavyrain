# DLC Assignment 2: Operation Night Shift

Team HeavyRain (Alexandra Bassina, Artemiy Plisko), Astana IT University, Deep Learning in Cybersecurity.
A character-level CNN for phishing URLs (PhiUSIIL), an LSTM for HDFS log sequences (Loghub HDFS_v1), a red-team test of the URL detector
and a prediction tool (`predict.py`).

Git history: https://github.com/bassinaalexandra/dlc-a2-heavyrain (private; the instructor is added as a collaborator).

Convention in all code: **1 = phishing / anomaly, 0 = legitimate / normal**. URLs are only strings: nothing is opened or resolved.

## 1. Data (not included, download it yourself)

| Dataset | File | Put it here |
|---|---|---|
| PhiUSIIL Phishing URL Dataset (UCI, id 967) | `PhiUSIIL_Phishing_URL_Dataset.csv` | `data\PhiUSIIL_Phishing_URL_Dataset.csv` |
| Loghub HDFS_v1 | `Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` (folder `preprocessed` of `HDFS_v1.zip`) | `data\HDFS_v1\preprocessed\` |

The code looks for the file names anywhere below `data\`, so the exact sub-folder does not matter. Another location: set `DLC_DATA_DIR`.

## 2. Setup (Windows PowerShell, in this folder)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activation script: `Set-ExecutionPolicy -Scope Process Bypass`, then activate again.
The exact versions that were used are in `requirements-lock.txt` (`pip freeze`) and are printed in the first cell of every notebook.

## 3. Run order

```powershell
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 part1_phishing.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 part2_logs.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 part3_handover.ipynb
python make_report.py --team HeavyRain --authors "Alexandra Bassina, Artemiy Plisko"
```

or open the notebooks with `jupyter lab` and use *Run > Run All Cells*, in the same order.
`part3_handover` needs the models that the first two notebooks save in `models\`.

| Notebook | What it does | Saves |
|---|---|---|
| `part1_phishing` | 1.1 data and shortcut, 1.2 domain split + TF-IDF baseline + format check, 1.3 CNN, 1.4 red team | `models\cnn.pt`, `models\baseline_tfidf.joblib`, `artifacts\results_part1.json` |
| `part2_logs` | 2.1 sample and block split, 2.2 count baseline, 2.3 LSTM, order test, 2.4 three blocks | `models\rnn.pt`, `models\baseline_counts.joblib`, `artifacts\results_part2.json` |
| `part3_handover` | 3.1 runs `predict.py`, 3.2 forecast | `handover\*.csv`, `models\thresholds.json`, `artifacts\results_part3.json` |

## 4. Prediction tool

```powershell
python predict.py --input redteam_urls.csv --output redteam_scored.csv          # column "url"    -> character CNN
python predict.py --input new_blocks.csv   --output new_blocks_scored.csv       # column "events" -> LSTM ("E5 E22 E5 E11 E9")
python predict.py --input redteam_urls.csv --output out.csv --model baseline    # the TF-IDF / count baselines
```

The output has all input columns plus `score` (0 to 1) and `alert` (0 or 1; `score >= threshold`, the threshold chosen on validation and saved in `models\`).

## 5. Settings, seeds, hardware

* Seed 42 everywhere (splits, sample, PyTorch, shuffling in the order test); one seed per model, as the assignment says.
* HDFS: stratified sample of 150,000 blocks. CNN and LSTM: Adam 1e-3, batch 256, at most 10 epochs, early stopping on validation PR-AUC (patience 2), `pos_weight` = negatives / positives on train.
* Thresholds: maximum F1 on validation; the test split is evaluated once.
* Hardware used: AMD Ryzen 7 7700 (8 cores, 16 threads), 32 GB RAM, CPU only (no GPU).
* Expected run time on a laptop CPU: about 10-25 minutes for each of `part1_phishing` and `part2_logs`, under a minute for `part3_handover`. The measured training times are printed in the notebooks and in the report.
* Quick test with a smaller run: `$env:DLC_MAX_EPOCHS = "2"` and `$env:DLC_HDFS_SAMPLE = "20000"` (the report must come from the full run).

## 6. Files

`predict.py`, `models.py` (the two network classes, identical to the notebook cells), `dlc2_common.py` (paths, metrics, encoders), `make_report.py`,
`redteam_urls.csv`, `models\` (checkpoints, baselines, thresholds, under 50 MB in total), `handover\` (scored outputs), `report\`, `artifacts\` (results as JSON, split manifests, figures).
Split manifests: `artifacts\url_split_manifest.csv.gz` (row number to split) and `artifacts\logs_split_manifest.csv.gz` (BlockId to split).

## 7. Submission

```powershell
pip freeze > requirements-lock.txt
.\pack_submission.ps1 HeavyRain        # -> DLC_A2_HeavyRain.zip (without the datasets)
```
