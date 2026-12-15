# Prediction-for-Point-Machine-Maintenance
This app predicts point machine maintenance
Predicts whether a railway point machine will fail within the next 7 days, so the signal maintainer can inspect the risky machines first.

**Live app:** <paste your Streamlit link here>

## Project summary

| Item | Detail |
|---|---|
| Data | 1,000 synthetic point machine operations (40 machines, 8 stations, 2025) |
| Target (Y) | `Failure_Within_7_Days` (Yes / No), about 9% Yes |
| Best model | Random Forest, ROC-AUC 0.86 on the test set |
| Decision threshold | 0.29, chosen so a missed failure costs 10x a false alarm |
| Result | Recall 0.83: 19 of 23 test failures caught |
| App | Streamlit form: enter readings, get predicted Y, probability and risk band |

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `point_machine_model.joblib` | Trained pipeline, threshold and feature list |
| `requirements.txt` | Python libraries for the app |
| `Point_Machine_Failure_Prediction.ipynb` | Full Colab notebook: EDA, training, evaluation, prediction |
| `data/Point_Machine_Operations_Dummy_Data.xlsx` | Training data |
| `data/New_Point_Machine_Operations.xlsx` | New operations for batch prediction |
| `images/` | ROC curves, threshold trade-off, feature importance |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Note

The data is synthetic, generated for M. Tech in Railway Engineering (Working Professionals) course project at Gati Shakti Vishwavidyalaya by Me and A fellow student. It is not real Indian Railways data. The app supports the maintainer's decision; it does not replace it.
