# 🛡️ Multi-Class Network Intrusion Detection
## Dataset: friday.csv | 5 Classes

---

## Classes
| Class | Samples | Severity |
|-------|---------|----------|
| BENIGN | 288,544 | Normal |
| Botnet - Attempted | 159,066 | Medium |
| Botnet | 95,144 | High |
| Portscan | 4,067 | Medium |
| DDoS | 736 | Critical |

---

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Place your file
#    Put friday.csv in:  data/raw/friday.csv

# 3. Run pipeline
python main.py

# 4. Launch web app
streamlit run streamlit_app.py

# 5. Open notebook (for viva)
jupyter notebook notebooks/full_project_notebook.ipynb
```

---

## Project Structure
```
ids_project/
├── data/
│   ├── raw/friday.csv           ← your dataset here
│   └── processed/cleaned_data.csv
├── src/
│   ├── preprocessing/preprocess.py
│   ├── eda/eda.py
│   ├── models/random_forest.py
│   ├── models/logistic_regression.py
│   ├── evaluation/evaluate.py
│   └── utils/helper_functions.py
├── notebooks/full_project_notebook.ipynb
├── outputs/
│   ├── models/
│   ├── plots/
│   └── reports/classification_report.txt
├── streamlit_app.py
├── main.py
├── config.py
└── requirements.txt
```

---

## config.py — Path Setup
Open `config.py` and set `BASE_DIR` to your project folder:
```python
BASE_DIR = r"C:\Users\YourName\ids_project"   # Windows
BASE_DIR = "/home/yourname/ids_project"        # Mac/Linux
```
Everything else is automatic.

---

## Output Files
| File | Description |
|------|-------------|
| `outputs/plots/correlation_heatmap.png` | Feature correlations |
| `outputs/plots/confusion_matrix_random_forest.png` | RF matrix |
| `outputs/plots/confusion_matrix_logistic_regression.png` | LR matrix |
| `outputs/plots/model_comparison.png` | RF vs LR bar chart |
| `outputs/reports/classification_report.txt` | Full metrics |
| `outputs/models/random_forest_model.pkl` | Saved RF model |
| `outputs/models/logistic_regression_model.pkl` | Saved LR model |
