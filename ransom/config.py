
import os

BASE_DIR =os.path.dirname(os.path.abspath(__file__))

RAW_DATA_PATH     = os.path.join(BASE_DIR, "data", "raw", "friday.csv")
CLEANED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_data.csv")

MODELS_DIR   = os.path.join(BASE_DIR, "outputs", "models")
PLOTS_DIR    = os.path.join(BASE_DIR, "outputs", "plots")
REPORTS_DIR  = os.path.join(BASE_DIR, "outputs", "reports")

RF_MODEL_PATH = os.path.join(MODELS_DIR, "random_forest_model.pkl")
LR_MODEL_PATH = os.path.join(MODELS_DIR, "logistic_regression_model.pkl")
REPORT_PATH   = os.path.join(REPORTS_DIR, "classification_report.txt")


TARGET_COLUMN = "Label"      # exact column name in your CSV

ATTACK_CLASSES = [
    "BENIGN",
    "Botnet - Attempted",
    "Botnet",
    "Portscan",
    "DDoS",
]


TEST_SIZE    = 0.20   # 20% data for testing
RANDOM_STATE = 42     # for reproducibility
N_ESTIMATORS = 100    # trees in Random Forest
MAX_ITER     = 1000   # iterations for Logistic Regression


FIGURE_DPI   = 150

for _d in [MODELS_DIR, PLOTS_DIR, REPORTS_DIR,
           os.path.dirname(CLEANED_DATA_PATH)]:
    os.makedirs(_d, exist_ok=True)
