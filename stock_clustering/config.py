"""Central configuration. All paths are relative to the ml-service root."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "dataset.csv"
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "clustering_model.pkl"
METADATA_PATH = MODELS_DIR / "clustering_metadata.json"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

MODEL_NAME = "warung_stock_risk_kmeans"
MODEL_VERSION = "1.0.0"
RANDOM_STATE = 42
K_RANGE = range(2, 9)
N_INIT = 20

ID_COLUMN = "product_id"
MANAGEMENT_COLUMN = "jenis_pengelolaan"
PHYSICAL_VALUE = "fisik"

# Raw inputs the backend must send (stock position of a product).
INPUT_FEATURES = ["jumlah_stok", "batas_minimum"]
# Features the model actually clusters on (derived inside the pipeline).
MODEL_FEATURES = ["rasio_stok_minimum", "selisih_stok"]

# Rule-based label in the dataset: used ONLY for external validation,
# never as a model feature (it is derived from stock vs minimum -> leakage).
REFERENCE_LABEL_COLUMN = "status_stok"

# Ordered from highest to lowest risk; assigned by centroid stock ratio.
RISK_ORDER = ["Kritis", "Waspada", "Aman"]
RECOMMENDATIONS = {
    "Kritis": "Stok di bawah batas minimum. Prioritaskan restock segera.",
    "Waspada": "Stok di atas batas minimum dengan cadangan terbatas. Pantau dan siapkan pemesanan berikutnya.",
    "Aman": "Cadangan stok besar. Tunda restock; periksa kemungkinan overstock.",
}
