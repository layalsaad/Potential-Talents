"""Project-wide constants: file locations, the input schema and the default search."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "potential-talents.xlsx"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# Columns the input file must contain. Note: the file says "connection" (singular).
REQUIRED_COLUMNS = ["id", "job_title", "location", "connection"]

# Default search for this role. The keywords are alternatives ("aspiring" OR "seeking").
KEYWORDS = ["aspiring human resources", "seeking human resources"]

RANDOM_STATE = 42


# Automatic labelling from the TF-IDF similarity score (see notebooks/02_auto_labelling.ipynb).
# At or above FIT_MIN_SCORE -> label 1; at or below NOT_FIT_MAX_SCORE -> label 0;
# in between -> no label (too uncertain to teach a model).
FIT_MIN_SCORE = 0.3
NOT_FIT_MAX_SCORE = 0.0


# Pretrained word vectors (downloaded once by gensim, cached in ~/gensim-data).
WORD_VECTORS = "glove-wiki-gigaword-100"


# Logistic regression strength. Not tuned: the automatic labels are perfectly separable, so
# cross-validation always prefers weaker regularization, i.e. a more overconfident copy of them.
MODEL_C = 1.0



# How much one expert judgement (a star, or a candidate passed over) counts compared with one
# automatic label. Chosen in notebooks/05_starring.ipynb: higher weights learn faster but let a
# mistaken star do more damage; 2 keeps most of the gain with a better worst case.
FEEDBACK_WEIGHT = 2.0


# Where the command-line tool writes its ranked list (ignored by git: it holds client data).
OUTPUT_PATH = PROJECT_ROOT / "data" / "output" / "ranked_candidates.csv"