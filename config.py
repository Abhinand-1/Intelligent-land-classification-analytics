"""
Configuration module for Palakkad Land-Cover Classification Web App.
Contains class definitions, color palettes, default spatial boundaries, date ranges, and model hyperparameters.
"""

# Default Google Earth Engine GCP Project ID (User can overwrite via UI)
DEFAULT_EE_PROJECT = "your-gcp-project-id"

# Default Bounding Box for Palakkad Sub-Region Study Area
# [xmin (lon_min), ymin (lat_min), xmax (lon_max), ymax (lat_max)]
DEFAULT_AOI_BOUNDS = [76.55, 10.65, 76.90, 10.95]
DEFAULT_MAP_CENTER = [10.80, 76.725]
DEFAULT_MAP_ZOOM = 11

# Land Cover Class Scheme
CLASS_NAMES = [
    "Dense Forest",
    "Agroforestry / TOF",
    "Cropland",
    "Built-up",
    "Water"
]

CLASS_PALETTE = [
    "0b6623",  # 1: Dense Forest (Dark Green)
    "76b041",  # 2: Agroforestry / TOF (Light Green)
    "e3c700",  # 3: Cropland (Yellow)
    "d7191c",  # 4: Built-up (Red)
    "2c7fb8"   # 5: Water (Blue)
]

CLASS_DETAILS = {
    1: {
        "name": "Dense Forest",
        "color": "#0b6623",
        "desc": "Western Ghats foothill evergreen/semi-evergreen dense forest (>70% canopy)"
    },
    2: {
        "name": "Agroforestry / TOF",
        "color": "#76b041",
        "desc": "Trees-outside-Forest, homestead crop-tree gardens, scattered tree canopy"
    },
    3: {
        "name": "Cropland",
        "color": "#e3c700",
        "desc": "Palakkad paddy belt & seasonal agricultural fields"
    },
    4: {
        "name": "Built-up",
        "color": "#d7191c",
        "desc": "Impervious structures, residential areas, Palakkad city urban footprint"
    },
    5: {
        "name": "Water",
        "color": "#2c7fb8",
        "desc": "Malampuzha reservoir, Walayar lake, rivers, and water bodies"
    }
}

# Sentinel-2 Band Definitions
S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

# Default Compositing Seasonal Date Ranges
DEFAULT_POST_MONSOON_START = "2023-10-01"
DEFAULT_POST_MONSOON_END = "2023-12-31"
DEFAULT_SUMMER_START = "2024-02-01"
DEFAULT_SUMMER_END = "2024-04-30"
DEFAULT_CLOUD_PCT = 40

# Classifier Defaults
DEFAULT_RF_TREES = 200
DEFAULT_RF_MIN_LEAF = 3
DEFAULT_TRAIN_RATIO = 0.7
DEFAULT_SAMPLE_SEED = 42

# Default Stratified Sampling Points per Class [Class 1..5]
DEFAULT_CLASS_POINTS = {
    1: 150,  # Dense Forest
    2: 150,  # Agroforestry / TOF
    3: 150,  # Cropland
    4: 100,  # Built-up
    5: 60    # Water
}
