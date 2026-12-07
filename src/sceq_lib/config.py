from pathlib import Path


class SCEQConfig:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    DATA_DIR = PROJECT_ROOT / "example_data"
    OUTPUT_DIR = PROJECT_ROOT / "demo_output"
    INPUTS_TEMPLATE = DATA_DIR / "static"
    CE_BASELINE_DIR = DATA_DIR / "ce"
    STATIC_CSV = DATA_DIR / "sites.csv"
    WEATHER_PATHS_DIR = OUTPUT_DIR / "weather"
    MODEL_DIR = PROJECT_ROOT / "weather_inputs"
    NORMAL_DATA_DIR = MODEL_DIR / "Normal"
    NORMAL_MODEL_PATH = MODEL_DIR / "gnn_cgan_normal_epoch_1300.pth"
    EXTREME_MODEL_PATH = MODEL_DIR / "gnn_cgan_extreme_latest.pth"
    DEMAND_MODEL_DIR = MODEL_DIR / "load_model"
    DEMAND_MODEL_H5 = DEMAND_MODEL_DIR / "MSE_weather_extreme_load_predictor_model.h5"
    PREPROCESSOR_JOBLIB = DEMAND_MODEL_DIR / "MSE_weather_extreme_preprocessor.joblib"
    SCALER_Y_JOBLIB = DEMAND_MODEL_DIR / "MSE_weather_extreme_scaler_y.joblib"

    N_PATHS = 200
    PERIODS = [2030, 2035, 2040, 2045]
    P_EXTREME = 0.10

    EXTREME_CLASSES = {"Heatwave": 1, "Coldwave": 2, "Precipitation": 3}
    EXTREME_WEIGHTS = [0.3, 0.4, 0.3]
    EVENTS_PER_YEAR_MIN = 1
    EVENTS_PER_YEAR_MAX = 3
    EXTREME_SLICES_PER_TYPE = 50

    N_NODES = 222
    N_FEATURES = 4
    K_NEIGHBORS = 6
    SEQ_LEN = 24
    LATENT_DIM = 64
    EMBED_DIM = 32
    HIDDEN_DIM = 64
    CLASS_EMBED_DIM = 16
    COND_FEATURE_DIM = 8

    V_IN = 3.0
    V_OUT = 25.0
    V_RATED = 13.0
    W_ETA = 3.68e-3
    W_K = 0.908
    S_G_STC = 1000.0
    S_T_STC = 25.0
    S_ALPHA = -3.7e-3
    S_U = 0.0256
    W_EFF = 0.85
    HUB_HEIGHT = 80.0
    REF_HEIGHT = 10.0

    T_COOL_THRESH = 26.0
    T_HEAT_THRESH = 5.0
    K_COOL = 0.03
    K_HEAT = 0.01
    LVLIANG_LOAD_RATIO = 0.11087

    DEVICE = "cuda"
    N_WORKERS = 3
    CHECKPOINT_INTERVAL = 5

    BENDERS_MAX_ITER = 200
    BENDERS_GAP_TOL = 0.005


cfg = SCEQConfig()
