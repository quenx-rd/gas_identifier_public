import os

D_ROOT = os.path.dirname(os.path.abspath(__file__)) + '/..'
D_RAW_DATA = D_ROOT + '/d1_raw_data'
D_DATASET = D_ROOT + '/d2_dataset'
D_MODELS = D_ROOT + '/d3_models'
D_TRAIN = D_ROOT + '/d4_training'
D_EVAL = D_ROOT + '/d5_evaluation'
D_LOGS = D_ROOT + '/d6_logs'

USE_PCA = False
PCA_COMPONENTS = 5

MODEL_NAME_CLASS = 'class'
MODEL_NAME_REG = 'reg'
MODEL_NAME_MULTI = 'multi'
MODEL_NAME_KNN = 'knn'
MODEL_NAME_LSVM = 'lsvm'
MODEL_NAME_KSVM = 'ksvm'
MODEL_NAME_LDA = 'lda'
MODEL_NAME_MLP = 'mlp'
MODEL_NAME_RF = 'rf'
MODEL_NAME_DT = 'dt'
MODEL_NAME_GNB = 'gnb'
MODEL_NAME_QDA = 'qda'
MODEL_NAME_GB = 'gb'
MODEL_NAME_LR = 'lr'

MODEL_MULTI_OUT_CLASS = 'output_' + MODEL_NAME_CLASS
MODEL_MULTI_OUT_REG = 'output_' + MODEL_NAME_REG

MODEL_MULTI_SOL_SHARED = 'shared'
MODEL_MULTI_SOL_CONCAT = 'concat'
MODEL_MULTI_SOL_ATTN = 'attn'
MODEL_MULTI_SOL_SEL = MODEL_MULTI_SOL_ATTN

METRIC_ACC = 'accuracy'
METRIC_MAPE = 'MAPE'
METRIC_MAE = 'MAE'

F_EXT_DATASET = '_dataset.h5'
F_EXT_DATASET_INFO = '_dataset_info.txt'
F_EXT_LOG = '.log'
F_EXT_MODEL = '_model.keras'
F_EXT_MODEL_ML = '_model.pkl'
F_EXT_MODEL_IMG = '_model.png'
F_EXT_MODEL_SUMM = '_model_summary.txt'
F_EXT_MODEL_METRICS = '_model_metrics.csv'
F_EXT_CKPT = '_ckpt.weights.h5'
F_EXT_PCA = '_pca.pkl'
F_EXT_HIST = '_hist.csv'
F_EXT_HIST_IMG = '_hist.png'

F_EXT_K_EPSILON = '_k_epsilon.csv'
F_EXT_K_EPSILON_IMG = '_k_epsilon.png'
F_EXT_CONF_MATRIX = '_confusion_matrix.png'
F_EXT_RESIDUAL = '_residual.png'
F_EXT_GASES_COMP = '_gases_comparison.csv'
F_EXT_VIS_FEATS = '_vis_feats.png'


F_DATASET_COL_X_TRAIN = 'X_train'
F_DATASET_COL_Y1_TRAIN = 'Y1_train'
F_DATASET_COL_Y2_TRAIN = 'Y2_train'
F_DATASET_COL_X_TEST = 'X_test'
F_DATASET_COL_Y1_TEST = 'Y1_test'
F_DATASET_COL_Y2_TEST = 'Y2_test'

F_COL_K = 'k'
F_COL_EPSILON = 'epsilon'
F_COL_METRIC_ACC = 'accuracy'
F_COL_METRIC_PREC = 'precision'
F_COL_METRIC_REC = 'recall'
F_COL_METRIC_F1 = 'f1'
F_COL_METRIC_MAPE = 'mape'
F_COL_METRIC_MAE = 'mae'
F_COL_METRIC_STD_DEV = 'std_dev'

DECIMAL_PLACES = 5

POINTS_PER_SAMP_ORIG = 105
POINTS_PER_SAMP_ADDED = 10
POINTS_PER_SAMP = (POINTS_PER_SAMP_ORIG + POINTS_PER_SAMP_ADDED)

GASES = {
    'CO': {
        'num': 0,
        'data': [
            {
                'file': 'CO.csv',
                'concs': [
                    {'value': 5.0, 'start_point': 120, 'samples': None},
                    {'value': 10.0, 'start_point': 405, 'samples': None},
                    {'value': 25.0, 'start_point': 670, 'samples': None},
                    {'value': 50.0, 'start_point': 920, 'samples': None},
                    {'value': 75.0, 'start_point': 1170, 'samples': None},
                    {'value': 100.0, 'start_point': 1400, 'samples': None}
                ]
            }
        ]
    },
    'H2': {
        'num': 1,
        'data': [
            {
                'file': 'H2.csv',
                'concs': [
                    {'value': 5.0, 'start_point': 170, 'samples': None},
                    {'value': 10.0, 'start_point': 440, 'samples': None},
                    {'value': 25.0, 'start_point': 690, 'samples': None},
                    {'value': 50.0, 'start_point': 932, 'samples': None},
                    {'value': 75.0, 'start_point': 1160, 'samples': None},
                    {'value': 100.0, 'start_point': 1388, 'samples': None}
                ]
            }
        ]
    },
    'NH3': {
        'num': 2,
        'data': [
            {
                'file': 'NH3.csv',
                'concs': [
                    {'value': 5.0, 'start_point': 155, 'samples': None},
                    {'value': 10.0, 'start_point': 473, 'samples': None},
                    {'value': 25.0, 'start_point': 760, 'samples': None},
                    {'value': 50.0, 'start_point': 1026, 'samples': None},
                    {'value': 75.0, 'start_point': 1280, 'samples': None},
                    {'value': 100.0, 'start_point': 1526, 'samples': None}
                ]
            }
        ]
    },
    'C2H5OH': {
        'num': 3,
        'data': [
            {
                'file': 'C2H5OH.csv',
                'concs': [
                    {'value': 5.0, 'start_point': 150, 'samples': None},
                    {'value': 10.0, 'start_point': 450, 'samples': None},
                    {'value': 25.0, 'start_point': 717, 'samples': None},
                    {'value': 50.0, 'start_point': 970, 'samples': None},
                    {'value': 75.0, 'start_point': 1220, 'samples': None},
                    {'value': 100.0, 'start_point': 1460, 'samples': None}
                ]
            }
        ]
    },
    'CH3OCH3': {
        'num': 4,
        'data': [
            {
                'file': 'CH3OCH3.csv',
                'concs': [
                    {'value': 5.0, 'start_point': 121, 'samples': None},
                    {'value': 10.0, 'start_point': 419, 'samples': None},
                    {'value': 25.0, 'start_point': 680, 'samples': None},
                    {'value': 50.0, 'start_point': 940, 'samples': None},
                    {'value': 75.0, 'start_point': 1190, 'samples': None},
                    {'value': 100.0, 'start_point': 1420, 'samples': None}
                ]
            }
        ]
    },
    'H2S': {
        'num': 5,
        'data': [
            {
                'file': 'H2S.csv',
                'concs': [
                    {'value': 0.5, 'start_point': 100, 'samples': None},
                    {'value': 1.0, 'start_point': 395, 'samples': None},
                    {'value': 2.5, 'start_point': 667, 'samples': None},
                    {'value': 5.0, 'start_point': 920, 'samples': None},
                    {'value': 7.5, 'start_point': 1170, 'samples': None},
                    {'value': 10.0, 'start_point': 1400, 'samples': None}
                ]
            }
        ]
    },
    'SO2': {
        'num': 6,
        'data': [
            {
                'file': 'SO2.csv',
                'concs': [
                    {'value': 0.5, 'start_point': 80, 'samples': None},
                    {'value': 1.0, 'start_point': 350, 'samples': None},
                    {'value': 2.5, 'start_point': 600, 'samples': None},
                    {'value': 5.0, 'start_point': 850, 'samples': None},
                    {'value': 7.5, 'start_point': 1070, 'samples': None},
                    {'value': 10.0, 'start_point': 1300, 'samples': None}
                ]
            }
        ]
    },
    'NO2': {
        'num': 7,
        'data': [
            {
                'file': 'NO2.csv',
                'concs': [
                    {'value': 0.5, 'start_point': 122, 'samples': None},
                    {'value': 1.0, 'start_point': 397, 'samples': None},
                    {'value': 2.5, 'start_point': 655, 'samples': None},
                    {'value': 5.0, 'start_point': 922, 'samples': None},
                    {'value': 7.5, 'start_point': 1152, 'samples': None},
                    {'value': 10.0, 'start_point': 1397, 'samples': None}
                ]
            }
        ]
    },

    # This is special Gas.
    # The other Gas has 6 conectrations, the Air needs also has 6 experiments.
    # We need the same number is to split data for cross validation.
    'Air': {
        'num': 8,
        'data': [
            {
                'file': 'CO.csv',
                'concs': [
                    {'value': 0.0, 'start_point': 260, 'samples': None}
                ]
            },
            {
                'file': 'H2.csv',
                'concs': [
                    {'value': 0.0, 'start_point': 305, 'samples': None},
                ]
            },
            {
                'file': 'NH3.csv',
                'concs': [
                    {'value': 0.0, 'start_point': 310, 'samples': None},
                ]
            },
            {
                'file': 'C2H5OH.csv',
                'concs': [
                    {'value': 0.0, 'start_point': 300, 'samples': None},
                ]
            },
            {
                'file': 'CH3OCH3.csv',
                'concs': [
                    {'value': 0.0, 'start_point': 270, 'samples': None},
                ]
            },
            {
                'file': 'H2S.csv',
                'concs': [
                    {'value': 0.0, 'start_point': 260, 'samples': None},
                ]
            }
        ]
    }
}
