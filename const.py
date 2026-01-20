import os

# Locations where datasets will be created for each simulation
WB_DATASET_DIR = ''
WB_DOUBLE_DATASET_DIR = ''
KOA_DATASET_DIR = ''
KOA_DOUBLE_DATASET_DIR = ''
FR_DATASET_DIR = ''
FR_DOUBLE_DATASET_DIR = ''

# Locations where raw data is stored for each dataset
WB_RAW_DATA_DIR = ''
KOA_RAW_DATA_DIR = ''
FR_RAW_DATA_DIR = ''

# Constants needed for waterbirds dataset setup
CUB_DATA_DIR = WB_RAW_DATA_DIR + '/CUB_200_2011' # Directory to CUB_200_2011 dataset
SEGMENTATIONS_DATA_DIR = WB_RAW_DATA_DIR + '/segmentations' # Directory to bird segmentation dataset
WATER_BIRDS_BACKGROUNDS_DIR = WB_RAW_DATA_DIR + '/clean_augmented_backgrounds' # Backgrounds used by Makar et al. 2021

# Constants needed for koa dataset setup
DICOM_ZIP = ''
XRAY_JSW_PATH = KOA_RAW_DATA_DIR + '/kxr_qjsw_duryea01.txt'
XRAY_SQ_PATH = KOA_RAW_DATA_DIR + '/kxr_sq_bu01.txt'

# Constants for food review dataset setup
REVIEWS_PATH = FR_RAW_DATA_DIR + ''


# Training and validation set size for all datasets
TRAINING_SIZE = 0.8

# Where results will be stored
RESULTS_DIRECTORY = ''
CROSS_VAL_RESULTS_DIRECTORY = ''

# Used for evaluation
TEST_DISTRIBUTIONS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
NUM_FOLDS = 5

NUM_WORKERS = 4