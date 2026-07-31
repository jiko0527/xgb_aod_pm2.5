"""Configuration settings for training and evaluation."""

import os

# Root directory configuration
DATA_DIR = os.getenv("XGB_DIR", "./data")
PARA_DIR = os.getenv("XGB_DIR", "./seasonal_parameters")
OUTPUT_DIR = os.getenv("XGB_OUTPUT_DIR", "./output")

# Target Feature Columns
FEATURE_COLUMNS = [
    'PM25', 'SSL', 'AOD', 'DOY_sin', 'DOY_cos', 'HR_sin', 'HR_cos',
    'UWIND', 'VWIND', 'RH', 'TEMP', 'PRESS', 'PBLH', 'PRCP_accum',
    'PRCP_rate', 'RAD', 'NDVI', 'ELV', 'POPDEN', 'latitude', 'longitude'
]

# Season & Depth Configurations
SEASONS = {1: 'WINTER', 2: 'SPRING', 3: 'SUMMER', 4: 'FALL'}
MAX_DEPTHS = {1: 11, 2: 14, 3: 15, 4: 11}