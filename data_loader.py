"""Data pre-processing and feature engineering pipeline."""

import os
import datetime
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
from config import FEATURE_COLUMNS


def add_cyclical_time_features(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Engineer seasonal and cyclical time features (Sine/Cosine transformation)."""
    year_days = int(datetime.date(year, 12, 31).strftime('%j'))
    timestamps = pd.to_datetime(df['UTC_date'])

    df['SSL'] = (timestamps.dt.month % 12 // 3) + 1
    df['YEAR'] = timestamps.dt.year

    doy = timestamps.dt.dayofyear
    df['DOY_sin'] = np.sin(2 * np.pi * doy / year_days)
    df['DOY_cos'] = np.cos(2 * np.pi * doy / year_days)

    hour = timestamps.dt.hour
    df['HR_sin'] = np.sin(2 * np.pi * hour / 24)
    df['HR_cos'] = np.cos(2 * np.pi * hour / 24)

    return df


def preprocess_dataframe(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """Filter invalid rows and encode object variables."""
    df = df[df["PM25"] >= 0]
    
    if is_train:
        df = df[df["AOD"].notna()]
        df = df[~df["AOD"].isin([np.inf])]
        df = df[FEATURE_COLUMNS].dropna(subset=['AOD', 'PM25']).reset_index(drop=True)
    else:
        df['AOD'] = df['AOD'].replace([np.inf, -np.inf], np.nan)
        val_cols = ['UTC_date'] + FEATURE_COLUMNS
        df = df[val_cols].dropna(subset=['PM25']).dropna(subset=['AOD'], how='all').reset_index(drop=True)

    # Label encoding categorical features if any
    for col in df.columns:
        if df[col].dtype == 'object' and col != 'UTC_date':
            lbl = LabelEncoder()
            df[col] = lbl.fit_transform(df[col].astype(str))

    return df


def load_dataset(data_dir: str, station_list: list, years: list[int], is_train: bool = True) -> pd.DataFrame:
    """Load and aggregate station pickles over multiple years."""
    combined_df = pd.DataFrame()

    for year in years:
        year_path = os.path.join(data_dir, '033', str(year))
        file_list = []

        for root, _, files in os.walk(year_path):
            for file in sorted(files):
                name, ext = os.path.splitext(file)
                if ext == '.pickle' and int(name[14:20]) in station_list and len(name) != 32:
                    file_list.append(os.path.join(root, file))

        file_list = sorted(file_list)

        for filepath in tqdm(file_list, desc=f"Loading {year}"):
            df = pd.read_pickle(filepath)
            df = add_cyclical_time_features(df, year)
            df = preprocess_dataframe(df, is_train=is_train)
            
            if not df.empty:
                combined_df = pd.concat([combined_df, df], ignore_index=True)

    return combined_df