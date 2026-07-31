import os
import gc
import json
import datetime
import numpy as np
import pandas as pd
import xgboost as xgb
from tqdm import tqdm

from data_loader import load_dataset
from metrics import all_stats
from config import SEASONS, MAX_DEPTHS

def run_near_realtime_estimation(
    data_train, 
    hours_list, 
    model_params_dir, 
    window_days=10, 
):


    all_seasonal_results = []

    for ssn in range(1, 5):
        ssn_name = SEASONS[ssn]
        max_depth = MAX_DEPTHS[ssn]
        
        # Filter target timestamps by season
        utc_dt = pd.to_datetime(hours_list)
        ssn_hrs = hours_list[(utc_dt.dt.month % 12 // 3 + 1) == ssn].reset_index(drop=True)

        # Load pre-tuned Bayesian parameters
        param_path = os.path.join(model_params_dir, f"{ssn:02d}", f"XGB_parameters_{max_depth:02d}_2016_2020_{ssn:02d}.json")
        with open(param_path, "r") as f:
            xgb_params = json.load(f)

        xgb_model = xgb.XGBRegressor(
            tree_method='hist',
            device='cuda',
            gamma=xgb_params['gamma'],
            learning_rate=xgb_params['learning_rate'],
            max_depth=max_depth,
            min_child_weight=xgb_params['min_child_weight'],
            n_estimators=int(xgb_params['n_estimators']),
            subsample=xgb_params['subsample'],
            colsample_bytree=xgb_params['colsample_bytree'],
            colsample_bylevel=xgb_params['colsample_bylevel'],
            colsample_bynode=xgb_params['colsample_bynode'],
            nthread=-1
        )

        ssn_results = []

        for i in tqdm(range(len(ssn_hrs)), desc=f"Operational Eval ({ssn_name}, {window_days}d Window)"):
            target_date = datetime.datetime.strptime(ssn_hrs[i], '%Y-%m-%d %H:00:00')

            # Define the rolling window date range (e.g., past 10 days)
            train_date_end = target_date - datetime.timedelta(hours=1)
            train_date_start = target_date - datetime.timedelta(hours=24 * window_days)

            # Filter historical training buffer
            train_mask = pd.to_datetime(data_train['UTC_date']).isin(
                pd.date_range(train_date_start, train_date_end, freq='h')
            )
            train_df = data_train[train_mask].copy()
            
            if train_df.empty:
                continue

            train_df = train_df.drop(columns=['SSL', 'UTC_date'], errors='ignore')
            feature_names = [c for c in train_df.columns if c != 'PM25']

            X_train = train_df[feature_names]
            y_train = train_df['PM25'].values

            # Filter validation/target timestamp data
            val_df = data_train[pd.to_datetime(data_train['UTC_date']) == target_date].reset_index(drop=True)
            if val_df.empty:
                continue

            X_val = val_df[feature_names]
            y_val = val_df['PM25'].values
            time_val = val_df['UTC_date']

            # Train on rolling 10-day window and predict current target hour
            pred = xgb_model.fit(X_train, y_train, verbose=False).predict(X_val)

            res_df = pd.DataFrame({
                'XGB_pred': pred.flatten(),
                'OBS': y_val.flatten(),
                'UTC_time': time_val,
            })
            ssn_results.append(res_df)

            del train_df, X_train, y_train, val_df, X_val, y_val, res_df
            gc.collect()

        if ssn_results:
            ssn_df = pd.concat(ssn_results, ignore_index=True)
            all_seasonal_results.append(ssn_df)

    all_results = pd.concat(all_seasonal_results, ignore_index=True) if all_seasonal_results else pd.DataFrame()
    all_results.sort_values(by=['UTC_time'], inplace=True)
    all_results.reset_index(drop=True, inplace=True)
    
    return all_results