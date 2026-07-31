"""Model training pipeline for seasonal XGBoost models."""

import os
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from bayes_opt import BayesianOptimization
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


from config import DATA_DIR, PARA_DIR, SEASONS
from data_loader import load_dataset
from metrics import all_stats

XGBOOST_BOUNDARY = {
    "learning_rate": (0.01, 0.3),
    "n_estimators": (100, 2000),
    "gamma": (0, 100),
    "min_child_weight": (0, 3),
    "subsample": (0.5, 1.0),
    "colsample_bytree": (0.2, 1.0),
    "colsample_bylevel": (0.2, 1.0),
    "colsample_bynode": (0.2, 1.0),
}

def train_with_bo(X_train, y_train, X_val, y_val, max_depth, nthread=-1):
    """Run Bayesian Optimization for hyperparameter tuning on XGBoost Regressor."""
    def xgb_cv(learning_rate, n_estimators, gamma, min_child_weight, subsample,
               colsample_bytree, colsample_bylevel, colsample_bynode):

        model = xgb.XGBRegressor(
            tree_method="hist",
            device="cuda",
            max_depth=int(max_depth),
            learning_rate=learning_rate,
            n_estimators=int(n_estimators),
            gamma=gamma,
            min_child_weight=min_child_weight,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            colsample_bylevel=colsample_bylevel,
            colsample_bynode=colsample_bynode,
            nthread=nthread
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        return r2_score(y_val, y_pred)

    bo = BayesianOptimization(f=xgb_cv, pbounds=XGBOOST_BOUNDARY, verbose=0, random_state=42)
    bo.maximize(init_points=2, n_iter=28, acq="ei", xi=0.0)
    return bo.max


def train_seasonal_models(data_dev: pd.DataFrame, data_test: pd.DataFrame):
    """Train separate XGBoost models for each season and max depths."""
    ssn_pred, utc_time, obs = [], [], []

    for i in range(1, 5):
        # Seasonal Split
        train_ssl = data_dev[data_dev['SSL'] == i].drop(columns=['SSL']).reset_index(drop=True)
        feature_names = train_ssl.columns[1:]

        X_dev = np.vstack(train_ssl.values[:, 1:])
        y_dev = np.vstack(train_ssl.values[:, 0])

        X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size = 0.2, random_state = 42)

        X_train = pd.DataFrame(data=X_train, columns=feature_names)
        X_val = pd.DataFrame(data=X_val, columns=feature_names)

        eval_set = [(X_train, y_train), (X_val, y_val)]

        test_ssl = data_test[data_test['SSL'] == i].dropna().drop(columns=['SSL']).reset_index(drop=True)
        X_test = pd.DataFrame(data=test_ssl.iloc[:, 2:], columns=feature_names)
        y_test = np.vstack(test_ssl.iloc[:, 1])


        # Fit and Save
        for max_depth in range(8,16):
            max_bo = train_with_bo(X_train, y_train, X_val, y_val, int(max_depth))

            XGB_parameters = max_bo['params']

            PATH = PARA_DIR+f'{i:02d}/'
            if not os.path.exists(PATH):
                os.makedirs(PATH)        
            
            with open(PATH+'XGB_max_'+ f'{max_depth:02d}_'+f'{i:02d}' +'.json', "w") as json_file:
                json.dump(XGB_parameters, json_file)

            with open(PATH+'XGB_parameters_'+ f'{max_depth:02d}_' +f'{i:02d}' +'.json', "w") as json_file:
                json.dump(XGB_parameters, json_file)

            xgb_parms=xgb.XGBRegressor(
                tree_method='hist',
                device = 'cuda',
                gamma = XGB_parameters['gamma'],
                learning_rate = XGB_parameters['learning_rate'],
                max_depth = max_depth, 
                min_child_weight = XGB_parameters['min_child_weight'],
                n_estimators = int(XGB_parameters['n_estimators']),
                subsample = XGB_parameters['subsample'],
                colsample_bytree = XGB_parameters['colsample_bytree'], 
                colsample_bylevel = XGB_parameters['colsample_bylevel'],
                colsample_bynode = XGB_parameters['colsample_bynode'],
                nthread = -1)

            y_pred = xgb_parms.fit(X_train, y_train, eval_set = eval_set, verbose = False).predict(X_test)

            obs_arr = np.squeeze(y_test)
            pred_arr = np.squeeze(y_pred)
            stats = all_stats(obs_arr, pred_arr)

            print(f"Overall Testing Results for {SEASONS[i]} at max depth {max_depth} [IOA, R, RMSE, MB]: {stats}")


if __name__ == "__main__":
    # Load station lists
   
    
    mr_df = pd.read_csv(os.path.join(DATA_DIR, 'AIRKOREA_2016_2020_stat_low_mr.csv'))
    test_list = pd.read_csv(os.path.join(DATA_DIR, 'test_station_list_20221212.csv'), index_col=0)

    train_stations = list(mr_df[~mr_df['측정소코드'].isin(test_list['0'])]['측정소코드'])
    test_stations = list(test_list['0'])

    years = list(range(2016, 2021))
    
    print("Loading Development Dataset...")
    df_dev = load_dataset(DATA_DIR, train_stations, years, is_train=True)
    
    print("Loading Hold-out Testing Dataset...")
    df_test = load_dataset(DATA_DIR, test_stations, years, is_train=False)

    print("Training Models with Bayesian Optimization...")
    train_seasonal_models(df_dev, df_test)