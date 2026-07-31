"""Evaluation metrics for PM2.5 prediction model."""

import numpy as np
from sklearn.metrics import mean_squared_error


def r_score(obs: np.ndarray, exp: np.ndarray) -> str:
    """Calculate Pearson Correlation Coefficient (R)."""
    obs_mean = np.mean(obs)
    exp_mean = np.mean(exp)
    num = np.sum((obs - obs_mean) * (exp - exp_mean))
    den = np.sqrt(np.sum((exp - exp_mean) ** 2) * np.sum((obs - obs_mean) ** 2))
    return f"{num / den:.4f}"


def mbe(obs: np.ndarray, pred: np.ndarray) -> str:
    """Calculate Mean Bias Error (MBE)."""
    return f"{np.mean(pred - obs):.4f}"


def rmse(obs: np.ndarray, pred: np.ndarray) -> str:
    """Calculate Root Mean Squared Error (RMSE)."""
    return f"{np.sqrt(mean_squared_error(obs, pred)):.4f}"


def ioa(obs: np.ndarray, exp: np.ndarray) -> str:
    """Calculate Index of Agreement (IOA)."""
    obs_mean = np.mean(obs)
    num = np.sum((exp - obs) ** 2)
    den = np.sum((np.abs(exp - obs_mean) + np.abs(obs - obs_mean)) ** 2)
    return f"{1 - (num / den):.4f}"


def all_stats(obs: np.ndarray, pred: np.ndarray) -> list[str]:
    """Return all statistical metrics [IOA, R, RMSE, MBE]."""
    return [
        ioa(obs, pred),
        r_score(obs, pred),
        rmse(obs, pred),
        mbe(obs, pred)
    ]