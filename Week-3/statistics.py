"""
===============================================================================
Module: statistics.py
Topic: Descriptive Statistics & Correlation Analysis (Phase 3 - Week 3)
Author: Saud Ahmed
Organization: OvacSol Pvt. Ltd.
Description:
    Provides descriptive statistics functions from first principles:
    mean, median, mode, range, variance, standard deviation, and Pearson correlation.
===============================================================================
"""

import numpy as np
from typing import Dict, Any, List, Union, Tuple


def compute_mean(data: np.ndarray) -> float:
    """
    Computes arithmetic mean: mu = sum(x_i) / N from first principles.
    """
    data = np.asarray(data, dtype=float)
    if len(data) == 0:
        raise ValueError("Cannot compute mean of empty dataset.")
    total = 0.0
    for val in data:
        total += val
    return total / len(data)


def compute_median(data: np.ndarray) -> float:
    """
    Computes median (middle value of sorted dataset).
    """
    data = np.asarray(data, dtype=float)
    if len(data) == 0:
        raise ValueError("Cannot compute median of empty dataset.")
    sorted_data = np.sort(data)
    n = len(sorted_data)
    mid = n // 2
    if n % 2 == 1:
        return float(sorted_data[mid])
    else:
        return float((sorted_data[mid - 1] + sorted_data[mid]) / 2.0)


def compute_mode(data: np.ndarray) -> List[float]:
    """
    Computes mode(s) (most frequently occurring value(s)).
    """
    data = np.asarray(data, dtype=float)
    if len(data) == 0:
        raise ValueError("Cannot compute mode of empty dataset.")
    
    unique_vals, counts = np.unique(data, return_counts=True)
    max_count = np.max(counts)
    modes = unique_vals[counts == max_count].tolist()
    return modes


def compute_range(data: np.ndarray) -> float:
    """Computes sample range: max(x) - min(x)."""
    data = np.asarray(data, dtype=float)
    if len(data) == 0:
        raise ValueError("Cannot compute range of empty dataset.")
    return float(np.max(data) - np.min(data))


def compute_variance(data: np.ndarray, sample: bool = True) -> float:
    """
    Computes variance: sigma^2 = sum((x_i - mean)^2) / (N - ddof)
    ddof = 1 for sample variance, 0 for population variance.
    """
    data = np.asarray(data, dtype=float)
    n = len(data)
    if n <= 1 and sample:
        raise ValueError("Sample variance requires at least 2 data points.")
    
    mean_val = compute_mean(data)
    ss_diff = 0.0
    for val in data:
        ss_diff += (val - mean_val) ** 2
        
    ddof = 1 if sample else 0
    return ss_diff / (n - ddof)


def compute_std_dev(data: np.ndarray, sample: bool = True) -> float:
    """Computes standard deviation: sigma = sqrt(variance)."""
    return np.sqrt(compute_variance(data, sample=sample))


def compute_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """
    Computes Pearson correlation coefficient r:
    r = sum((x_i - x_bar) * (y_i - y_bar)) / sqrt( sum((x_i - x_bar)^2) * sum((y_i - y_bar)^2) ).
    
    Parameters:
        x (np.ndarray): First variable array.
        y (np.ndarray): Second variable array.
        
    Returns:
        float: Pearson r value in range [-1.0, 1.0].
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y):
        raise ValueError(f"Array length mismatch for correlation: {len(x)} vs {len(y)}")
    if len(x) <= 1:
        raise ValueError("Correlation requires at least 2 points.")
        
    mean_x = compute_mean(x)
    mean_y = compute_mean(y)
    
    num = 0.0
    denom_x = 0.0
    denom_y = 0.0
    
    for i in range(len(x)):
        dx = x[i] - mean_x
        dy = y[i] - mean_y
        num += dx * dy
        denom_x += dx ** 2
        denom_y += dy ** 2
        
    denom = np.sqrt(denom_x * denom_y)
    if denom == 0:
        return 0.0
    return num / denom


def run_statistics_practice_task() -> Dict[str, Any]:
    """
    Executes Day 5 Statistics Practice Task from Phase 3 curriculum:
    Using a list/array of student marks, compute the mean, median, mode, variance, 
    and standard deviation using NumPy/statistics functions, then interpret in a short comment 
    what the standard deviation tells you about the class's performance.
    """
    # Sample dataset of 20 student exam marks (%)
    student_marks = np.array([
        85, 92, 78, 88, 90, 65, 72, 88, 95, 80,
        84, 88, 70, 76, 91, 88, 62, 85, 79, 93
    ], dtype=float)
    
    mean_val = compute_mean(student_marks)
    median_val = compute_median(student_marks)
    mode_vals = compute_mode(student_marks)
    var_val = compute_variance(student_marks, sample=True)
    std_val = compute_std_dev(student_marks, sample=True)
    range_val = compute_range(student_marks)
    
    interpretation = (
        f"Interpretation of Standard Deviation ({std_val:.2f}):\n"
        f"The mean student score is {mean_val:.2f}% with a standard deviation of {std_val:.2f} percentage points. "
        f"This relatively low standard deviation indicates that student performance is closely clustered "
        f"around the class average (68% of students scored between {mean_val - std_val:.2f}% and {mean_val + std_val:.2f}%), "
        f"demonstrating high consistency in class understanding with few extreme high or low outliers."
    )
    
    return {
        "dataset_size": len(student_marks),
        "mean": mean_val,
        "median": median_val,
        "mode": mode_vals,
        "range": range_val,
        "variance": var_val,
        "std_dev": std_val,
        "interpretation": interpretation
    }


if __name__ == "__main__":
    print("--- Statistics Module Practice Task Output ---")
    res = run_statistics_practice_task()
    for k, v in res.items():
        if k != "interpretation":
            print(f"  {k}: {v}")
    print(f"\n{res['interpretation']}")
