"""
===============================================================================
Module: probability.py
Topic: Probability Rules, Simulations, Bayes' Theorem & Distributions (Phase 3 - Week 3)
Author: Saud Ahmed
Organization: OvacSol Pvt. Ltd.
Description:
    Provides probability simulation tools, dice/coin experiments, Bayes' 
    Theorem calculations, and Gaussian/Normal distribution generation.
===============================================================================
"""

import numpy as np
from typing import Dict, Any, Tuple, Union


def simulate_dice_rolls(num_rolls: int = 1000, seed: int = 42) -> Dict[str, Any]:
    """
    Simulates rolling a fair 6-sided die `num_rolls` times.
    Calculates experimental vs theoretical probabilities for each side.
    
    Parameters:
        num_rolls (int): Number of rolls to simulate.
        seed (int): Random seed for reproducibility.
        
    Returns:
        dict: Counts, experimental probabilities, theoretical probabilities, and error metrics.
    """
    np.random.seed(seed)
    rolls = np.random.randint(1, 7, size=num_rolls)
    
    counts = {side: int(np.sum(rolls == side)) for side in range(1, 7)}
    experimental_prob = {side: counts[side] / num_rolls for side in range(1, 7)}
    theoretical_prob = {side: 1.0 / 6.0 for side in range(1, 7)}
    
    absolute_errors = {
        side: abs(experimental_prob[side] - theoretical_prob[side]) 
        for side in range(1, 7)
    }
    
    return {
        "num_rolls": num_rolls,
        "counts": counts,
        "experimental_probabilities": experimental_prob,
        "theoretical_probabilities": theoretical_prob,
        "absolute_errors": absolute_errors,
        "max_error": max(absolute_errors.values()),
        "mean_error": float(np.mean(list(absolute_errors.values())))
    }


def simulate_coin_flips(num_flips: int = 1000, seed: int = 42) -> Dict[str, Any]:
    """
    Simulates flipping a fair coin (0 = Tails, 1 = Heads) `num_flips` times.
    
    Parameters:
        num_flips (int): Total flips.
        seed (int): Random seed.
        
    Returns:
        dict: Heads count, Tails count, and probabilities.
    """
    np.random.seed(seed)
    flips = np.random.choice(["Heads", "Tails"], size=num_flips, p=[0.5, 0.5])
    
    heads_count = int(np.sum(flips == "Heads"))
    tails_count = int(np.sum(flips == "Tails"))
    
    return {
        "num_flips": num_flips,
        "heads_count": heads_count,
        "tails_count": tails_count,
        "p_heads_experimental": heads_count / num_flips,
        "p_tails_experimental": tails_count / num_flips,
        "p_theoretical": 0.5
    }


def bayes_theorem(p_a: float, p_b_given_a: float, p_b_given_not_a: float) -> float:
    """
    Calculates posterior probability P(A|B) using Bayes' Theorem:
    P(A|B) = [P(B|A) * P(A)] / P(B)
    where P(B) = P(B|A) * P(A) + P(B|~A) * P(~A).
    
    Parameters:
        p_a (float): Prior probability P(A).
        p_b_given_a (float): Likelihood P(B|A).
        p_b_given_not_a (float): Likelihood P(B|~A).
        
    Returns:
        float: Posterior probability P(A|B).
    """
    if not (0 <= p_a <= 1 and 0 <= p_b_given_a <= 1 and 0 <= p_b_given_not_a <= 1):
        raise ValueError("Probabilities must be in range [0, 1].")
        
    p_not_a = 1.0 - p_a
    p_b = (p_b_given_a * p_a) + (p_b_given_not_a * p_not_a)
    
    if p_b == 0:
        raise ValueError("P(B) is 0; cannot compute posterior probability.")
        
    return (p_b_given_a * p_a) / p_b


def gaussian_pdf(x: Union[float, np.ndarray], mean: float = 0.0, std_dev: float = 1.0) -> Union[float, np.ndarray]:
    """
    Computes the Probability Density Function (PDF) of a Gaussian / Normal Distribution:
    f(x) = (1 / (sigma * sqrt(2 * pi))) * exp( -0.5 * ((x - mu) / sigma)^2 ).
    
    Parameters:
        x (float or np.ndarray): Value or array of values.
        mean (float): Mean mu.
        std_dev (float): Standard deviation sigma.
        
    Returns:
        Probability density value(s).
    """
    if std_dev <= 0:
        raise ValueError("Standard deviation sigma must be positive.")
    coeff = 1.0 / (std_dev * np.sqrt(2.0 * np.pi))
    exponent = -0.5 * (((x - mean) / std_dev) ** 2)
    return coeff * np.exp(exponent)


def generate_gaussian_samples(mean: float = 75.0, std_dev: float = 10.0, size: int = 1000, seed: int = 42) -> np.ndarray:
    """Generates synthetic random samples from a Gaussian distribution."""
    np.random.seed(seed)
    return np.random.normal(loc=mean, scale=std_dev, size=size)


def run_probability_practice_task() -> Dict[str, Any]:
    """
    Executes Day 5 Practice Task from Phase 3 curriculum:
    Write a Python script that simulates rolling a die 1000 times, then calculates 
    the experimental probability of each outcome and compares it with theoretical probability (1/6).
    """
    dice_results = simulate_dice_rolls(num_rolls=1000, seed=42)
    
    # Example Bayes calculation (e.g. Medical Test / Spam Filter scenario)
    # Disease prevalence P(D) = 0.01
    # Test sensitivity P(+|D) = 0.95
    # False positive rate P(+|~D) = 0.05
    posterior_prob = bayes_theorem(p_a=0.01, p_b_given_a=0.95, p_b_given_not_a=0.05)
    
    return {
        "dice_simulation": dice_results,
        "bayes_example": {
            "scenario": "Medical Test Diagnostic Accuracy",
            "prior_P(Disease)": 0.01,
            "sensitivity_P(+|Disease)": 0.95,
            "false_positive_P(+|Healthy)": 0.05,
            "posterior_P(Disease|+)": posterior_prob
        }
    }


if __name__ == "__main__":
    print("--- Probability Module Practice Task Output ---")
    res = run_probability_practice_task()
    print("Dice Simulation Results:")
    for side, p_exp in res["dice_simulation"]["experimental_probabilities"].items():
        p_theo = res["dice_simulation"]["theoretical_probabilities"][side]
        err = res["dice_simulation"]["absolute_errors"][side]
        print(f"  Side {side}: Exp = {p_exp:.4f}, Theo = {p_theo:.4f}, Error = {err:.4f}")
    print("\nBayes Theorem Example:")
    print(f"  P(Disease | Positive Test) = {res['bayes_example']['posterior_P(Disease|+)']:.4f}")
