"""
===============================================================================
Module: linear_regression.py
Topic: Linear Regression from Scratch using Gradient Descent (Phase 3 - Week 3)
Author: Saud Ahmed
Organization: OvacSol Pvt. Ltd.
Description:
    Combines vector/matrix math, calculus numerical gradients, and statistics 
    to implement a complete Linear Regression model from scratch.
===============================================================================
"""

import numpy as np
from typing import Tuple, Dict, Any, List
from vectors import dot_product, scalar_multiply, vector_subtract
from calculus import numerical_gradient
from statistics import compute_mean, compute_variance, compute_std_dev


class LinearRegressionFromScratch:
    """
    Simple Linear Regression model (y = w * x + b) built from first principles
    using vector operations and gradient descent optimization.
    """
    def __init__(self, learning_rate: float = 0.01, epochs: int = 1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.w: float = 0.0  # Weight slope parameter
        self.b: float = 0.0  # Bias intercept parameter
        self.cost_history: List[float] = []
        self.w_history: List[float] = []
        self.b_history: List[float] = []

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Computes predictions y_pred = w * X + b.
        
        Parameters:
            X (np.ndarray): Feature array 1D or 2D (N,).
            
        Returns:
            np.ndarray: Predicted values array.
        """
        X = np.asarray(X, dtype=float).flatten()
        return self.w * X + self.b

    def compute_cost(self, X: np.ndarray, y: np.ndarray, w: float = None, b: float = None) -> float:
        """
        Computes Mean Squared Error (MSE) cost function:
        J(w, b) = (1 / (2 * N)) * sum( ( (w * x_i + b) - y_i )^2 ).
        """
        X = np.asarray(X, dtype=float).flatten()
        y = np.asarray(y, dtype=float).flatten()
        w_val = self.w if w is None else w
        b_val = self.b if b is None else b
        
        N = len(y)
        y_pred = w_val * X + b_val
        errors = vector_subtract(y_pred, y)
        cost = (1.0 / (2.0 * N)) * dot_product(errors, errors)
        return float(cost)

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = False) -> Dict[str, Any]:
        """
        Trains the Linear Regression model parameters (w, b) using Gradient Descent.
        
        Parameters:
            X (np.ndarray): Training inputs (Study Hours).
            y (np.ndarray): Target outputs (Exam Marks).
            verbose (bool): Prints training progress if True.
            
        Returns:
            dict: Training summary and convergence stats.
        """
        X = np.asarray(X, dtype=float).flatten()
        y = np.asarray(y, dtype=float).flatten()
        N = len(y)

        # Initialize parameters
        self.w = 0.0
        self.b = 0.0
        self.cost_history = []
        self.w_history = []
        self.b_history = []

        for epoch in range(self.epochs):
            y_pred = self.predict(X)
            errors = vector_subtract(y_pred, y)
            
            # Analytical Gradients derived via calculus:
            # dJ/dw = (1/N) * sum( (y_pred - y) * X )
            # dJ/db = (1/N) * sum( (y_pred - y) )
            dw = (1.0 / N) * dot_product(errors, X)
            db = (1.0 / N) * float(np.sum(errors))

            # Update parameters using Gradient Descent rule
            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db

            cost = self.compute_cost(X, y)
            self.cost_history.append(cost)
            self.w_history.append(self.w)
            self.b_history.append(self.b)

            if verbose and (epoch % 100 == 0 or epoch == self.epochs - 1):
                print(f"Epoch {epoch:4d}/{self.epochs} | Cost: {cost:.6f} | w: {self.w:.4f} | b: {self.b:.4f}")

        return {
            "final_weight": self.w,
            "final_bias": self.b,
            "final_cost": self.cost_history[-1],
            "cost_history": np.array(self.cost_history)
        }

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Evaluates model metrics: MSE, MAE, RMSE, and R-squared score.
        
        R^2 = 1 - (SS_res / SS_tot)
        where SS_res = sum((y - y_pred)^2) and SS_tot = sum((y - y_bar)^2).
        """
        X = np.asarray(X, dtype=float).flatten()
        y = np.asarray(y, dtype=float).flatten()
        y_pred = self.predict(X)

        errors = y - y_pred
        ss_res = dot_product(errors, errors)
        
        y_mean = compute_mean(y)
        total_diff = y - y_mean
        ss_tot = dot_product(total_diff, total_diff)

        mse = ss_res / len(y)
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(mse))
        r2_score = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

        return {
            "MSE": float(mse),
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2_Score": float(r2_score)
        }


def run_linear_regression_demo() -> Dict[str, Any]:
    """
    Demonstrates Linear Regression trained on a synthetic student performance dataset:
    Feature X: Study Hours per Week
    Target y: Exam Score (%)
    
    True underlying relation: y = 3.5 * x + 40.0 + noise
    """
    np.random.seed(42)
    X_hours = np.linspace(2.0, 15.0, 30)
    noise = np.random.normal(0, 3.5, size=30)
    y_marks = 3.5 * X_hours + 40.0 + noise

    model = LinearRegressionFromScratch(learning_rate=0.005, epochs=1500)
    train_info = model.fit(X_hours, y_marks, verbose=False)
    metrics = model.evaluate(X_hours, y_marks)

    return {
        "X_hours": X_hours,
        "y_marks": y_marks,
        "model": model,
        "trained_weight": train_info["final_weight"],
        "trained_bias": train_info["final_bias"],
        "final_cost": train_info["final_cost"],
        "metrics": metrics
    }


if __name__ == "__main__":
    print("--- Linear Regression Module Demonstration ---")
    demo = run_linear_regression_demo()
    print(f"Trained Line Equation: y = {demo['trained_weight']:.4f} * x + {demo['trained_bias']:.4f}")
    print(f"Final Cost (MSE): {demo['final_cost']:.6f}")
    print("Evaluation Metrics:")
    for k, v in demo["metrics"].items():
        print(f"  {k}: {v:.4f}")
