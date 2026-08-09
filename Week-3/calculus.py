"""
===============================================================================
Module: calculus.py
Topic: Derivatives, Numerical Gradients, and Gradient Descent (Phase 3 - Week 3)
Author: Saud Ahmed
Organization: OvacSol Pvt. Ltd.
Description:
    Provides numerical calculus functions: finite-difference derivative 
    estimation, multivariable gradient computation, and a generic 
    Gradient Descent optimization algorithm for AI cost functions.
===============================================================================
"""

import numpy as np
from typing import Callable, Tuple, List, Dict, Any, Union


def numerical_derivative(func: Callable[[float], float], x: float, h: float = 1e-5) -> float:
    """
    Estimates the 1st derivative f'(x) using central finite difference:
    f'(x) ≈ (f(x + h) - f(x - h)) / (2 * h).
    
    Parameters:
        func (Callable): Single-variable continuous scalar function f(x).
        x (float): Evaluation point.
        h (float): Step size for finite difference.
        
    Returns:
        float: Approximate derivative value f'(x).
    """
    return (func(x + h) - func(x - h)) / (2.0 * h)


def numerical_gradient(func: Callable[[np.ndarray], float], x_vec: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """
    Estimates the gradient vector grad(f)(x) = [df/dx1, df/dx2, ...] for a 
    multivariable scalar function f(x1, x2, ...) using central finite differences.
    
    Parameters:
        func (Callable): Function accepting vector x and returning scalar cost.
        x_vec (np.ndarray): Parameter vector x.
        h (float): Step size.
        
    Returns:
        np.ndarray: Gradient vector with same shape as x_vec.
    """
    x_vec = np.asarray(x_vec, dtype=float)
    grad = np.zeros_like(x_vec)
    
    # Iterate over each parameter dimension
    it = np.nditer(x_vec, flags=['multi_index'], op_flags=['readwrite'])
    while not it.finished:
        idx = it.multi_index
        old_val = x_vec[idx]
        
        # f(x + h)
        x_vec[idx] = old_val + h
        fx_plus = func(x_vec)
        
        # f(x - h)
        x_vec[idx] = old_val - h
        fx_minus = func(x_vec)
        
        # Restore original value
        x_vec[idx] = old_val
        
        # Central difference approximation
        grad[idx] = (fx_plus - fx_minus) / (2.0 * h)
        it.iternext()
        
    return grad


def gradient_descent_1d(
    func: Callable[[float], float],
    initial_x: float,
    learning_rate: float = 0.1,
    num_iterations: int = 50,
    tol: float = 1e-6
) -> Dict[str, Any]:
    """
    Performs 1-Dimensional Gradient Descent optimization to minimize f(x).
    
    Parameters:
        func (Callable): Cost function f(x).
        initial_x (float): Starting point.
        learning_rate (float): Step size alpha.
        num_iterations (int): Maximum iterations.
        tol (float): Convergence tolerance.
        
    Returns:
        dict: Final x_min, minimum cost, trajectory history (x_history, cost_history).
    """
    x = float(initial_x)
    x_history = [x]
    cost_history = [func(x)]
    grad_history = []
    
    for iteration in range(num_iterations):
        grad = numerical_derivative(func, x)
        grad_history.append(grad)
        
        # Parameter update: x_new = x_old - alpha * f'(x)
        x_next = x - learning_rate * grad
        cost_next = func(x_next)
        
        x_history.append(x_next)
        cost_history.append(cost_next)
        
        if abs(x_next - x) < tol:
            x = x_next
            break
            
        x = x_next
        
    return {
        "x_minimum": x,
        "minimum_cost": func(x),
        "iterations_completed": len(grad_history),
        "x_history": np.array(x_history),
        "cost_history": np.array(cost_history),
        "grad_history": np.array(grad_history)
    }


def gradient_descent_multivariable(
    cost_func: Callable[[np.ndarray], float],
    initial_params: np.ndarray,
    learning_rate: float = 0.01,
    num_iterations: int = 1000,
    tol: float = 1e-6
) -> Dict[str, Any]:
    """
    Performs Multivariable Gradient Descent to minimize cost_func(params).
    
    Parameters:
        cost_func (Callable): Cost function taking parameter vector.
        initial_params (np.ndarray): Initial guess for parameters.
        learning_rate (float): Learning rate alpha.
        num_iterations (int): Maximum iterations.
        tol (float): Convergence threshold.
        
    Returns:
        dict: Optimal parameters, minimum cost, and iteration history.
    """
    params = np.asarray(initial_params, dtype=float).copy()
    param_history = [params.copy()]
    cost_history = [cost_func(params)]
    
    for iteration in range(num_iterations):
        grad = numerical_gradient(cost_func, params)
        
        # Parameter update rule: theta := theta - alpha * grad
        params -= learning_rate * grad
        cost = cost_func(params)
        
        param_history.append(params.copy())
        cost_history.append(cost)
        
        # Convergence check
        if np.linalg.norm(grad) < tol:
            break
            
    return {
        "optimal_params": params,
        "final_cost": cost_history[-1],
        "iterations": len(cost_history) - 1,
        "param_history": np.array(param_history),
        "cost_history": np.array(cost_history)
    }


def run_calculus_practice_task() -> Dict[str, Any]:
    """
    Executes Day 4 Practice Task from Phase 3 curriculum:
    Write a Python function for a simple quadratic cost function (f(x) = x**2 + 3x + 2),
    compute its derivative manually and using finite-difference approximation in code,
    and use it to implement one step of gradient descent to move x toward minimum.
    
    Analytical minimum:
        f'(x) = 2x + 3 = 0  =>  x_min = -1.5
        f(-1.5) = (-1.5)^2 + 3(-1.5) + 2 = 2.25 - 4.5 + 2 = -0.25
    """
    # Define quadratic cost function: f(x) = x^2 + 3x + 2
    def quadratic_f(x: float) -> float:
        return x**2 + 3.0 * x + 2.0
    
    def analytical_df(x: float) -> float:
        return 2.0 * x + 3.0
    
    initial_x = 5.0
    learning_rate = 0.1
    
    # 1. Compare Analytical vs Numerical Derivative at initial_x = 5.0
    analytical_grad = analytical_df(initial_x)
    numerical_grad = numerical_derivative(quadratic_f, initial_x)
    
    # 2. Single step of Gradient Descent from initial_x = 5.0
    single_step_x = initial_x - learning_rate * numerical_grad
    single_step_cost = quadratic_f(single_step_x)
    
    # 3. Full Gradient Descent to convergence
    full_gd_results = gradient_descent_1d(
        quadratic_f, 
        initial_x=initial_x, 
        learning_rate=learning_rate, 
        num_iterations=100
    )
    
    return {
        "quadratic_function": "f(x) = x^2 + 3x + 2",
        "initial_x": initial_x,
        "initial_cost": quadratic_f(initial_x),
        "analytical_derivative_at_initial": analytical_grad,
        "numerical_derivative_at_initial": numerical_grad,
        "derivative_match": np.isclose(analytical_grad, numerical_grad),
        "single_step_x_next": single_step_x,
        "single_step_cost": single_step_cost,
        "final_optimum_x": full_gd_results["x_minimum"],
        "theoretical_optimum_x": -1.5,
        "final_optimum_cost": full_gd_results["minimum_cost"],
        "iterations_taken": full_gd_results["iterations_completed"]
    }


if __name__ == "__main__":
    print("--- Calculus Module Practice Task Output ---")
    res = run_calculus_practice_task()
    for k, v in res.items():
        print(f"  {k}: {v}")
