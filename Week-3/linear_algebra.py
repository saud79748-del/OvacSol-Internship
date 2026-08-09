"""
===============================================================================
Module: linear_algebra.py
Topic: Linear Systems (Ax = b), Determinants, Inverses, Eigenvalues (Phase 3 - Week 3)
Author: Saud Ahmed
Organization: OvacSol Pvt. Ltd.
Description:
    Provides linear algebra utilities for solving linear systems Ax = b,
    analyzing matrix invertibility via determinants, computing matrix inverses,
    and calculating eigenvalues/eigenvectors for geometric AI transformations.
===============================================================================
"""

import numpy as np
from typing import Tuple, Dict, Any
from matrices import matrix_determinant, matrix_inverse, matrix_multiply


def solve_linear_system(A: np.ndarray, b: np.ndarray, method: str = "auto") -> Dict[str, Any]:
    """
    Solves a system of linear equations A * x = b.
    
    Parameters:
        A (np.ndarray): Coefficient matrix (n x n).
        b (np.ndarray): Vector of constants (n,) or (n, 1).
        method (str): "inverse" (custom inverse x = A^(-1)b), "numpy" (np.linalg.solve), or "auto" (both).
        
    Returns:
        dict: Containing solution vector x, determinant, invertibility status, and verification residual.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).flatten()
    
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Coefficient matrix A must be a square 2D matrix.")
    if A.shape[0] != len(b):
        raise ValueError(f"Dimension mismatch between A {A.shape} and b {b.shape}")
        
    det_A = matrix_determinant(A)
    is_invertible = not np.isclose(det_A, 0.0)
    
    if not is_invertible:
        raise ValueError(f"System has no unique solution because det(A) = {det_A:.6f} (Matrix is singular).")
        
    # Method 1: First-principles Inverse Method x = A^(-1) * b
    A_inv = matrix_inverse(A)
    x_custom = matrix_multiply(A_inv, b.reshape(-1, 1)).flatten()
    
    # Method 2: Standard NumPy Linalg Solver
    x_numpy = np.linalg.solve(A, b)
    
    # Verification Residual ||Ax - b||
    residual = np.linalg.norm(matrix_multiply(A, x_custom.reshape(-1, 1)).flatten() - b)
    
    return {
        "A": A,
        "b": b,
        "determinant": det_A,
        "is_invertible": is_invertible,
        "A_inverse": A_inv,
        "solution_custom": x_custom,
        "solution_numpy": x_numpy,
        "solutions_match": np.allclose(x_custom, x_numpy),
        "residual_norm": residual
    }


def compute_eigensystem(A: np.ndarray) -> Dict[str, Any]:
    """
    Computes eigenvalues and eigenvectors of a square matrix A:
    A * v = lambda * v.
    
    Parameters:
        A (np.ndarray): Square matrix (n x n).
        
    Returns:
        dict: Eigenvalues (lambda), Eigenvectors (v), and reconstruction check.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Matrix must be square to compute eigenvalues/eigenvectors.")
        
    eigenvalues, eigenvectors = np.linalg.eig(A)
    
    # Verification: Check A * v_i == lambda_i * v_i for each eigenvector
    verifications = []
    for i in range(len(eigenvalues)):
        val = eigenvalues[i]
        vec = eigenvectors[:, i]
        lhs = matrix_multiply(A, vec.reshape(-1, 1)).flatten()
        rhs = val * vec
        verifications.append(np.allclose(lhs, rhs))
        
    return {
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "all_valid": all(verifications)
    }


def run_linear_algebra_practice_task() -> Dict[str, Any]:
    """
    Executes Day 3 Practice Task from Phase 3 curriculum:
    Using NumPy's linalg module and matrix operations, represent a small system 
    of linear equations as a matrix equation, compute the determinant, 
    find the inverse (if it exists), and solve for unknown variables using np.linalg.solve().
    
    System of equations:
        2x + 3y + z = 13
        1x - 1y + 2z = 3
        3x + 2y - 1z = 8
    """
    A = np.array([
        [2.0,  3.0,  1.0],
        [1.0, -1.0,  2.0],
        [3.0,  2.0, -1.0]
    ])
    
    b = np.array([13.0, 3.0, 8.0])
    
    # Solve system
    solve_res = solve_linear_system(A, b)
    
    # Eigenvalues / Eigenvectors conceptual demonstration
    eigen_res = compute_eigensystem(A)
    
    return {
        "system_equations": "2x + 3y + z = 13; x - y + 2z = 3; 3x + 2y - z = 8",
        "coefficient_matrix_A": A,
        "constant_vector_b": b,
        "determinant_A": solve_res["determinant"],
        "inverse_A": solve_res["A_inverse"],
        "solution_x_y_z": solve_res["solution_custom"],
        "numpy_solution_match": solve_res["solutions_match"],
        "eigenvalues": eigen_res["eigenvalues"],
        "eigenvectors": eigen_res["eigenvectors"]
    }


if __name__ == "__main__":
    print("--- Linear Algebra Module Practice Task Output ---")
    res = run_linear_algebra_practice_task()
    for k, v in res.items():
        print(f"\n{k}:\n{v}")
