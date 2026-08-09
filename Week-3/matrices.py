"""
===============================================================================
Module: matrices.py
Topic: Matrix Operations, Transpose, Determinant, and Inverses (Phase 3 - Week 3)
Author: Saud Ahmed
Organization: OvacSol Pvt. Ltd.
Description:
    Provides mathematical functions built from first principles for matrix 
    manipulation: addition, subtraction, scalar multiplication, matrix multiplication,
    transpose, identity/zero matrix generation, determinant, and matrix inverse.
===============================================================================
"""

import numpy as np
from typing import Tuple


def zero_matrix(rows: int, cols: int) -> np.ndarray:
    """Creates a zero matrix of shape (rows, cols)."""
    return np.zeros((rows, cols), dtype=float)


def identity_matrix(n: int) -> np.ndarray:
    """
    Creates an n x n Identity matrix from first principles.
    
    Parameters:
        n (int): Matrix dimension.
        
    Returns:
        np.ndarray: Identity matrix I_n.
    """
    I = np.zeros((n, n), dtype=float)
    for i in range(n):
        I[i, i] = 1.0
    return I


def matrix_add(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Computes matrix addition: A + B from first principles.
    
    Parameters:
        A (np.ndarray): First matrix (m x n).
        B (np.ndarray): Second matrix (m x n).
        
    Returns:
        np.ndarray: Sum matrix A + B.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.shape != B.shape:
        raise ValueError(f"Matrix shape mismatch for addition: {A.shape} vs {B.shape}")
    
    rows, cols = A.shape
    C = np.zeros((rows, cols), dtype=float)
    for i in range(rows):
        for j in range(cols):
            C[i, j] = A[i, j] + B[i, j]
    return C


def matrix_subtract(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Computes matrix subtraction: A - B from first principles.
    
    Parameters:
        A (np.ndarray): First matrix.
        B (np.ndarray): Second matrix.
        
    Returns:
        np.ndarray: Difference matrix A - B.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.shape != B.shape:
        raise ValueError(f"Matrix shape mismatch for subtraction: {A.shape} vs {B.shape}")
    
    rows, cols = A.shape
    C = np.zeros((rows, cols), dtype=float)
    for i in range(rows):
        for j in range(cols):
            C[i, j] = A[i, j] - B[i, j]
    return C


def matrix_scalar_multiply(c: float, A: np.ndarray) -> np.ndarray:
    """
    Computes matrix scalar multiplication: c * A.
    
    Parameters:
        c (float): Scalar.
        A (np.ndarray): Matrix.
        
    Returns:
        np.ndarray: Scaled matrix.
    """
    A = np.asarray(A, dtype=float)
    rows, cols = A.shape
    C = np.zeros((rows, cols), dtype=float)
    for i in range(rows):
        for j in range(cols):
            C[i, j] = c * A[i, j]
    return C


def matrix_transpose(A: np.ndarray) -> np.ndarray:
    """
    Computes matrix transpose A^T where (A^T)_{i,j} = A_{j,i}.
    
    Parameters:
        A (np.ndarray): Matrix (m x n).
        
    Returns:
        np.ndarray: Transposed matrix (n x m).
    """
    A = np.asarray(A, dtype=float)
    rows, cols = A.shape
    A_T = np.zeros((cols, rows), dtype=float)
    for i in range(rows):
        for j in range(cols):
            A_T[j, i] = A[i, j]
    return A_T


def matrix_multiply(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Computes matrix multiplication C = A @ B (m x n * n x p -> m x p) from first principles.
    
    Parameters:
        A (np.ndarray): Left matrix (m x n).
        B (np.ndarray): Right matrix (n x p).
        
    Returns:
        np.ndarray: Matrix product C (m x p).
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    
    if A.ndim == 1:
        A = A.reshape(1, -1)
    if B.ndim == 1:
        B = B.reshape(-1, 1)

    m, n1 = A.shape
    n2, p = B.shape
    
    if n1 != n2:
        raise ValueError(f"Incompatible dimensions for matrix multiplication: {A.shape} and {B.shape}")
    
    C = np.zeros((m, p), dtype=float)
    for i in range(m):
        for j in range(p):
            sum_val = 0.0
            for k in range(n1):
                sum_val += A[i, k] * B[k, j]
            C[i, j] = sum_val
    return C


def get_submatrix(A: np.ndarray, i: int, j: int) -> np.ndarray:
    """Utility to get submatrix of A by removing row i and column j."""
    return np.delete(np.delete(A, i, axis=0), j, axis=1)


def matrix_determinant(A: np.ndarray) -> float:
    """
    Computes the determinant det(A) of a square matrix A recursively using Laplace expansion.
    
    Parameters:
        A (np.ndarray): Square matrix (n x n).
        
    Returns:
        float: Determinant of matrix A.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Determinant can only be computed for square 2D matrices.")
    
    n = A.shape[0]
    
    # Base Case 1: 1x1 matrix
    if n == 1:
        return float(A[0, 0])
    
    # Base Case 2: 2x2 matrix
    if n == 2:
        return float(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])
    
    # Base Case 3: 3x3 matrix shortcut for efficiency
    if n == 3:
        return float(
            A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1]) -
            A[0, 1] * (A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0]) +
            A[0, 2] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0])
        )
    
    # General recursive Laplace expansion along first row
    det = 0.0
    for j in range(n):
        sub_A = get_submatrix(A, 0, j)
        cofactor = ((-1) ** j) * matrix_determinant(sub_A)
        det += A[0, j] * cofactor
    return det


def matrix_inverse(A: np.ndarray) -> np.ndarray:
    """
    Computes the inverse A^(-1) of a square matrix A using the Adjugate Matrix method:
    A^(-1) = (1 / det(A)) * adj(A).
    
    Parameters:
        A (np.ndarray): Square matrix (n x n).
        
    Returns:
        np.ndarray: Inverse matrix A^(-1).
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Inverse can only be computed for square matrices.")
    
    n = A.shape[0]
    det_A = matrix_determinant(A)
    
    if np.isclose(det_A, 0.0):
        raise ValueError("Matrix is singular (determinant is 0) and cannot be inverted.")
    
    if n == 1:
        return np.array([[1.0 / A[0, 0]]])
    
    if n == 2:
        # Direct 2x2 inverse formula
        inv = np.array([
            [ A[1, 1], -A[0, 1]],
            [-A[1, 0],  A[0, 0]]
        ]) / det_A
        return inv
    
    # Build Cofactor Matrix
    cofactors = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            sub_A = get_submatrix(A, i, j)
            cofactors[i, j] = ((-1) ** (i + j)) * matrix_determinant(sub_A)
            
    # Adjugate matrix is transpose of cofactor matrix
    adjugate = matrix_transpose(cofactors)
    return adjugate / det_A


def run_matrices_practice_task() -> dict:
    """
    Executes Day 2 Practice Task from Phase 3 curriculum:
    Create a 3x3 matrix representing marks of 3 students in 3 subjects. 
    Compute its transpose, multiply it by another compatible matrix, 
    and verify multiplying by the identity matrix leaves it unchanged.
    """
    # 3 students x 3 subjects [Math, Physics, Computer]
    marks_matrix = np.array([
        [85.0, 90.0, 92.0],  # Student 1
        [78.0, 82.0, 88.0],  # Student 2
        [92.0, 88.0, 95.0]   # Student 3
    ])
    
    # Compute Transpose
    transpose_marks = matrix_transpose(marks_matrix)
    
    # Compatible matrix (e.g. subject weightings for 3 subjects across 2 exams)
    weights_matrix = np.array([
        [0.4, 0.6],
        [0.5, 0.5],
        [0.3, 0.7]
    ])
    
    # Matrix Multiplication
    weighted_scores = matrix_multiply(marks_matrix, weights_matrix)
    
    # Multiply by Identity matrix I_3
    I3 = identity_matrix(3)
    identity_check = matrix_multiply(marks_matrix, I3)
    is_identical = np.allclose(marks_matrix, identity_check)
    
    # Determinant and Inverse check
    det_val = matrix_determinant(marks_matrix)
    inv_matrix = matrix_inverse(marks_matrix)
    identity_verify = matrix_multiply(marks_matrix, inv_matrix)
    is_inverse_valid = np.allclose(identity_verify, I3)
    
    return {
        "original_marks_matrix": marks_matrix,
        "transpose_matrix": transpose_marks,
        "weighted_scores_product": weighted_scores,
        "identity_multiplication_check": identity_check,
        "is_unchanged_by_identity": is_identical,
        "determinant": det_val,
        "inverse_matrix": inv_matrix,
        "is_inverse_valid": is_inverse_valid
    }


if __name__ == "__main__":
    print("--- Matrices Module Practice Task Output ---")
    res = run_matrices_practice_task()
    for k, v in res.items():
        print(f"\n{k}:\n{v}")
