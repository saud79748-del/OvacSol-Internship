"""
===============================================================================
Module: vectors.py
Topic: Vector Operations & Geometric Properties (Phase 3 - Week 3)
Author: Saud Ahmed
Organization: OvacSol Pvt. Ltd.
Description:
    Provides mathematical functions built from first principles (using NumPy 
    for array support only) for core vector operations: addition, subtraction, 
    scalar multiplication, dot product, magnitude (L2 norm), unit vector 
    normalization, and cosine similarity.
===============================================================================
"""

import numpy as np
from typing import Tuple, Union


def vector_add(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Computes element-wise vector addition: u + v.
    
    Parameters:
        u (np.ndarray): First input vector.
        v (np.ndarray): Second input vector.
        
    Returns:
        np.ndarray: Vector sum u + v.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    if u.shape != v.shape:
        raise ValueError(f"Vector shape mismatch: {u.shape} vs {v.shape}")
    
    # First-principles element-wise addition
    result = np.zeros_like(u)
    for i in range(len(u)):
        result[i] = u[i] + v[i]
    return result


def vector_subtract(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Computes element-wise vector subtraction: u - v.
    
    Parameters:
        u (np.ndarray): First input vector.
        v (np.ndarray): Second input vector.
        
    Returns:
        np.ndarray: Vector difference u - v.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    if u.shape != v.shape:
        raise ValueError(f"Vector shape mismatch: {u.shape} vs {v.shape}")
    
    result = np.zeros_like(u)
    for i in range(len(u)):
        result[i] = u[i] - v[i]
    return result


def scalar_multiply(c: float, v: np.ndarray) -> np.ndarray:
    """
    Computes scalar multiplication: c * v.
    
    Parameters:
        c (float): Scalar multiplier.
        v (np.ndarray): Input vector.
        
    Returns:
        np.ndarray: Scaled vector.
    """
    v = np.asarray(v, dtype=float)
    result = np.zeros_like(v)
    for i in range(len(v)):
        result[i] = c * v[i]
    return result


def dot_product(u: np.ndarray, v: np.ndarray) -> float:
    """
    Computes inner product (dot product) of two vectors: u · v = sum(u_i * v_i).
    
    Parameters:
        u (np.ndarray): First input vector.
        v (np.ndarray): Second input vector.
        
    Returns:
        float: Scalar dot product value.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    if u.shape != v.shape:
        raise ValueError(f"Vector shape mismatch: {u.shape} vs {v.shape}")
    
    total = 0.0
    for i in range(len(u)):
        total += u[i] * v[i]
    return total


def vector_magnitude(v: np.ndarray) -> float:
    """
    Computes magnitude (L2 Norm / Euclidean Length) of a vector: ||v|| = sqrt(v · v).
    
    Parameters:
        v (np.ndarray): Input vector.
        
    Returns:
        float: Magnitude of vector.
    """
    v = np.asarray(v, dtype=float)
    return np.sqrt(dot_product(v, v))


def unit_vector(v: np.ndarray) -> np.ndarray:
    """
    Computes unit vector in direction of v: u_v = v / ||v||.
    
    Parameters:
        v (np.ndarray): Input vector.
        
    Returns:
        np.ndarray: Normalized unit vector.
    """
    v = np.asarray(v, dtype=float)
    mag = vector_magnitude(v)
    if mag == 0:
        raise ValueError("Cannot normalize zero vector.")
    return scalar_multiply(1.0 / mag, v)


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """
    Computes cosine similarity between two vectors: cos(theta) = (u · v) / (||u|| * ||v||).
    
    Parameters:
        u (np.ndarray): First vector.
        v (np.ndarray): Second vector.
        
    Returns:
        float: Cosine similarity in range [-1.0, 1.0].
    """
    mag_u = vector_magnitude(u)
    mag_v = vector_magnitude(v)
    if mag_u == 0 or mag_v == 0:
        raise ValueError("Cannot compute cosine similarity with zero vector.")
    return dot_product(u, v) / (mag_u * mag_v)


def angle_between(u: np.ndarray, v: np.ndarray, in_degrees: bool = True) -> float:
    """
    Computes angle theta between two vectors.
    
    Parameters:
        u (np.ndarray): First vector.
        v (np.ndarray): Second vector.
        in_degrees (bool): Returns angle in degrees if True, radians if False.
        
    Returns:
        float: Angle in requested units.
    """
    cos_sim = cosine_similarity(u, v)
    # Clip cos_sim to avoid floating point precision overflow outside [-1.0, 1.0]
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    rad = np.arccos(cos_sim)
    return np.degrees(rad) if in_degrees else rad


def run_vectors_practice_task() -> dict:
    """
    Executes the Day 1 Practice Task from Phase 3 curriculum:
    Using NumPy, create two vectors representing feature values of two students 
    (e.g., [marks, attendance]). Compute their sum, difference, dot product, 
    and each vector's magnitude.
    
    Returns:
        dict: Results dictionary containing computed metrics.
    """
    student1 = np.array([88.5, 95.0])  # [Marks %, Attendance %]
    student2 = np.array([76.0, 85.0])

    v_sum = vector_add(student1, student2)
    v_diff = vector_subtract(student1, student2)
    v_dot = dot_product(student1, student2)
    mag1 = vector_magnitude(student1)
    mag2 = vector_magnitude(student2)
    cos_sim = cosine_similarity(student1, student2)
    angle_deg = angle_between(student1, student2)

    results = {
        "student1_features": student1,
        "student2_features": student2,
        "vector_sum": v_sum,
        "vector_difference": v_diff,
        "dot_product": v_dot,
        "student1_magnitude": mag1,
        "student2_magnitude": mag2,
        "cosine_similarity": cos_sim,
        "angle_degrees": angle_deg
    }
    return results


if __name__ == "__main__":
    print("--- Vectors Module Practice Task Output ---")
    res = run_vectors_practice_task()
    for k, v in res.items():
        print(f"  {k}: {v}")
