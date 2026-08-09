"""
===============================================================================
Master Script: main.py
Project: Mathematical Foundations Toolkit for AI (Phase 3 - Week 3)
Author: Saud Ahmed
Organization: OvacSol Pvt. Ltd.
Track: Mathematics Foundations (Linear Algebra, Calculus, Probability & Statistics)
Task Assigned By: Waheed Alam — AI Engineer, OvacSol Pvt. Ltd.
===============================================================================
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Import custom math toolkit modules
from vectors import run_vectors_practice_task
from matrices import run_matrices_practice_task
from linear_algebra import run_linear_algebra_practice_task
from calculus import run_calculus_practice_task, gradient_descent_1d
from probability import run_probability_practice_task, simulate_dice_rolls, gaussian_pdf, generate_gaussian_samples
from statistics import run_statistics_practice_task
from linear_regression import run_linear_regression_demo


def create_charts_directory() -> str:
    """Ensures the /charts directory exists for saving visualization output."""
    charts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "charts")
    os.makedirs(charts_dir, exist_ok=True)
    return charts_dir


def generate_linear_regression_chart(demo_res: dict, output_path: str):
    """Generates a 2-panel figure showing Linear Regression fit and loss curve."""
    X = demo_res["X_hours"]
    y = demo_res["y_marks"]
    model = demo_res["model"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    fig.suptitle("Phase 3 Week 3 Project — Linear Regression Built from Scratch", fontsize=14, fontweight='bold')

    # Panel 1: Data Scatter & Fitted Line
    ax1.scatter(X, y, color='#2b5c8f', s=50, alpha=0.8, edgecolors='k', label='Observed Data (Students)')
    X_line = np.linspace(X.min(), X.max(), 100)
    y_line = model.predict(X_line)
    
    line_label = f"Fitted Line: y = {model.w:.2f}x + {model.b:.2f}\n(R² = {demo_res['metrics']['R2_Score']:.4f})"
    ax1.plot(X_line, y_line, color='#e74c3c', linewidth=2.5, label=line_label)
    
    ax1.set_title("Study Hours vs. Exam Score Fit", fontweight='bold')
    ax1.set_xlabel("Weekly Study Hours (X)")
    ax1.set_ylabel("Exam Score % (y)")
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='upper left', frameon=True)

    # Panel 2: Gradient Descent Loss Convergence Curve
    epochs = np.arange(len(model.cost_history))
    ax2.plot(epochs, model.cost_history, color='#27ae60', linewidth=2.0)
    ax2.set_title("Gradient Descent MSE Cost Reduction", fontweight='bold')
    ax2.set_xlabel("Epoch / Iteration")
    ax2.set_ylabel("Mean Squared Error (MSE Loss)")
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f" Saved chart: {output_path}")


def generate_probability_chart(dice_res: dict, output_path: str):
    """Generates bar chart comparing experimental vs theoretical probabilities."""
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    
    sides = list(range(1, 7))
    exp_probs = [dice_res["experimental_probabilities"][s] for s in sides]
    theo_probs = [dice_res["theoretical_probabilities"][s] for s in sides]

    x = np.arange(len(sides))
    width = 0.35

    rects1 = ax.bar(x - width/2, exp_probs, width, label='Experimental (1000 Rolls)', color='#3498db', edgecolor='black')
    rects2 = ax.bar(x + width/2, theo_probs, width, label='Theoretical (1/6 ≈ 0.1667)', color='#e67e22', edgecolor='black', alpha=0.85)

    ax.axhline(1/6, color='red', linestyle='--', linewidth=1.5, label='Theoretical Limit (0.1667)')
    ax.set_title("Probability Module — 1,000 Die Rolls Experiment vs. Theory", fontsize=13, fontweight='bold')
    ax.set_xlabel("Die Outcome (Side)", fontweight='bold')
    ax.set_ylabel("Probability", fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"Side {s}" for s in sides])
    ax.set_ylim(0, 0.25)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend(loc='upper right')

    # Add value labels above bars
    for rect in rects1:
        height = rect.get_height()
        ax.annotate(f'{height:.3f}', xy=(rect.get_x() + rect.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f" Saved chart: {output_path}")


def generate_gradient_descent_chart(output_path: str):
    """Generates trajectory plot of 1D Gradient Descent on f(x) = x^2 + 3x + 2."""
    def quad_f(x): return x**2 + 3.0*x + 2.0
    gd_res = gradient_descent_1d(quad_f, initial_x=5.0, learning_rate=0.1, num_iterations=20)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    
    x_curve = np.linspace(-6.0, 6.0, 200)
    y_curve = quad_f(x_curve)
    
    ax.plot(x_curve, y_curve, color='#34495e', linewidth=2.0, label='Cost Function f(x) = x² + 3x + 2')
    
    # Plot steps
    x_hist = gd_res["x_history"]
    y_hist = gd_res["cost_history"]
    
    ax.plot(x_hist, y_hist, 'ro--', markersize=6, linewidth=1.5, label='Gradient Descent Path')
    ax.scatter(x_hist[0], y_hist[0], color='purple', s=100, zorder=5, label='Initial x = 5.0')
    ax.scatter(x_hist[-1], y_hist[-1], color='green', s=120, zorder=5, label=f'Min x = {x_hist[-1]:.2f}')

    ax.set_title("Calculus Module — Gradient Descent Trajectory Optimization", fontsize=13, fontweight='bold')
    ax.set_xlabel("Parameter x", fontweight='bold')
    ax.set_ylabel("Cost f(x)", fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f" Saved chart: {output_path}")


def generate_statistics_chart(stats_res: dict, output_path: str):
    """Generates distribution chart with Mean, Median, and Std Dev bands."""
    student_marks = np.array([
        85, 92, 78, 88, 90, 65, 72, 88, 95, 80,
        84, 88, 70, 76, 91, 88, 62, 85, 79, 93
    ], dtype=float)

    mean = stats_res["mean"]
    median = stats_res["median"]
    std_dev = stats_res["std_dev"]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    
    count, bins, patches = ax.hist(student_marks, bins=7, color='#8e44ad', edgecolor='black', alpha=0.7, label='Student Marks Distribution')
    
    ax.axvline(mean, color='red', linestyle='-', linewidth=2.0, label=f'Mean ({mean:.2f})')
    ax.axvline(median, color='orange', linestyle='--', linewidth=2.0, label=f'Median ({median:.2f})')
    ax.axvspan(mean - std_dev, mean + std_dev, color='yellow', alpha=0.2, label=f'±1 Std Dev Band ({std_dev:.2f})')

    ax.set_title("Statistics Module — Student Marks Distribution & Spread", fontsize=13, fontweight='bold')
    ax.set_xlabel("Exam Score (%)", fontweight='bold')
    ax.set_ylabel("Number of Students", fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f" Saved chart: {output_path}")


def main():
    print("=" * 75)
    print("      OVACSOL PVT. LTD. - AI INTERNSHIP TRAINING PROGRAM")
    print("      PHASE 3 - WEEK 3: MATHEMATICS FOUNDATIONS TOOLKIT FOR AI")
    print("      Author: Saud Ahmed | Instructor: Waheed Alam")
    print("=" * 75)

    charts_dir = create_charts_directory()

    # 1. Vectors Module Execution
    print("\n[1/7] Executing Vectors Module...")
    vec_res = run_vectors_practice_task()
    print(f"  [OK] Vector Sum: {vec_res['vector_sum']}")
    print(f"  [OK] Dot Product: {vec_res['dot_product']:.2f}")
    print(f"  [OK] Student 1 Magnitude: {vec_res['student1_magnitude']:.2f}")

    # 2. Matrices Module Execution
    print("\n[2/7] Executing Matrices Module...")
    mat_res = run_matrices_practice_task()
    print(f"  [OK] 3x3 Determinant: {mat_res['determinant']:.2f}")
    print(f"  [OK] Identity Multiplication Unchanged: {mat_res['is_unchanged_by_identity']}")
    print(f"  [OK] Inverse Matrix Verification: {mat_res['is_inverse_valid']}")

    # 3. Linear Algebra Module Execution
    print("\n[3/7] Executing Linear Algebra System Solver...")
    la_res = run_linear_algebra_practice_task()
    print(f"  [OK] System Equation: {la_res['system_equations']}")
    print(f"  [OK] Solution [x, y, z]: {la_res['solution_x_y_z']}")
    print(f"  [OK] Eigenvalues: {la_res['eigenvalues']}")

    # 4. Calculus Module Execution
    print("\n[4/7] Executing Calculus & Gradient Descent Module...")
    calc_res = run_calculus_practice_task()
    print(f"  [OK] Derivative f'(5) Analytical: {calc_res['analytical_derivative_at_initial']} | Numerical: {calc_res['numerical_derivative_at_initial']:.4f}")
    print(f"  [OK] Gradient Descent Minimum x: {calc_res['final_optimum_x']:.4f} (Theoretical: -1.50)")

    # 5. Probability Module Execution
    print("\n[5/7] Executing Probability Simulation Module...")
    prob_res = run_probability_practice_task()
    dice = prob_res["dice_simulation"]
    print(f"  [OK] Dice Rolls Simulated: {dice['num_rolls']}")
    print(f"  [OK] Mean Experimental Error vs Theory: {dice['mean_error']:.4f}")

    # 6. Statistics Module Execution
    print("\n[6/7] Executing Statistics Module...")
    stats_res = run_statistics_practice_task()
    print(f"  [OK] Mean: {stats_res['mean']:.2f} | Median: {stats_res['median']:.2f} | Mode: {stats_res['mode']}")
    print(f"  [OK] Variance: {stats_res['variance']:.2f} | Std Dev: {stats_res['std_dev']:.2f}")

    # 7. Linear Regression Project Execution
    print("\n[7/7] Executing Linear Regression Model from Scratch...")
    lr_res = run_linear_regression_demo()
    print(f"  [OK] Trained Equation: y = {lr_res['trained_weight']:.4f} * x + {lr_res['trained_bias']:.4f}")
    print(f"  [OK] Model Evaluation Metrics: MSE={lr_res['metrics']['MSE']:.4f}, R²={lr_res['metrics']['R2_Score']:.4f}")

    # 8. Generating Charts
    print("\nGenerating Project Visual Charts in /charts folder...")
    generate_linear_regression_chart(lr_res, os.path.join(charts_dir, "regression_plot.png"))
    generate_probability_chart(dice, os.path.join(charts_dir, "probability_plot.png"))
    generate_gradient_descent_chart(os.path.join(charts_dir, "gradient_descent_plot.png"))
    generate_statistics_chart(stats_res, os.path.join(charts_dir, "statistics_plot.png"))

    print("\n" + "=" * 75)
    print("  ALL MATHEMATICAL TOOLKIT MODULES EXECUTED AND VERIFIED SUCCESSFULLY!")
    print("=" * 75)


if __name__ == "__main__":
    main()
