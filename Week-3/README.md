# 📐 Phase 3 — Week 3: Mathematics Foundations Toolkit for AI
### OvacSol Pvt. Ltd. AI Internship Training Program

**Intern Name:** Saud Ahmed  
**Intern Batch:** Phase 3 — Week 3  
**Track:** Mathematics Foundations (Linear Algebra, Calculus, Probability & Statistics)  
**Task Assigned By:** Waheed Alam — AI Engineer, OvacSol Pvt. Ltd.  
**Organization:** OvacSol Pvt. Ltd.  
**Submission Date:** August 09, 2026  

---

## 📌 Executive Summary

This project implements a complete **Mathematical Foundations Toolkit for AI** from first principles using Python and NumPy (without using high-level machine learning libraries like `scikit-learn`). It consolidates six core mathematical topics essential for Artificial Intelligence and Machine Learning:

1. **Vectors**: Feature representations, vector arithmetic, dot products, magnitudes (L2 norm), unit vector normalization, and cosine similarity.
2. **Matrices**: Matrix algebra (addition, subtraction, multiplication), transpositions, square identity matrices, determinant computations, and matrix inversion.
3. **Linear Algebra**: Systems of linear equations solver ($A x = b$), invertibility checking via determinants, and eigenvalue/eigenvector spectral decomposition.
4. **Basic Calculus**: Finite-difference numerical derivatives, multivariable gradients, and generic Gradient Descent optimization algorithms.
5. **Probability**: Random experiment simulations (1,000 die rolls, coin flips), experimental vs. theoretical probability comparison, Bayes' Theorem posterior inference, and Gaussian/Normal distribution PDF modeling.
6. **Statistics**: Descriptive statistics (mean, median, mode, range, variance, standard deviation) and Pearson correlation coefficient derived from first principles.
7. **Linear Regression Engine**: End-to-end Simple Linear Regression model built from first principles, combining calculus numerical gradients and vector operations to fit data via Gradient Descent.

---

## 📁 Repository & File Structure

```text
d:\Saud Internship\Week 3 - Mathematics Toolkit\
├── requirements.txt           # Package dependencies (numpy, matplotlib, scipy)
├── vectors.py                 # Vector operations & cosine similarity
├── matrices.py                # Matrix arithmetic, determinant, inverse, transpose
├── linear_algebra.py          # Ax = b solver, invertibility check, eigenvalues
├── calculus.py                # Finite-difference derivatives, numerical gradients, gradient descent
├── probability.py             # Dice/coin simulations, Bayes' theorem, Gaussian PDF
├── statistics.py              # Central tendency, spread, variance, standard deviation, correlation
├── linear_regression.py       # Linear regression built from scratch using gradient descent
├── main.py                    # Master demonstrator script and chart generator
└── charts/                    # Output visual charts (.png)
    ├── regression_plot.png
    ├── probability_plot.png
    ├── gradient_descent_plot.png
    └── statistics_plot.png
```

---

## 🛠️ Topic Mapping & Mathematical Application Write-up

### 1. Vectors (`vectors.py`)
- **Mathematical Concepts Used**: Vector addition $u + v$, scalar multiplication $c \cdot v$, inner product $u \cdot v = \sum u_i v_i$, L2 norm $\|v\| = \sqrt{v \cdot v}$, unit vector $\hat{v} = v / \|v\|$, and cosine similarity $\cos(\theta) = \frac{u \cdot v}{\|u\| \|v\|}$.
- **Application in AI**: In machine learning, every data sample (e.g., student marks, attendance) is represented as a high-dimensional feature vector. Dot products and cosine similarity are the mathematical foundation of modern recommendation systems, word embeddings (Word2Vec), and LLM vector database retrievals.

### 2. Matrices (`matrices.py`)
- **Mathematical Concepts Used**: 2D array representation $A \in \mathbb{R}^{m \times n}$, matrix addition/subtraction, dot product multiplication $C_{i,j} = \sum_{k} A_{i,k} B_{k,j}$, transposition $(A^T)_{i,j} = A_{j,i}$, Laplace expansion for determinants $\det(A)$, and adjugate matrix inversion $A^{-1} = \frac{1}{\det(A)} \text{adj}(A)$.
- **Application in AI**: Neural networks organize weights as matrices ($W$). Matrix multiplication represents forward pass linear transformations ($Z = XW + b$) across batches of data.

### 3. Linear Algebra (`linear_algebra.py`)
- **Mathematical Concepts Used**: Solving system of linear equations $Ax = b$ via $x = A^{-1} b$, checking matrix singularity ($\det(A) = 0$), and spectral decomposition $A v = \lambda v$ (eigenvalues $\lambda$ and eigenvectors $v$).
- **Application in AI**: Eigenvalues and eigenvectors identify principal axes of maximum variance in datasets, providing the mathematical backbone for Principal Component Analysis (PCA) and spectral graph neural networks.

### 4. Basic Calculus & Optimization (`calculus.py`)
- **Mathematical Concepts Used**: First-order numerical derivatives via central finite difference $f'(x) \approx \frac{f(x+h) - f(x-h)}{2h}$, multivariable gradient vector $\nabla f(x)$, and parameter update rule $x^{(t+1)} = x^{(t)} - \alpha \nabla f(x^{(t)})$.
- **Application in AI**: Optimization via Gradient Descent (and Backpropagation) is how all neural networks update weights to minimize loss functions during training.

### 5. Probability (`probability.py`)
- **Mathematical Concepts Used**: Sample space, experimental vs. theoretical probability limits ($N \to \infty$), Bayes' Theorem $P(A|B) = \frac{P(B|A) P(A)}{P(B)}$, and Gaussian / Normal Distribution Probability Density Function $f(x) = \frac{1}{\sigma \sqrt{2\pi}} e^{-\frac{1}{2}\left(\frac{x-\mu}{\sigma}\right)^2}$.
- **Application in AI**: Probability quantifies model uncertainty. Naive Bayes classifiers and Gaussian Mixture Models (GMM) rely directly on Bayes' theorem and Gaussian densities.

### 6. Statistics (`statistics.py`)
- **Mathematical Concepts Used**: Mean $\mu = \frac{1}{N}\sum x_i$, median, mode, sample variance $s^2 = \frac{1}{N-1}\sum (x_i - \bar{x})^2$, standard deviation $s = \sqrt{s^2}$, and Pearson correlation $r = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}}$.
- **Application in AI**: Statistics allows exploratory data analysis (EDA), standardization/z-score normalization ($z = \frac{x-\mu}{\sigma}$), and evaluating model correlation.

### 7. Linear Regression from Scratch (`linear_regression.py`)
- **Mathematical Concepts Used**: Hypothesis model $\hat{y} = w x + b$, Mean Squared Error (MSE) loss $J(w,b) = \frac{1}{2N}\sum (\hat{y}_i - y_i)^2$, analytical gradients $\frac{\partial J}{\partial w} = \frac{1}{N}\sum (\hat{y}_i - y_i) x_i$, $\frac{\partial J}{\partial b} = \frac{1}{N}\sum (\hat{y}_i - y_i)$, and evaluation metric $R^2 = 1 - \frac{SS_{res}}{SS_{tot}}$.
- **Application in AI**: Combines all foundational math topics into a working predictive machine learning model trained via numerical optimization.

---

## 🚀 Installation & Execution Guide

### Prerequisites
- Python 3.8+
- Virtual Environment (recommended)

### Step 1: Clone / Navigate to Directory
```powershell
cd "d:\Saud Internship\Week 3 - Mathematics Toolkit"
```

### Step 2: Set Up Environment & Install Dependencies
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 3: Run Master Script
Execute the master script to run all unit tests, practice tasks, and generate visualization plots in the `/charts` directory:
```powershell
python main.py
```

---

## 📊 Evaluation Rubric Checklist

| Criteria | Weight | Status | Implementation Details |
|:---|:---:|:---:|:---|
| **Vector & Matrix Operations** | 20% |  Completed | `vectors.py` & `matrices.py` (First-principles implementation) |
| **Linear Algebra & Equation Solver** | 15% |  Completed | `linear_algebra.py` ($Ax = b$ solver, determinant, $A^{-1}$, eigenvalues) |
| **Calculus & Gradient Descent** | 20% |  Completed | `calculus.py` (Finite difference derivative & gradient descent optimizer) |
| **Probability Simulation & Bayes** | 10% |  Completed | `probability.py` (1,000 die rolls simulation, Bayes theorem, Gaussian PDF) |
| **Statistics & Standard Deviation** | 10% |  Completed | `statistics.py` (Mean, median, mode, variance, std dev, correlation) |
| **Linear Regression from Scratch** | 15% |  Completed | `linear_regression.py` ($y = wx + b$ model trained via gradient descent) |
| **Code Readability & README Quality** | 10% |  Completed | Type annotations, docstrings, modular code structure |
| **Bonus Features** | +10% |  Completed | Cosine similarity, Bayes diagnostic engine, eigensystem verification, 4 publication-quality PNG charts |

---

*Project built for OvacSol Pvt. Ltd. AI Internship Training Program.*
