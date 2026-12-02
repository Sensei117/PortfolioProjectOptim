import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
import scipy.optimize as sp
import pandas as pd
import yfinance as yf
import time

### Question 1)

def question_1():

    # Adapted from the CVXPY documentation

    # Problem data.
    m = 30
    n = 20
    np.random.seed(1)
    A = np.random.randn(m, n)
    b = np.random.randn(m)

    # Construct the problem.
    x = cp.Variable(n)
    objective = cp.Minimize(0.5*cp.sum_squares(A @ x - b))
    constraints = [0 <= x, x <= 1]
    prob = cp.Problem(objective, constraints)

    # The optimal objective is returned by prob.solve().
    result = prob.solve()
    # The optimal value for x is stored in x.value.
    print("\nQuestion 1\n")
    print(x.value)
    # The optimal Lagrange multiplier for a constraint
    # is stored in constraint.dual_value.
    print(constraints[0].dual_value)
    print(prob.status, result)   #return the value of f(x*) : 9.9156


### Question 2)

def question_2():


    print("\nQuestion 2\n")

    n_list = np.arange(20, 201, 10)          # 20, 30, ..., 200
    m_list = (1.5 * n_list).astype(int)      # 30, 45, ..., 300
    n_rep = 5                                # repetitions per size (median)
    temps = []

    for n, m in zip(n_list, m_list):
        np.random.seed(1)
        A = np.random.randn(m, n)
        b = np.random.randn(m)
        x = cp.Variable(n)
        objective = cp.Minimize(0.5 * cp.sum_squares(A @ x - b))
        constraints = [0 <= x, x <= 1]
        prob = cp.Problem(objective, constraints)

        t_rep = []
        for _ in range(n_rep): #take the median of the time value on n_rep iterations
            t0 = time.perf_counter()
            prob.solve(solver=cp.CLARABEL)
            t_rep.append(time.perf_counter() - t0)
        temps.append(np.median(t_rep))
        print(f'n = {n:3d}, m = {m:3d}, time = {1e3 * temps[-1]:7.2f} ms, f* = {prob.value:.4f}')

    temps = np.array(temps)

    # Linear regression in log-log scale: time ~ C * n^p
    big = n_list >= 0       # small sizes are dominated by the fixed overhead of CVXPY
    p, logC = np.polyfit(np.log(n_list[big]), np.log(temps[big]), 1)
    print(f'\nEmpirical growth: time ~ n^{p:.2f}')

    # Figure
    plt.figure(figsize=(6.3, 3.5))
    plt.loglog(n_list, 1e3 * temps, 'o', label='CVXPY (Clarabel), median of 5 runs')
    plt.loglog(n_list, 1e3 * np.exp(logC) * n_list**p, '--', label=fr'Fit $\propto n^{{{p:.2f}}}$')
    plt.xlabel(r'$n$ (with $m = 1.5\,n$)')
    plt.ylabel('Computational time [ms]')
    plt.grid(which='both', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig('q2_time.pdf')
    plt.show()


question_2()