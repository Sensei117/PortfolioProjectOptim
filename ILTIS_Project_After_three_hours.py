import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
import scipy.optimize as sp
import pandas as pd
import yfinance as yf
import time

### Question 1)

# via la doc de CVXPY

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
print(prob.status, result)   #renvoi la valeur de f(x*) : 9.9156


### Question 2)

print("\nQuestion 2\n")

n_list = np.arange(20, 201, 10)
m_list = np.arange(30, 301, 10)
temps = []

for n,m in zip(n_list, m_list):
    A = np.random.randn(m, n)
    b = np.random.randn(m)
    x = cp.Variable(n)
    objective = cp.Minimize(0.5*cp.sum_squares(A @ x - b))
    prob = cp.Problem(objective, constraints)
    result = prob.solve()


    t0 = time.perf_counter()
    temps.append(time.perf_counter() - t0)
print(temps)



