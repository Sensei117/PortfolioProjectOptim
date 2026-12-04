import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
import scipy.optimize as sp
import pandas as pd
import yfinance as yf
import time
from Supporting_functions import *


### Each question is implemented in a function named question_i()
### To see the results of a question, call question_i() at the bottom of the file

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
        #print(f'n = {n:3d}, m = {m:3d}, time = {1e3 * temps[-1]:7.2f} ms, f* = {prob.value:.4f}')

    temps = np.array(temps)

    # Solution found for the last (largest) size of the loop: n = 200, m = 300
    x_opt = np.clip(x.value, 0, 1)            # remove round-off values such as -1e-10
    print(f'\nSolution for n = {n}, m = {m}: status = {prob.status}, f(x*) = {prob.value:.4f}')
    print(f'components at 0: {np.sum(x_opt < 1e-6)}, at 1: {np.sum(x_opt > 1 - 1e-6)}, '
          f'interior: {np.sum((x_opt > 1e-6) & (x_opt < 1 - 1e-6))}')
    print('x* =', np.round(x_opt, 4))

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



### Question 3)

def question_3():

    print("\nQuestion 3\n")


    n_list = np.arange(20, 201, 10)          # same sizes as in Q2
    m_list = (1.5 * n_list).astype(int)
    n_rep = 5                                # repetitions per size (median)
    temps = []

    for n, m in zip(n_list, m_list):
        np.random.seed(1)
        A = np.random.randn(m, n)
        b = np.random.randn(m)

        f = lambda y: 0.5 * np.sum((A @ y - b)**2)        # cost
        grad = lambda y: A.T @ (A @ y - b)                 # exact gradient
        x0 = 0.5 * np.ones(n)
        bounds = [(0, 1)] * n                              # 0 <= y_i <= 1

        t_rep = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            res = sp.minimize(f, x0, jac=grad, method='SLSQP', bounds=bounds,
                              options={'ftol': 1e-12, 'maxiter': 1000})
            t_rep.append(time.perf_counter() - t0)
        temps.append(np.median(t_rep))
        #print(f'n = {n:3d}, m = {m:3d}, time = {1e3 * temps[-1]:7.2f} ms, 'f'{res.nit:3d} it., success = {res.success}, f* = {res.fun:.6f}')

    temps = np.array(temps)

    # Solution found for the last (largest) size: n = 200, m = 300
    x_opt = res.x
    print(f'\nSolution for n = {n}, m = {m}: f(x*) = {res.fun:.4f}')
    print(f'components at 0: {np.sum(x_opt < 1e-6)}, at 1: {np.sum(x_opt > 1 - 1e-6)}, '
          f'interior: {np.sum((x_opt > 1e-6) & (x_opt < 1 - 1e-6))}')

    # Linear regression in log-log scale: time ~ C * n^p
    big = n_list >= 60
    p, logC = np.polyfit(np.log(n_list[big]), np.log(temps[big]), 1)
    print(f'\nEmpirical growth: time ~ n^{p:.2f}')

    # Figure
    plt.figure(figsize=(6.3, 3.5))
    plt.loglog(n_list, 1e3 * temps, 's', color='C1', label='SLSQP (exact gradient), median of 5 runs')
    plt.loglog(n_list, 1e3 * np.exp(logC) * n_list**p, '--', color='C1', label=fr'Fit $\propto n^{{{p:.2f}}}$')
    plt.xticks([20, 50, 100, 200], ['20', '50', '100', '200'])
    plt.minorticks_off()
    plt.xlabel(r'$n$ (with $m = 1.5\,n$)')
    plt.ylabel('Computational time [ms]')
    plt.grid(which='both', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig('q3_time.pdf')
    plt.show()

    ## CVXPY solve the problem in ~O(n^2) and SLQSP in ~O(n^3)



### Question 4)

## Patched download_finance_data function for pandas 3 >=

def download_finance_data(n_assets=10):
    """Provided function, with two changes (see README.md):
    - qq[ii] replaced by qq.iloc[ii] (positional indexing, required by pandas >= 3);
    - tickers updated: MMC renamed MRSH, SEE removed (delisted)."""

    # Date range
    start = '2016-01-01'
    end = '2019-12-30'

    # Tickers of assets (updated w.r.t. the provided list):
    # - MMC (Marsh McLennan) trades as MRSH since January 2026: Yahoo Finance only knows the new symbol
    # - SEE (Sealed Air) was taken private and delisted in April 2026: no data available any more
    assets = ['JCI', 'TGT', 'CMCSA', 'CPB', 'MO', 'MRSH', 'JPM',
              'ZION', 'PSA', 'BAX', 'BMY', 'LUV', 'PCAR', 'TXT', 'TMO',
              'MSFT', 'HPQ', 'VZ', 'CNP', 'NI', 'T', 'BA']
    assets.sort()

    # Downloading data
    if n_assets > len(assets):
        print(f'Warning: max number of assets is limited to {len(assets)}')
        n_assets = len(assets)

    # Training
    training_data = yf.download(assets[:n_assets], start=start, end=end, group_by="ticker", progress=False)

    # Testing
    testing_data = yf.download(assets[:n_assets], start='2020-01-01', end='2020-12-30', group_by="ticker", progress=False)

    Y = dict()
    # Compute the daily returns (in %):
    for ast in assets[:n_assets]:
        qq = training_data[ast]['Close']
        Y[ast] = [100 * (qq.iloc[ii] - qq.iloc[ii - 1]) / qq.iloc[ii - 1] for ii in range(1, len(qq))]

    training_df = pd.DataFrame(data=Y)

    Y = dict()
    # Compute the daily returns (in %):
    for ast in assets[:n_assets]:
        qq = testing_data[ast]['Close']
        Y[ast] = [100 * (qq.iloc[ii] - qq.iloc[ii - 1]) / qq.iloc[ii - 1] for ii in range(1, len(qq))]

    testing_df = pd.DataFrame(data=Y)

    # Clear error message if a ticker can no longer be downloaded (renamed or delisted)
    failed = [a for a in training_df.columns if training_df[a].isna().all() or testing_df[a].isna().all()]
    if failed:
        raise RuntimeError(f'No data downloaded for {failed}: ticker renamed or delisted?')

    return training_df, testing_df

# Minimal expected daily return [%]: 1.7 % per year (Livret A 12-2026, free-risk rate) 
R_MIN = 1.7 / 252


def markovitz_portfolio(mu, sigma, r_min=R_MIN):
    """Solve the Markowitz problem (1) with CVXPY:
           min_x  x^T Sigma x   s.t.  mu^T x >= r_min,  1^T x = 1,  x >= 0.
    Returns the optimal weights as an (n, 1) array (the shape expected by compute_metrics)."""
    n = sigma.shape[0]
    x = cp.Variable(n)
    objective = cp.Minimize(cp.quad_form(x, cp.psd_wrap(sigma)))   # sigma is PSD (covariance matrix)
    constraints = [mu.ravel() @ x >= r_min, cp.sum(x) == 1, x >= 0]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise ValueError(f'Markowitz problem {prob.status}: no portfolio reaches r_min = {r_min:.4f} %')
    x_opt = np.maximum(x.value, 0)          # remove round-off values such as -1e-10
    return (x_opt / x_opt.sum()).reshape(-1, 1)


def question_4():

    print("\nQuestion 4\n")

    Ytrain, Ytest = download_finance_data(n_assets=3)
    mu, sigma = compute_moments(Ytrain)
    x = markovitz_portfolio(mu, sigma)

    print(f'Training set: {Ytrain.shape[0]} days, test set: {Ytest.shape[0]} days, assets: {list(Ytrain.columns)}')
    print('\nmu (mean daily return, %) =', np.round(mu.ravel(), 4))
    print('\nsigma (covariance of daily returns, %^2) =\n', np.round(sigma, 4))

    print('\nOptimal weights x* =', np.round(x.ravel(), 4))
    print(f'sum(x*) = {x.sum():.6f}')
    ret = (mu @ x).item()
    var = (x.T @ sigma @ x).item()
    print(f'Expected daily return mu^T x* = {ret:.4f} %  (r_min = {R_MIN:.4f} %): '
          f'return constraint {"active" if ret - R_MIN < 1e-6 else "inactive"}')
    print(f'Daily variance x*^T Sigma x* = {var:.4f} %^2, annualised std = {np.sqrt(252 * var):.2f} %')
    return x



### Question 5)

def question_5():

    print("\nQuestion 5\n")

    n_max = 20
    Ytrain_all, Ytest_all = download_finance_data(n_assets=n_max)   # downloaded once
    n_values = np.arange(3, n_max + 1)                                # 3, 4, ..., 20
    ret_tr, std_tr, ret_te, std_te, n_active = [], [], [], [], []

    for n in n_values:
        # Tickers are sorted: the first n columns = download_finance_data(n_assets=n)
        Ytrain, Ytest = Ytrain_all.iloc[:, :n], Ytest_all.iloc[:, :n]
        mu, sigma = compute_moments(Ytrain)
        x = markovitz_portfolio(mu, sigma)

        print(f'\n----- n = {n} assets -----')
        s_tr, s_te = compute_metrics(x, Ytrain, Ytest)

        ret_tr.append(s_tr.iloc[0, 0])
        std_tr.append(s_tr.iloc[1, 0])
        ret_te.append(s_te.iloc[0, 0])
        std_te.append(s_te.iloc[1, 0])
        n_active.append(int(np.sum(x > 1e-3)))      # assets with a weight above 0.1 %

    # Summary table
    summary = pd.DataFrame({'n': n_values, 'Return train': ret_tr, 'Std train': std_tr,
                            'Return test': ret_te, 'Std test': std_te, 'Assets used': n_active})
    print('\nAnnualised return and std. dev. [%] of the Markowitz portfolio:')
    print(summary.round(2).to_string(index=False))

    # Figure 1: annualised std. dev. and return vs number of assets
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.8))
    ax[0].plot(n_values, std_tr, 'o-', label='Training (2016-2019)')
    ax[0].plot(n_values, std_te, 's-', label='Test (2020)')
    ax[0].set_ylabel('Annualised std. dev. [%]')
    ax[0].set_title('(a) Risk')
    ax[1].plot(n_values, ret_tr, 'o-', label='Training (2016-2019)')
    ax[1].plot(n_values, ret_te, 's-', label='Test (2020)')
    ax[1].axhline(0, color='black', linewidth=0.8)
    ax[1].set_ylabel('Annualised return [%]')
    ax[1].set_title('(b) Return')
    for a in ax:
        a.set_xlabel('Number of assets $n$')
        a.grid(alpha=0.4)
        a.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig('q5_metrics_vs_n.pdf')
    plt.show()

    # Figure 2: optimal weights for n = 20 (bar chart: the pie chart needs riskfolio-lib)
    plt.figure(figsize=(6.3, 2.8))
    plt.bar(Ytrain_all.columns, 100 * x.ravel())
    plt.ylabel('Weight [%]')
    plt.title(f'Optimal weights, n = {n_max} assets')
    plt.xticks(rotation=90)
    plt.grid(axis='y', alpha=0.4)
    plt.tight_layout()
    plt.savefig('q5_weights.pdf')
    plt.show()





#main


question_5()


