#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parallel version: For each value of r, we use a different process.

We avoid nested multiprocessing by:
- using n_workers=1 in random_global_search_parallel (so it's effectively single-thread),
- letting the top-level Pool parallelize over r-values instead.

@author: yunkaiwang
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import erf
import multiprocessing as mp
from functools import partial

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

##############################################################################
# Global constants and helper matrices
##############################################################################

Omega = np.array([
    [0,  1, 0,  0],
    [-1, 0, 0,  0],
    [0,  0, 0,  1],
    [0,  0, -1, 0]
])

T = np.diag([1, 1, 1, -1])

U = (1.0 / np.sqrt(2.0)) * np.array([
    [1, 0, -1, 0],
    [1, 0,  1, 0],
    [0, 1,  0, -1],
    [0, 1,  0,  1]
])

##############################################################################
# Constraint penalty
##############################################################################

def constraint_penalty(V_pi):
    """
    Returns a penalty if V_pi violates:
      1) Positive-semidefiniteness (min eigenvalue < 0)
      2) V_pi + i*Omega >= 0
      3) T V_pi T + i*Omega >= 0
    """
    # Symmetrize to avoid small floating issues
    V_pi = 0.5 * (V_pi + V_pi.T)
    
    penalty = 0.0

    # 1) Positive-semidefinite check
    min_eig_Vpi = np.min(np.linalg.eigvalsh(V_pi))
    if min_eig_Vpi < 0:
        penalty += 1e6 * abs(min_eig_Vpi)

    # 2) V_pi + i * Omega >= 0
    min_eig_Q1 = np.min(np.linalg.eigvalsh(V_pi + 1j * Omega).real)
    if min_eig_Q1 < 0:
        penalty += 1e6 * abs(min_eig_Q1)

    # 3) T V_pi T + i*Omega >= 0
    min_eig_Q2 = np.min(np.linalg.eigvalsh(T @ V_pi @ T + 1j * Omega).real)
    if min_eig_Q2 < 0:
        penalty += 1e6 * abs(min_eig_Q2)

    return penalty

##############################################################################
# Generate a random valid V_pi
##############################################################################

def generate_valid_V_pi():
    """
    Generate a random symmetric V_pi (4x4) that satisfies
    V_pi + iOmega >= 0 and T V_pi T + iOmega >= 0.
    Returns it as a flat (16,) array.
    """
    while True:
        A = np.random.randn(4, 4)
        V_pi = A @ A.T  # guaranteed positive-definite
        # Check constraints
        if (
            np.all(np.linalg.eigvals(V_pi + 1j*Omega) >= 0) and
            np.all(np.linalg.eigvals(T @ V_pi @ T + 1j*Omega) >= 0)
        ):
            return V_pi.ravel()

##############################################################################
# Single-thread Monte Carlo
##############################################################################

def TV_monte_carlo(V_pi, V_rho, sigma, n_samples=50_000):
    
    """
    Single-thread Monte Carlo to estimate TV. Returns 0 if invalid.
    """
    # Quick check
    if constraint_penalty(V_pi) > 1e-12:
        return 0.0

    V = V_rho + V_pi
    Sigma = U @ V @ U.T
    # Symmetrize
    Sigma = 0.5 * (Sigma + Sigma.T)
    #print (Sigma)
    min_eig = np.min(np.linalg.eigvalsh(Sigma))
    if min_eig < 1e-14:
        Sigma += np.eye(4)*(1e-14 - min_eig)

    # Sample
    Q = np.random.multivariate_normal(mean=np.zeros(4), cov=Sigma, size=n_samples)
    factor_1 = 1.0 - erf(np.abs(Q[:, 0]) / (np.sqrt(2.0)*sigma))
    factor_4 = 1.0 - erf(np.abs(Q[:, 3]) / (np.sqrt(2.0)*sigma))
    return np.mean(factor_1 * factor_4)

def TV_monte_carlo0(V_pi, V_rho, sigma, n_samples=50_000):
    
    """
    Single-thread Monte Carlo to estimate TV. Returns 0 if invalid.
    """
    V = V_rho + V_pi
    Sigma = U @ V @ U.T
    # Symmetrize
    Sigma = 0.5 * (Sigma + Sigma.T)
    #print (Sigma)
    min_eig = np.min(np.linalg.eigvalsh(Sigma))
    if min_eig < 1e-14:
        Sigma += np.eye(4)*(1e-14 - min_eig)

    # Sample
    Q = np.random.multivariate_normal(mean=np.zeros(4), cov=Sigma, size=n_samples)
    factor_1 = 1.0 - erf(np.abs(Q[:, 0]) / (np.sqrt(2.0)*sigma))
    factor_4 = 1.0 - erf(np.abs(Q[:, 3]) / (np.sqrt(2.0)*sigma))
    return np.mean(factor_1 * factor_4)


##############################################################################
# Objective function (single-thread)
##############################################################################

def objective_function(V_pi_flat, V_rho, sigma, n_samples=50_000):
    """
    Objective = -TV + penalty. Minimizing this <=> maximizing TV.
    No parallel calls inside to avoid nested processes.
    """
    V_pi_4x4 = V_pi_flat.reshape((4,4))
    V_pi_4x4 = 0.5*(V_pi_4x4 + V_pi_4x4.T)

    pen = constraint_penalty(V_pi_4x4)
    if pen > 1e-12:
        return 1e8 + pen

    tv_est = TV_monte_carlo(V_pi_4x4, V_rho, sigma, n_samples=n_samples)
    return -tv_est + pen

##############################################################################
# Worker function: local refinement of a valid guess (SINGLE-THREADED)
##############################################################################

def local_refinement_worker(args):
    """
    Each worker in the global search receives a valid initial guess 'x0'.
    Then runs local optimization single-thread.
    Returns (best_x, best_fun).
    """
    x0, V_rho, sigma, n_samples_global = args

    def obj_func(x):
        return objective_function(x, V_rho, sigma, n_samples=n_samples_global)

    # Local optimization
    res = minimize(obj_func, x0, method='trust-constr')
    #res = minimize(obj_func, x0, method='trust-constr', options={'gtol': 1e-12, 'xtol': 1e-12})

    return res.x, res.fun

##############################################################################
# Random global search: but we set n_workers=1 to avoid nested parallel
##############################################################################

def random_global_search_parallel(V_rho, sigma,
                                  n_random=10,
                                  n_samples_global=10_000,
                                  n_workers=1):
    """
    1) For each of n_random tries, generate a valid initial guess x0.
    2) Because n_workers=1, we do them in serial here,
       (or we could do parallel if we wanted to, but risk nested mp).
    3) Return the best result among them.
    """
    args_list = []
    x0_valid = np.identity(4).flatten()  # guaranteed valid
    args_list.append((x0_valid, V_rho, sigma, n_samples_global))
    for _ in range(n_random-1):
        x0_valid = generate_valid_V_pi()  # guaranteed valid
        args_list.append((x0_valid, V_rho, sigma, n_samples_global))

    # If you truly want to do these in parallel, set n_workers > 1,
    # but that can lead to nested parallel issues if the top-level
    # code is also parallel over r. For safety, use single-thread here.
    if n_workers > 1:
        with mp.Pool(processes=n_workers) as pool:
            results = pool.map(local_refinement_worker, args_list)
    else:
        # Single-thread
        results = [local_refinement_worker(a) for a in args_list]

    best_x = None
    best_fun = None
    for (x_candidate, fun_candidate) in results:
        if (best_fun is None) or (fun_candidate < best_fun):
            best_fun = fun_candidate
            best_x = x_candidate

    return best_x, best_fun

##############################################################################
# Main optimization for a single r
##############################################################################

def optimize_TV(sigma, r,
                n_random_starts=10,
                n_samples_global=10_000,
                n_samples_local=50_000):
    """
    1) Build V_rho from r,
    2) Global search with random valid guesses (single-threaded),
    3) Local refine each guess,
    4) Pick best, then compute final TV with large n_samples_local.
    """
    # Build the squeezing matrix V_rho
    V_rho = np.array([
        [np.cosh(2*r), 0,            np.sinh(2*r), 0           ],
        [0,            np.cosh(2*r), 0,           -np.sinh(2*r)],
        [np.sinh(2*r), 0,            np.cosh(2*r), 0           ],
        [0,           -np.sinh(2*r), 0,            np.cosh(2*r)]
    ])

    # 1) Random global search (no parallel inside)
    best_x, best_fun = random_global_search_parallel(
        V_rho, sigma,
        n_random=n_random_starts,
        n_samples_global=n_samples_global,
        n_workers=1  # ensure single-thread to avoid nested mp
    )
    # 2) Final V_pi
    V_pi_opt = best_x.reshape((4,4))
    V_pi_opt = 0.5*(V_pi_opt + V_pi_opt.T)
    # 3) final MC for more accuracy
    final_tv = TV_monte_carlo(V_pi_opt, V_rho, sigma, n_samples=n_samples_local)
    return final_tv

##############################################################################
# Function to run multiple repeats for a given r
##############################################################################

def run_optim_for_r(r,
                    n_repeats=5,
                    n_random_starts=10,
                    n_samples_global=10_000,
                    n_samples_local=50_000):
    """
    Runs `optimize_TV` n_repeats times for the given r.
    Returns (r, array_of_TVs).
    """
    tv_vals = np.zeros(n_repeats)
    for rep in range(n_repeats):
        tv_val = optimize_TV(
            sigma=1,
            r=r,
            n_random_starts=n_random_starts,
            n_samples_global=n_samples_global,
            n_samples_local=n_samples_local
        )
        tv_vals[rep] = tv_val
    return (r, tv_vals)


if __name__ == "__main__":
    # List of r values
    r_values = np.linspace(0.1, 3.0, 20)  # 5 points as example
    n_repeats = 100

    # We will spawn one process per r in this example
    # (or fewer if you prefer).
    n_processes = min(mp.cpu_count(), len(r_values))

    # Use functools.partial to fix arguments except for r
    args_for_map = partial(run_optim_for_r,
                           n_repeats=n_repeats,
                           n_random_starts=4,
                           n_samples_global=5000,
                           n_samples_local=20000)

    # Distribute each r to a different process
    with mp.Pool(processes=n_processes) as pool:
        results_list = pool.map(args_for_map, r_values)

    # results_list is a list of (r, tv_array)
    # We'll store them in a dictionary or reconstruct arrays
    r_collected = []
    tv_collected = []
    for (r, tv_vals) in results_list:
        r_collected.append(r)
        tv_collected.append(tv_vals)

    # Sort them by ascending r for plotting
    # (pool.map preserves order, but let's be safe)
    idx_sort = np.argsort(r_collected)
    r_sorted = [r_collected[i] for i in idx_sort]
    tv_sorted = [tv_collected[i] for i in idx_sort]

    # Convert to numpy arrays for convenience
    tv_sorted = np.array(tv_sorted)  # shape: (len(r_values), n_repeats)
    r_sorted = np.array(r_sorted)

    # For each r, we take the maximum of the n_repeats results
    tv_max = np.max(tv_sorted, axis=1)

    # Plot
    plt.figure()
    plt.plot(r_sorted, tv_max, '-o')
    plt.xlabel('r')
    plt.ylabel('Maximized TV (over repeats)')
    plt.title('Parallel Over r Values')
    plt.show()
    
    
    data={'result':tv_max,'r':r_values}
    np.save('TV_n'+str(n_repeats)+'.npy',data)

data=np.load('TV_n'+str(100)+'.npy',allow_pickle=True)
result=data.item()['result']
r_values=data.item()['r']

s=12
sigma=1
V_pi = np.array([
    [np.cosh(2*s), 0, np.sinh(2*s), 0],
    [0, np.cosh(2*s), 0, -np.sinh(2*s)],
    [np.sinh(2*s), 0, np.cosh(2*s), 0],
    [0, -np.sinh(2*s), 0, np.cosh(2*s)]
])
V_pi_flat=V_pi.flatten()
(n,)=np.shape(r_values)
nonlocal_result=np.zeros(n)
for i in range(n):
    r=r_values[i]
    V_rho = np.array([
        [np.cosh(2*r), 0,            np.sinh(2*r), 0           ],
        [0,            np.cosh(2*r), 0,           -np.sinh(2*r)],
        [np.sinh(2*r), 0,            np.cosh(2*r), 0           ],
        [0,           -np.sinh(2*r), 0,            np.cosh(2*r)]
    ])
    nonlocal_result[i]=TV_monte_carlo0(V_pi, V_rho, sigma, n_samples=50_000)


plt.figure()
ax=plt.subplot(1,1,1)


#xmajorLocator   = MultipleLocator(2) #将x主刻度标签设置为20的倍数
ymajorLocator   = MultipleLocator(0.1) #将y主刻度标签设置为20的倍数
#ymajorLocator = LogLocator(base=10)  # LogLocator for 10^4n
#xmajorFormatter = FormatStrFormatter('%1.1f') #设置x轴标签文本的格式
#xminorLocator   = MultipleLocator(1) #将x轴次刻度标签设置为5的倍数
#ymajorLocator   = MultipleLocator(0.5)
#ax.xaxis.set_major_locator(xmajorLocator)
#ax.xaxis.set_major_formatter(xmajorFormatter)
ax.yaxis.set_major_locator(ymajorLocator)
ax.spines['bottom'].set_linewidth(2)
ax.spines['left'].set_linewidth(2)
ax.spines['top'].set_linewidth(2)
ax.spines['right'].set_linewidth(2)
plt.xticks(fontsize=25)
plt.yticks(fontsize=25)
#plt.xlim([5,D_array[-1]+10])
#plt.ylim([0,0.55])
#plt.xlim([0,D_array[-1]+1])
#plt.ylim([1e0,1e15])

plt.scatter(r_values,result,linewidth=1,linestyle='-',label='GLOCC')
#plt.plot(r,r,linewidth=3,linestyle='-')
plt.plot(r_values,nonlocal_result,linewidth=3,linestyle='-',label='nonlocal')

plt.legend(fontsize=17, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=3)
#plt.legend(fontsize=17,loc='center left', bbox_to_anchor=(1, 0.5))  


foo_fig = plt.gcf() # 'get current figure'
foo_fig.savefig('Imax_N'+str(30)+'.jpg', format='jpg', dpi=1000,bbox_inches = 'tight')


