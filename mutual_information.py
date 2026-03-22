import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from scipy.linalg import sqrtm, block_diag
import time
from concurrent.futures import ProcessPoolExecutor
from joblib import Parallel, delayed
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

def generate_valid_V_pi():
    # Define the Omega matrix
    Omega = np.array([
        [0, 1, 0, 0],
        [-1, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, -1, 0]
    ])
    
    # Define the T matrix
    T = np.diag([1, 1, 1, -1])
    
    # Generate a random symmetric positive definite matrix
    A = np.random.randn(4, 4)
    V_pi = np.dot(A, A.T)
    
    # Ensure V_pi + i*Omega >= 0 and TV_pi T + i*Omega >= 0
    while not (np.all(np.linalg.eigvals(V_pi + 1j * Omega) >= 0) and 
               np.all(np.linalg.eigvals(T @ V_pi @ T + 1j * Omega) >= 0)):
        A = np.random.randn(4, 4)
        V_pi = np.dot(A, A.T)
    
    return V_pi




def optimize_f(sigma, r):
    # Define the identity matrix I
    I = np.eye(4)
    
    # Define the squeezing matrix V_rho
    V_rho = np.array([
        [np.cosh(2*r), 0, np.sinh(2*r), 0],
        [0, np.cosh(2*r), 0, -np.sinh(2*r)],
        [np.sinh(2*r), 0, np.cosh(2*r), 0],
        [0, -np.sinh(2*r), 0, np.cosh(2*r)]
    ])
    
    # Define the symplectic matrix Omega
    Omega = np.array([
        [0, 1, 0, 0],
        [-1, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, -1, 0]
    ])
    
    # Define the transformation matrix T
    T = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, -1]
    ])
    
    # Objective function to maximize
    def objective(V_pi_flat):
        V_pi = V_pi_flat.reshape((4, 4))
        V_pi = (V_pi + V_pi.T) / 2  # Ensure symmetry
        V = V_pi + V_rho
        #print (np.linalg.det(I + sigma**2 * np.linalg.inv(V)))
        return -np.linalg.det(I + sigma**2 * np.linalg.inv(V))
    
    # Constraint: V_pi should be symmetric positive definite
    def constraint_psd(V_pi_flat):
        V_pi = V_pi_flat.reshape((4, 4))
        V_pi = (V_pi + V_pi.T) / 2  # Ensure symmetry
        return np.min(np.linalg.eigvalsh(V_pi)) - 1e-10  # Add slack for numerical stability
    
    # Constraint: V_pi + iOmega should be positive definite
    def constraint_qc1(V_pi_flat):
        V_pi = V_pi_flat.reshape((4, 4))
        V_pi = (V_pi + V_pi.T) / 2  # Ensure symmetry
        return np.min(np.linalg.eigvalsh(V_pi + 1j * Omega).real) - 1e-10
    
    # Constraint: TV_piT + iOmega should be positive definite
    def constraint_qc2(V_pi_flat):
        V_pi = V_pi_flat.reshape((4, 4))
        V_pi = (V_pi + V_pi.T) / 2  # Ensure symmetry
        return np.min(np.linalg.eigvalsh(T @ V_pi @ T + 1j * Omega).real) - 1e-10
    
    # Initial guess with small perturbations
    #V_pi_init = (np.eye(4) + np.random.rand(4, 4) * 0.1).flatten()
    #V_pi_init = (np.eye(4) ).flatten()
    #V_pi_init = (np.random.rand(4, 4) * 0.1).flatten()
    #V_pi_init=(np.diag([1e-6,1e6,1e-6,1e6])).flatten()
    V_pi_init = generate_valid_V_pi().flatten()
    # Constraints list
    constraints = [
        {'type': 'ineq', 'fun': constraint_psd},
        {'type': 'ineq', 'fun': constraint_qc1},
        {'type': 'ineq', 'fun': constraint_qc2}
    ]
    
    # Optimization with tighter tolerance and more iterations
    options = {'maxiter': 2500, 'disp': False}#, 'ftol': 1e-13}
    result = minimize(objective, V_pi_init, constraints=constraints, method='trust-constr', options=options)
    #result = minimize(objective, V_pi_init, constraints=constraints, method='SLSQP', options=options)
    return result.x.reshape((4, 4)), 0.5 * np.log(-result.fun)

def mutual_inf(V_pi_flat,r,sigma):
    V_rho = np.array([
        [np.cosh(2*r), 0, np.sinh(2*r), 0],
        [0, np.cosh(2*r), 0, -np.sinh(2*r)],
        [np.sinh(2*r), 0, np.cosh(2*r), 0],
        [0, -np.sinh(2*r), 0, np.cosh(2*r)]
    ])
    I = np.eye(4)
    
    V_pi = V_pi_flat.reshape((4, 4))
    #print (V_rho)
    V = V_pi + V_rho
    #print (np.linalg.det(I + sigma**2 * np.linalg.inv(V)))
    return 0.5*np.log(np.linalg.det(I + sigma**2 * np.linalg.inv(V)))


def optimize_f0(sigma, r):
    # Define the identity matrix I
    I = np.eye(4)
    
    # Define the squeezing matrix V_rho
    V_rho = np.array([
        [np.cosh(2*r), 0, np.sinh(2*r), 0],
        [0, np.cosh(2*r), 0, -np.sinh(2*r)],
        [np.sinh(2*r), 0, np.cosh(2*r), 0],
        [0, -np.sinh(2*r), 0, np.cosh(2*r)]
    ])
    
    # Define the symplectic matrix Omega
    Omega = np.array([
        [0, 1, 0, 0],
        [-1, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, -1, 0]
    ])
    
    # Define the transformation matrix T
    T = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, -1]
    ])
    
    # Objective function to maximize
    def objective(V_pi_flat):
        V_pi = V_pi_flat.reshape((4, 4))
        V_pi = (V_pi + V_pi.T) / 2  # Ensure symmetry
        V = V_pi + V_rho
        #print (np.linalg.det(I + sigma**2 * np.linalg.inv(V)))
        return -np.linalg.det(I + sigma**2 * np.linalg.inv(V))
    
    # Constraint: V_pi should be symmetric positive definite
    def constraint_psd(V_pi_flat):
        V_pi = V_pi_flat.reshape((4, 4))
        V_pi = (V_pi + V_pi.T) / 2  # Ensure symmetry
        return np.min(np.linalg.eigvalsh(V_pi)) - 1e-10  # Add slack for numerical stability
    
    # Constraint: V_pi + iOmega should be positive definite
    def constraint_qc1(V_pi_flat):
        V_pi = V_pi_flat.reshape((4, 4))
        V_pi = (V_pi + V_pi.T) / 2  # Ensure symmetry
        return np.min(np.linalg.eigvalsh(V_pi + 1j * Omega).real) - 1e-10
    
    # Constraint: TV_piT + iOmega should be positive definite
    def constraint_qc2(V_pi_flat):
        V_pi = V_pi_flat.reshape((4, 4))
        V_pi = (V_pi + V_pi.T) / 2  # Ensure symmetry
        return np.min(np.linalg.eigvalsh(T @ V_pi @ T + 1j * Omega).real) - 1e-10
    
    # Initial guess with small perturbations
    #V_pi_init = (np.eye(4) + np.random.rand(4, 4) * 0.1).flatten()
    #V_pi_init = (np.eye(4) ).flatten()
    #V_pi_init = (np.random.rand(4, 4) * 0.1).flatten()
    V_pi_init=(np.diag([1e-6,1e6,1e-6,1e6])).flatten()
    #V_pi_init = generate_valid_V_pi().flatten()
    # Constraints list
    constraints = [
        {'type': 'ineq', 'fun': constraint_psd},
        {'type': 'ineq', 'fun': constraint_qc1},
        {'type': 'ineq', 'fun': constraint_qc2}
    ]
    
    # Optimization with tighter tolerance and more iterations
    options = {'maxiter': 1000, 'disp': False}#, 'ftol': 1e-11}
    result = minimize(objective, V_pi_init, constraints=constraints, method='trust-constr', options=options)
    #result = minimize(objective, V_pi_init, constraints=constraints, method='SLSQP', options=options)
    return result.x.reshape((4, 4)), 0.5 * np.log(-result.fun)



def repetitive_check(M,sigma,r):
    result=np.zeros(M)
   
    I = np.eye(4)

    # Define the squeezing matrix V_rho
    V_rho = np.array([
        [np.cosh(2*r), 0, np.sinh(2*r), 0],
        [0, np.cosh(2*r), 0, -np.sinh(2*r)],
        [np.sinh(2*r), 0, np.cosh(2*r), 0],
        [0, -np.sinh(2*r), 0, np.cosh(2*r)]
    ])

    # Define the symplectic matrix Omega
    Omega = np.array([
        [0, 1, 0, 0],
        [-1, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, -1, 0]
    ])

    # Define the transformation matrix T
    T = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, -1]
    ])
    
    for i in range(M-1):
        V_pi, max_f_value = optimize_f(sigma, r)

        a=(np.min(np.linalg.eigvalsh(V_pi)) - 1e-10)
        b= (np.min(np.linalg.eigvalsh(T @ V_pi @ T + 1j * Omega).real) - 1e-10)
        c= (np.min(np.linalg.eigvalsh(V_pi + 1j * Omega).real) - 1e-10)
        #print (a,b,c,i)
        if a>-1e-7 and b>-1e-7 and c>-1e-7:
            
            result[i]=max_f_value
        else:
            result[i]=0
    V_pi,temp=optimize_f0(sigma, r)
    result[-1]=temp
    return result
    
    

# Define the parameters
N = 30

r_values = np.linspace(0.01, 3, N)
sigma = 1
M = 1000
result = np.zeros([M, N])
T= time.time()

# Function to run in parallel with exception handling
def run_repetitive_check_safe(index):
    try:
        r = r_values[index]
        t0 = time.time()
        res = repetitive_check(M, sigma, r)  # Run the function
        elapsed_time = time.time() - t0
        print(f"Index: {index}, Max: {np.max(res)}, r: {r}, Time: {elapsed_time:.2f} sec")
        return res
    except Exception as e:
        print(f"Error at index {index}: {e}")
        return np.zeros(M)  # Return zeros in case of failure

# Run parallel computation with joblib
results = Parallel(n_jobs=-1, backend='loky')(delayed(run_repetitive_check_safe)(i) for i in range(N))

# Store results correctly
for i, res in enumerate(results):
    result[:, i] = res

print (time.time()-T)
# Plot the results
plt.plot(r_values, np.max(result, axis=0))
plt.xlabel('r')
plt.ylabel('Maximized Value')
plt.title('Optimization Results')
plt.show()

data={'result':result,'r':r_values}
np.save('Imax_N'+str(N)+'.npy',data)


data=np.load('Imax_N'+str(30)+'.npy',allow_pickle=True)
result=data.item()['result']
r=data.item()['r']

s=12
sigma=1
V_pi = np.array([
    [np.cosh(2*s), 0, np.sinh(2*s), 0],
    [0, np.cosh(2*s), 0, -np.sinh(2*s)],
    [np.sinh(2*s), 0, np.cosh(2*s), 0],
    [0, -np.sinh(2*s), 0, np.cosh(2*s)]
])
V_pi_flat=V_pi.flatten()
(n,)=np.shape(r)
nonlocal_result=np.zeros(n)
for i in range(n):
    nonlocal_result[i]=mutual_inf(V_pi_flat,r[i],sigma)


plt.figure()
ax=plt.subplot(1,1,1)


#xmajorLocator   = MultipleLocator(2) #将x主刻度标签设置为20的倍数
ymajorLocator   = MultipleLocator(1) #将y主刻度标签设置为20的倍数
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

plt.scatter(r,np.max(result,axis=0),linewidth=1,linestyle='-',label='GLOCC')
plt.plot(r,r,linewidth=3,linestyle='-')
plt.plot(r,nonlocal_result,linewidth=3,linestyle='--',label='nonlocal')

plt.legend(fontsize=17, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=3)
#plt.legend(fontsize=17,loc='center left', bbox_to_anchor=(1, 0.5))  


foo_fig = plt.gcf() # 'get current figure'
foo_fig.savefig('Imax_N'+str(30)+'.jpg', format='jpg', dpi=1000,bbox_inches = 'tight')


