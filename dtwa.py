import numpy as np
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Array, Lock
import ctypes
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
import sys

if len(sys.argv) != 3:
    print("Usage: python dtwa.py <log10(N)> <q>")
    sys.exit(1)
s = 1
D = int(2*s + 1)
pow = float(sys.argv[1].replace(',', '.'))
q = float(sys.argv[2].replace(',', '.'))
n_t = int(1e4)
N = int(10**pow)
T = 0.01#int(180*np.exp(0.76*pow)*0.01/q) if abs(q)<=1 else round(1.07*np.exp(1.16*pow),2)
NT = 10#int(1e3)
dt = T/NT

chi = 1/(2*N)
chi_z = q*(2*N+3)/(4*N*(N+1)-3)

shared_S = None
shared_E = None
shared_Cas = None
shared_cov = None
lock = None

def even_permutations(a,b,c):
    return [(a,b,c), (c,a,b), (b,c,a)]

def odd_permutations(a,b,c):
    return [(b,a,c), (a,c,b), (c,b,a)]

def set_antisymmetric(F, a, b, c, value):
    for perm in even_permutations(a, b, c):
        F[perm] = value
    for perm in odd_permutations(a, b, c):
        F[perm] = -value

def gell_mann_matrices():
    '''
        Array of Gell-Mann matrices used in this program. Not needed anywhere.
    '''
    Lambda = np.zeros((D*D,D,D), dtype=complex)
    Lambda[0] = np.identity(D)
    Lambda[1] = np.array([[0,1,0],[1,0,1],[0,1,0]])/2
    Lambda[2] = np.array([[0,-1,0],[1,0,-1],[0,1,0]])*1.j/2
    Lambda[3] = np.array([[1,0,0],[0,0,0],[0,0,-1]])/np.sqrt(2)
    Lambda[4] = np.array([[0,1,0],[1,0,-1],[0,-1,0]])/2
    Lambda[5] = np.array([[0,0,1],[0,0,0],[1,0,0]])/np.sqrt(2)
    Lambda[6] = np.array([[0,-1,0],[1,0,1],[0,-1,0]])*1.j/2
    Lambda[7] = np.array([[0,0,-1],[0,0,0],[1,0,0]])*1.j/np.sqrt(2)
    Lambda[8] = np.array([[1,0,0],[0,-2,0],[0,0,1]])/np.sqrt(6)
    
    return Lambda

def anti_symmetric_structure_constant():
    '''
        Antisymmetric structure tensor f_{nml} as
        a 3-dimentional array f[:,:,:] for set of
        Gell-Manns above.
    '''

    f = np.zeros((D*D,D*D,D*D))

    set_antisymmetric(f, 1,2,3, 1/np.sqrt(2))
    set_antisymmetric(f, 2,4,5, 1/np.sqrt(2))
    set_antisymmetric(f, 2,6,7, 1/np.sqrt(2))
    set_antisymmetric(f, 3,4,6, 1/np.sqrt(2))

    set_antisymmetric(f, 1,4,7, -1/np.sqrt(2))
    set_antisymmetric(f, 1,5,6, -1/np.sqrt(2))

    set_antisymmetric(f, 1,6,8, np.sqrt(3/2))
    
    set_antisymmetric(f, 2,4,8, -np.sqrt(3/2))

    set_antisymmetric(f, 3,5,7, np.sqrt(2))
   
    return f


def initial_distribution():
    '''
        Distribution of Gell-Mann eigenvalues for a state
        OAT in x direction, as mentioned in paper.
            p(\lambda_i) = Tr[\rho*|a_i><a_i|] 
    '''
    distribution = np.zeros((D*D,D,2))
    distribution[1] = [[-1/np.sqrt(2),0], [1/np.sqrt(2),1], [0,0]]
    distribution[2] = [[-1/np.sqrt(2),1/4], [1/np.sqrt(2),1/4], [0,1/2]]
    distribution[3] = [[-1/np.sqrt(2),1/4], [1/np.sqrt(2),1/4], [0,1/2]]
    distribution[4] = [[-1/np.sqrt(2),1/4], [1/np.sqrt(2),1/4], [0,1/2]]
    distribution[5] = [[-1/np.sqrt(2),0], [1/np.sqrt(2),1/2], [0,1/2]]
    distribution[6] = [[-1/np.sqrt(2),1/2], [1/np.sqrt(2),1/2], [0,0]]  
    distribution[7] = [[-1/np.sqrt(2),1/4], [1/np.sqrt(2),1/4], [0,1/2]]
    distribution[8] = [[-np.sqrt(2/3),1/2], [1/np.sqrt(6),1/4], [1/np.sqrt(6),1/4]]

    return distribution

def configuration(n_t, N, distribution):
    '''
        Compose a statistical ensamble of Gell_Man eigenvalues
        based on given distibution, such that expectation value
        of given GM over trajectories n_t is appropiate. 
    '''
    D = distribution.shape[0]  
    proportions = distribution[:, 1]
    
    counts = np.floor(proportions * n_t).astype(int)
    diff = n_t - np.sum(counts)

    if diff > 0:
        residuals = proportions * n_t - counts
        indices = np.argsort(-residuals)
        for i in range(diff):
            counts[indices[i]] += 1

    array = []
    for i in range(D):
        array.extend([distribution[i, 0]] * counts[i])

    result = np.zeros_like(array)

    for _ in range(N):
        result += np.random.permutation(array)

    return result


def initial_trajectories(distribution):
    '''
        Assign ensamble of values for each of GM
    '''
    trajectories = np.zeros((n_t, D*D))
    for j in range(1,D*D):
        trajectories[:,j] = configuration(n_t, N, distribution[j])
    return trajectories


f = anti_symmetric_structure_constant()

def dH(l):
    '''
        Calculation of the increment of each GM at the next timestep according
        to the Hamiltionian.
        returns
            r - array with increments of all GM's
    '''
    r = np.zeros_like(l)
    for m in [1,2,3]:
        r += -4*chi*l[m]*(np.dot(f[:,m,:],l))
    r += np.sqrt(2/3) * q * np.dot(f[:,8,:], l)
    return r

def Casimir(l):
    return np.sum(l * l, axis=1)

def energy(l):
    sub = l[:,1:4]
    e = -2*chi*np.sum(sub * sub, axis=1) - q * (N - np.sqrt(6)* l[:,8]) / 3
    return e

def evolution(l):
    '''
        RK4 method for evolution of the GMs given by certain Hamiltonian.
    '''
    for t in range(1,NT):
        r = l[t-1,:]
        k1 = dH(r)
        k2 = dH(r + 0.5*dt*k1)
        k3 = dH(r + 0.5*dt*k2)
        k4 = dH(r + dt*k3)
        r += dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        l[t,:] = r

s_shape = (NT,3)
cov_shape = (NT,3,3)
l_shape = (NT,D*D)

def simulate(args):
    '''
        Function for simulation evolution of GMs over time in exactly
        one trajectory. Also calculates needed quantities, as
        <S_i>, <E>, <S_i*S_j>, Casimir operator,
        All observables are not averaged yet.
    '''
    n, trajectory = args
    l = np.zeros(l_shape)
    l[0,:] = trajectory
    evolution(l)

    s = np.sqrt(2) * l[:,1:4]
    e = energy(l)
    c = s[:, :, np.newaxis] * s[:, np.newaxis, :]
    ca = Casimir(l)

    with lock:
        S = np.frombuffer(shared_S, dtype=np.float64).reshape(s_shape)
        E = np.frombuffer(shared_E, dtype=np.float64).reshape(NT)
        Cas = np.frombuffer(shared_Cas, dtype=np.float64).reshape(NT)
        cov = np.frombuffer(shared_cov, dtype=np.float64).reshape(cov_shape)

        S += s
        E += e
        cov += c
        Cas += ca

    return


def main():
    '''
        Preliminaries to obtain initial contitions for each trajectory
        trajecories[n_t,D*D]
    '''
    trajectories = None
    try:
        trajectories = np.load(f"trajectories/{pow}.npy")
    except Exception:
        try:
            os.mkdir('trajectories')
        except FileExistsError:
            pass
        distribution = initial_distribution()
        trajectories = initial_trajectories(distribution)
        np.save(f"trajectories/{pow}.npy", trajectories)

    try:
        os.mkdir(str(q))
    except FileExistsError:
            pass
    
    dir = f'{q}/N=10^{pow} q={q} n_t={n_t} T={T}'

    try:
        os.mkdir(dir)
    except FileExistsError:
        pass


    #Parallel execution of trajecotires evolution.  
    S_size = np.prod(s_shape)
    cov_size = np.prod(cov_shape)

    global shared_S, shared_E, shared_Cas, shared_cov, lock

    shared_S = Array(ctypes.c_double, int(S_size), lock=False)
    shared_E = Array(ctypes.c_double, int(NT), lock=False)
    shared_Cas  = Array(ctypes.c_double, int(NT), lock=False)
    shared_cov = Array(ctypes.c_double, int(cov_size), lock=False)
    lock = Lock()

    np.frombuffer(shared_S, dtype=np.float64)[:] = 0
    np.frombuffer(shared_E, dtype=np.float64)[:] = 0
    np.frombuffer(shared_Cas, dtype=np.float64)[:] = 0
    np.frombuffer(shared_cov, dtype=np.float64)[:] = 0

    args = [(i,trajectories[i]) for i in range(n_t)]

    with ProcessPoolExecutor() as executor:
        list(tqdm(executor.map(simulate, args), total=n_t))

    S = np.frombuffer(shared_S, dtype=np.float64).reshape(s_shape)
    E = np.frombuffer(shared_E, dtype=np.float64).reshape(NT)
    Cas = np.frombuffer(shared_Cas, dtype=np.float64).reshape(NT)
    cov = np.frombuffer(shared_cov, dtype=np.float64).reshape(cov_shape)

    
    #Averaging observables
    S = S/n_t
    E = E/E[0]
    cov = cov/n_t
    cov -= S[:, :, np.newaxis] * S[:, np.newaxis, :]
    Cas = Cas/Cas[0]

    #Saving and plotting observables.
    np.save(dir + "/S.npy",S)
    np.save(dir + "/E.npy",E)
    np.save(dir + "/cov.npy",cov)
    np.save(dir + "/casimir.npy",Cas)

    x = np.linspace(0, T, NT)
    title = f'N=10^{pow} q={q}'

    plt.figure(figsize=(12,5))
    
    plt.title("Energy, " + title)
    plt.plot(x,E)
    plt.savefig(dir + "/energy.png",dpi=600)
    plt.clf()

    eigenvalues, _ = np.linalg.eig(cov[:,1:,1:])
    emin = np.amin(eigenvalues, axis = 1) 
    squeeze = 2*emin*N/np.linalg.norm(S, axis=1)**2
    np.save(dir+"/squeeze.npy", squeeze)
    try:
        teoretical = np.load(f"OAT/N=10^{pow} q={q} n_t={n_t} T={T}/squeeze.npy")
        ti = np.range(0,T,len(teoretical))
        plt.semilogy(ti,teoretical, label="theory", color='orange')
        print(f"Min val: {np.min(squeeze)} (OAT: {np.min(teoretical)})")
        print(f"Argmin: {np.argmin(squeeze)*dt} (OAT: {np.argmin(teoretical)*0.01})")
    except FileNotFoundError:
        print(f"Min val: {np.min(squeeze)}")
        print(f"Argmin: {np.argmin(squeeze)*dt}")
    plt.semilogy(x,squeeze, label="sim", color='blue')
    plt.title(title)
    plt.legend()
    plt.title("Squeezing, " + title)
    plt.savefig(dir + "/squeeze.png",dpi=600)
    plt.clf()

    plt.plot(x,Cas)
    plt.title("Casimir, " + title)
    plt.savefig(dir + "/casimir.png",dpi=600)
    plt.clf()

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))

    for i in range(3):
        axes[i].plot(x,S[:,i])
    fig.suptitle("Spin, " + title)
    plt.savefig(dir + "/spin.png",dpi=600)
    plt.clf()

    fig2, axes2 = plt.subplots(3, 3, figsize=(12, 12))

    for i in range(3):
        for j in range(3):
            axes2[i,j].plot(x,cov[:,i,j])
    fig2.suptitle("Covariance, " + title)
    plt.savefig(dir + "/cov.png",dpi=600)
    plt.clf()



if __name__ == "__main__":
    main()