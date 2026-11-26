import numpy as np
from scipy.linalg import expm
import sys, os

s = float(sys.argv[1].replace(',', '.'))
D = int(2*s + 1)
size = D**2 - 1
n_t = int(1e4)
N = None
pow = None
Lambda = None
f = None

def chop(x, tol=1e-10):
    x = np.asarray(x)
    return np.where(np.abs(x) < tol, 0, x)

def alpha(n,m):
    return n**2 + 2*(m-n) - 2

def beta(n,m):
    return n**2 + 2*(m-n) -1

def gamma(n):
    return n**2 - 2

def commutator(A,B):
    return np.matmul(A,B) - np.matmul(B,A)

def anticommutator(A,B):
    return np.matmul(A,B) + np.matmul(B,A)

def even_permutations(a,b,c):
    return [(a,b,c), (c,a,b), (b,c,a)]

def odd_permutations(a,b,c):
    return [(b,a,c), (a,c,b), (c,b,a)]

def permutations(a,b,c):
    return [(a,b,c), (c,a,b), (b,c,a), (b,a,c), (a,c,b), (c,b,a)]

def chop(arr, tolerance=1e-10):
    return np.where(np.isclose(arr, 0, atol=tolerance), 0, arr)

def set_antisymmetric(F, a, b, c, value):
    for perm in even_permutations(a, b, c):
        F[perm] = value
    for perm in odd_permutations(a, b, c):
        F[perm] = -value

def set_symmetric(D,a,b,c,value):
    for perm in permutations(a,b,c):
        D[perm] = value

def Gramm_Schmidt(vectors):
    i = 0
    results = np.zeros((size, size))
    for k in range(len(vectors)):
        w = vectors[k] - sum(np.dot(results[j], vectors[k]) * results[j] for j in range(i))
        if np.linalg.norm(w) > 1e-12:
            results[i] = w / np.linalg.norm(w)
            i+=1
    return chop(results)

def gell_mann_matrices(s):

    Lambda = np.zeros((size,D,D), dtype=complex)
    #Canonical form
    for n in range (2,D+1):
        Lambda[gamma(n),n-1,n-1] = -(n-1)*np.sqrt(2/(n-1)/(n))   
        for m in range (1,n):
            Lambda[alpha(n,m),n-1,m-1] = 1
            Lambda[alpha(n,m),m-1,n-1] = 1
            Lambda[beta(n,m),m-1,n-1] = -1.j
            Lambda[beta(n,m),n-1,m-1] = 1.j
            Lambda[gamma(n),m-1,m-1] = np.sqrt(2/(n-1)/(n))
 
    #Orthogonalisation such Sx, Sy, Sz ∈ GGM's
    coeff = np.zeros((size+3,size))
    #Decopmosition of spin matrices into GGM's
    for i in range(1,D):
        coeff[0, alpha(i+1,i)] = 1/2 * np.sqrt((D-i)*i)
        coeff[1, beta(i+1,i)] = 1/2 * np.sqrt((D-i)*i)
        coeff[2, gamma(i+1)] = 1/2 * np.sqrt(i*(i+1)/2)

    coeff[3:] = np.identity(size)

    transform = np.sqrt(s*(s+1)*(2*s+1)/6) * Gramm_Schmidt(coeff)

    np.save(f"{s}/transformation.npy",transform)

    Lambda = np.tensordot(transform, Lambda, axes=(1, 0))

    return chop(Lambda)

def test_lambdas():

    T = np.zeros((size,size))

    for a in range(size):
        for b in range(size):
            val = np.trace(np.matmul(Lambda[a], Lambda[b]))
            if val > 1e-12:
                T[a,b] = val.real
    print(T)

def anti_symmetric_structure_constant(s):
    Lambda = gell_mann_matrices(s)
    D = int(2*s + 1)
    size = D**2 - 1
    f = np.zeros((size,size,size))

    for a in range(0,size):
        for b in range(a,size):
            for c in range(b,size):
                val = np.trace(np.matmul(commutator(Lambda[a],Lambda[b]),Lambda[c]))/4j

                set_antisymmetric(f, a,b,c, val.real)
    
    return chop(f)

    for n in range(2,D+1):
        for k in range(2,n):
            for m in range (1,min(k,n)):
                set_antisymmetric(f, alpha(n,m), alpha(n,k), beta(k,m), 0.5)
                set_antisymmetric(f, alpha(k,m), alpha(n,k), beta(n,m), 0.5)
                set_antisymmetric(f, alpha(k,m), alpha(n,m), beta(n,k), 0.5)
                set_antisymmetric(f, beta(k,m), beta(n,m), beta(n,k), 0.5)
        for m in range (1,n):
            set_antisymmetric(f, alpha(n,m), beta(n,m), gamma(m), -np.sqrt((m-1)/2/m))
            set_antisymmetric(f, alpha(n,m), beta(n,m), gamma(n), np.sqrt(n/2/(n-1)))
            for k in range(m+1,n):
                set_antisymmetric(f, alpha(n,m), beta(n,m), gamma(k),np.sqrt(1/2/k/(k-1)))
    
    return f

def symmetric_structure_constant():
    d = np.zeros((size,size,size))

    for a in range(0,size):
        for b in range(a,size):
            for c in range(b,size):
                val = np.trace(np.matmul(anticommutator(Lambda[a],Lambda[b]),Lambda[c]))/4j

                set_antisymmetric(d, a,b,c, val.real)
    
    return chop(d)

    for n in range(D*D):
        set_symmetric(d,0,n,n,2) 

    for n in range(2,D+1):
        for m in range(2,n):
            for k in range (1,min(m,n)):
                set_symmetric(d, alpha(n,m), beta(m,k), beta(n,k), 0.5)
                set_symmetric(d, alpha(m,k), alpha(n,m), alpha(n,k), 0.5)
                set_symmetric(d, alpha(m,k), beta(n,m), beta(n,k), 0.5)
                set_symmetric(d, alpha(n,k), beta(n,m), beta(m,k), -0.5)

        for m in range (1,n):

            set_symmetric(d, alpha(n,m), alpha(n,m), gamma(m), -np.sqrt((m-1)/2/m))
            set_symmetric(d, beta(n,m), beta(n,m), gamma(m), -np.sqrt((m-1)/2/m))

            set_symmetric(d, alpha(n,m), alpha(n,m), gamma(n), (2-n)/np.sqrt(2*n*(n-1)))
            set_symmetric(d, beta(n,m), beta(n,m), gamma(n), (2-n)/np.sqrt(2*n*(n-1)))

            for k in range(m+1,n):
                set_symmetric(d, alpha(n,m), alpha(n,m), gamma(k),np.sqrt(1/2/k/(k-1)))
                set_symmetric(d, beta(n,m), beta(n,m), gamma(k),np.sqrt(1/2/k/(k-1)))

            for k in range(n+1,D+1):
                set_symmetric(d, alpha(n,m), alpha(n,m), gamma(k),np.sqrt(2/k/(k-1)))
                set_symmetric(d, beta(n,m), beta(n,m), gamma(k),np.sqrt(2/k/(k-1)))

        set_symmetric(d, gamma(n), gamma(n), gamma(n),(2-n)*np.sqrt(2/n/(n-1)))
        for k in range(2,n):
            set_symmetric(d, gamma(n), gamma(k), gamma(k),np.sqrt(2/n/(n-1)))
    
    return d

def initial_distribution(x,s):
    
    distribution = np.zeros((size,D,2))
    Lambda = gell_mann_matrices(s)
    for i in range(size):

        eigenvalues, eigenvectors = np.linalg.eig(Lambda[i])

        for j in range(D):
            v = eigenvectors[:,j]/np.linalg.norm(eigenvectors[:,j])
            distribution[i,j,:] = [eigenvalues[j].real, abs(np.dot(v,x))**2]

    return chop(distribution)

def initial_state(s_param):
    D = int(2*s_param + 1)
    x = np.zeros(D)
    x[0] = 1
    Lambda = gell_mann_matrices(s_param)

    Exp = expm(-1j*Lambda[1]*np.pi/2)

    x = np.dot(Exp,x).real

    return x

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


def initial_trajectories(distribution, N):
    '''
        Assign ensamble of values for each of GM
    '''
    trajectories = np.zeros((n_t, size))
    for j in range(size):
        trajectories[:,j] = configuration(n_t, N, distribution[j])
    return trajectories


def prepare_essentials(s):
    dir = str(s)

    try:
        os.mkdir(dir)
    except FileExistsError:
        pass
    
    try:
        Lambda = np.load(f"{dir}/gellmann.npy")
        f = np.load(f"{dir}/structure_constant.npy")
    except Exception:
        Lambda = gell_mann_matrices(s)
        f = anti_symmetric_structure_constant(s)
        np.save(f"{dir}/gellmann.npy", Lambda)
        np.save(f"{dir}/structure_constant.npy", f)
        pass

    dir = dir + "/trajectories"

    try:
        os.mkdir(dir)
    except FileExistsError:
        pass

    trajectories = None

    try:
        trajectories = np.load(f"{dir}/{pow}.npy")
    except Exception:
        distribution = None
        try:
            distribution = np.load(f"{dir}/distribution.npy")
        except Exception:
            x = initial_state(s)
            distribution = initial_distribution(x,s)
            np.save(f"{dir}/distribution.npy", distribution)
