import numpy as np
from sympy.physics.quantum.cg import CG
from sympy import S
import sympy as sp
import sys
from matrices import prepare_essentials


s = float(sys.argv[1].replace(',', '.'))
D = int(2*s+1)
size = D**2-1

def alpha(n,m):
    return n**2 + 2*(m-n) - 2

def beta(n,m):
    return n**2 + 2*(m-n) - 1

def gamma(n):
    return n**2 - 2

def chop(arr, tol=1e-12):
    arr = np.asarray(arr)
    out = arr.copy()
    mask = np.abs(out) < tol
    out[mask] = 0
    return out

def occupation(m):
    k = int(m+s)
    arr = np.zeros(size,dtype=complex)

    for t in range(k+2,D+1):
        arr[gamma(t)] =  1/np.sqrt(2*t*(t-1))
    if k == 0:
        arr[gamma(2)] = 1/2
    else:
        arr[gamma(k+1)] = - np.sqrt(k/2/(k+1))
    if k == 1:
        arr[gamma(2)] = -1/2
    
    return arr

def Sarrow(m1,m2):
    if m1 == m2:
        return occupation(m1)
    i = int(min(m1,m2) + s) + 1
    j = int(max(m1,m2) + s) + 1
    arr = np.zeros(size,dtype=complex)
    arr[beta(j,i)] = (1j/2) if m1 > m2 else (-1j/2) 
    arr[alpha(j,i)] = 1/2
    return arr

def CGM_coeff(F,M, m1, m2, m1p, m2p):
    if m2 > s or m2 < -s or m2p > s or m2p > s:
        return 0
    if M != m1p + m2p or M != m1 + m2:
        return 0
    if abs(M) > F:
        return 0
    if not (0 <= F <= 2*s):
        return 0
    
    return (
        float(CG(S(s), S(m1), S(s), S(m2), S(F), S(M)).doit() *
        CG(S(s), S(m1p), S(s), S(m2p), S(F), S(M)).doit())
    )

def AAFM(F,M):
    result = np.zeros((size,size),dtype=complex)
    m_vals = np.arange(-s, s + 1, 1)
    for m1 in m_vals:
        for m2 in m_vals:
            for m1p in m_vals:
                for m2p in m_vals:

                    coeff = CGM_coeff(F,M, m1, m2, m1p, m2p)
                    if coeff == 0:
                        continue
                    result += coeff * np.outer(Sarrow(m2p, m1), Sarrow(m1p, m2))
    return result

def AAF(F):
    result = np.zeros((size,size),dtype=complex)
    for M in np.arange(-F, F + 1, 1):
        result += AAFM(F,M)
    return result

def load_transform_safely(s_param):
    try:
        transformation = np.load(f"{s_param}/transformation.npy")
        return transformation
    except Exception:
        prepare_essentials(s_param)
        transformation = np.load(f"{s_param}/transformation.npy")
        return transformation


def contact(s_param):
    c2 = np.array([(3 - 7 * 3.51/6.95)])
    c3 = np.array([-188/45,-80/9])

    result = np.zeros((size,size),dtype=complex)
    m_vals = np.arange(-s, s + 1, 1)
    
    if s_param == 2.0:
        for i in np.arange(0,s-1,1):
            result += c2[int(i)]* AAF(2*i)
    if s_param == 3.0:
        for i in np.arange(0,s-1,1):
            result += c3[int(i)]* AAF(2*i)

    canonical = 0.5 * chop(result.real)

    transformation = load_transform_safely(s_param)
    result = chop(transformation @ canonical @ transformation.T / (s_param*(s_param+1)*(2*s_param+1)/6)**2)

    return result

def ctact_matrix(s_param):
    m = np.linspace(s_param, -s_param, D)
    Sz = np.diag(m)

    m_lower = m[1:]
    s_plus_diag = np.sqrt(s_param * (s_param + 1) - m_lower * (m_lower + 1))
    S_plus = np.diag(s_plus_diag, k=1)
    S_minus = S_plus.conj().T

    Sx = 0.5 * (S_plus + S_minus)
    Sy = -0.5j * (S_plus - S_minus)

    return (Sz@Sz - Sy@Sy).real

def fCTACT(s_param):
    matrix = ctact_matrix(s_param)
    canonical = sum(
    matrix[i, j] * Sarrow(i - s_param, j - s_param)
    for i in range(0, D)
    for j in range(0,D)).real
    transformation = load_transform_safely(s_param)
    CTACT_raw = chop(np.dot(transformation, canonical) / (s_param * (s_param + 1) * (2 * s_param + 1) / 6))
    indices = np.nonzero(CTACT_raw)[0]
    values = CTACT_raw[indices]
    return list(zip(indices, values))


def Zeeman2(s_param):
    canonical = np.zeros(size)
    for k in range(2,D+1):
        canonical[k**2-2] = -1/6*(4*k-6*s_param-5)*np.sqrt(k*(k-1)/2)
    transformation = load_transform_safely(s_param)
    Z = chop(np.dot(transformation,canonical) / (s_param*(s_param+1)*(2*s_param+1)/6))
    indices = np.nonzero(Z)[0]
    values = Z[indices]
    sparse = list(zip(indices,values))
    return sparse