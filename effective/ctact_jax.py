import os
# Force JAX to run cleanly as a pure multi-core CPU library, avoiding CUDA checks
os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np
import jax
import jax.numpy as jnp
from tqdm import tqdm
import matplotlib.pyplot as plt
import sys
from scipy.special import comb

# Enable 64-bit precision (critical for differential equation tracking)
jax.config.update("jax_enable_x64", True)

if len(sys.argv) != 4:
    print("Usage: python dtwa.py <s_param> <log10(N)> <q>")
    sys.exit(1)

name = 'CTACT'

s_param = float(sys.argv[1].replace(',', '.'))
pow_val = float(sys.argv[2].replace(',', '.'))
q = float(sys.argv[3].replace(',', '.'))
D = int(2*s_param + 1)
n_t = int(1e4)
N = int(10**pow_val)
T = 2*int(1.10*pow_val/s_param/q)
NT = int(1e5)
dt = T/NT

chi = q*(2*s_param-1)/(2*s_param*N-1)

def initial_distribution():
    distribution = np.zeros((3,D,2))
    distribution[0] = np.array([[m, 1 if m == s_param else 0] for m in np.arange(-s_param, s_param+1)])
    distribution[1] = np.array([[m, (1/2)**(2*s_param) * comb(2*s_param,s_param+m)] for m in np.arange(-s_param,s_param+1)])
    distribution[2] = np.array([[m, (1/2)**(2*s_param) * comb(2*s_param,s_param+m)] for m in np.arange(-s_param,s_param+1)])
    return distribution

def configuration(n_t, N, distribution):
    D_dim = distribution.shape[0]  
    proportions = distribution[:, 1]
    
    counts = np.floor(proportions * n_t).astype(int)
    diff = n_t - np.sum(counts)

    if diff > 0:
        residuals = proportions * n_t - counts
        indices = np.argsort(-residuals)
        for i in range(diff):
            counts[indices[i]] += 1

    array = []
    for i in range(D_dim):
        array.extend([distribution[i, 0]] * counts[i])

    result = np.zeros_like(array)
    for _ in range(N):
        result += np.random.permutation(array)
    return result

def initial_trajectories(distribution):
    trajectories = np.zeros((n_t, 3))
    trajectories[:,0] = np.full(n_t, s_param*N)
    trajectories[:,1] = configuration(n_t, N, distribution[1])
    trajectories[:,2] = configuration(n_t, N, distribution[2])
    return trajectories


@jax.jit
def dH_jax(l):
    return 2.0 * chi * jnp.array([-2.0 * l[1] * l[2], l[0] * l[2], l[0] * l[1]])

@jax.jit
def single_trajectory_simulation(init_s):
    ''' Simulates one trajectory using lax.scan, outputting metrics directly to save memory '''
    def rk4_step(state, _):
        k1 = dH_jax(state)
        k2 = dH_jax(state + 0.5 * dt * k1)
        k3 = dH_jax(state + 0.5 * dt * k2)
        k4 = dH_jax(state + dt * k3)
        state_next = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        
        # Calculate intermediate step observables on the fly
        e = chi * jnp.sum(state_next * state_next)
        cov_item = jnp.outer(state_next, state_next)
        
        return state_next, (state_next, e, cov_item)

    # Initial values at t=0
    e_0 = chi * jnp.sum(init_s * init_s)
    cov_0 = jnp.outer(init_s, init_s)
    
    # Run the loop entirely inside native machine code
    _, (s_hist, e_hist, cov_hist) = jax.lax.scan(rk4_step, init_s, None, length=NT-1)
    
    # Merge initial frames with histories
    s_full = jnp.vstack([init_s[jnp.newaxis, :], s_hist])
    e_full = jnp.concatenate([jnp.array([e_0]), e_hist])
    cov_full = jnp.vstack([cov_0[jnp.newaxis, :, :], cov_hist])
    
    return s_full, e_full, cov_full

# Vectorize execution over an entire mini-batch via XLA parallelization
batch_solver = jax.jit(jax.vmap(single_trajectory_simulation))


def main():

    dir_path = name + f'/{s_param}/{q}/s={s_param} N=10^{pow_val} q={q} n_t={n_t} T={T}'
    os.makedirs(dir_path, exist_ok=True)

    try:
        trajectories_np = np.load(f"trajectories/{s_param}/{n_t}/{pow_val}.npy")
    except Exception:
        distribution = initial_distribution()
        trajectories_np = initial_trajectories(distribution)
        os.makedirs(f"trajectories/{s_param}/{n_t}", exist_ok=True)
        np.save(f"trajectories/{s_param}/{n_t}/{pow_val}.npy", trajectories_np)

    trajectories = jnp.array(trajectories_np)

    # Prepare reduction sum buffers
    S_sum = jnp.zeros((NT, 3))
    E_sum = jnp.zeros(NT)
    cov_sum = jnp.zeros((NT, 3, 3))

    # Memory batching setup to cleanly cycle through RAM
    batch_size = 200  
    num_batches = n_t // batch_size
    
    #print(f"Running JAX Ising model across {num_batches} memory-isolated blocks...")
    for b in tqdm(range(num_batches)):
        start_idx = b * batch_size
        end_idx = start_idx + batch_size
        
        # Parallel solve a batch of 200 trajectories across CPU threads
        b_s, b_e, b_cov = batch_solver(trajectories[start_idx:end_idx])
        
        # Aggregate totals seamlessly without mutex locks
        S_sum += jnp.sum(b_s, axis=0)
        E_sum += jnp.sum(b_e, axis=0)
        cov_sum += jnp.sum(b_cov, axis=0)

    S2_avg = np.trace(np.array(cov_sum / n_t), axis1=1, axis2=2)

    x = np.linspace(0, T, NT)
    title = f'N=10^{pow_val} q={q}'

    S = np.array(S_sum / n_t)
    E = np.array(E_sum / E_sum[0])
    S2_avg = np.array(S2_avg / S2_avg[0])
    cov = np.array(cov_sum / n_t)
    np.save(dir_path + "/products.npy", cov)

    fig2, axes2 = plt.subplots(3, 3, figsize=(12, 12))
    for i in range(3):
        for j in range(3):
            axes2[i, j].plot(x, cov[:, i, j])
    fig2.suptitle("Products, " + title)
    plt.savefig(dir_path + "/products.png", dpi=600)
    plt.clf()

    cov -= S[:, :, np.newaxis] * S[:, np.newaxis, :]

    np.save(dir_path + "/S.npy", S)
    np.save(dir_path + "/S2.npy", S2_avg)
    np.save(dir_path + "/E.npy", E)
    np.save(dir_path + "/cov.npy", cov)

    plt.figure(figsize=(12, 5))
    plt.title("Energy, " + title)
    plt.plot(x, E)
    plt.savefig(dir_path + "/energy.png", dpi=600)
    plt.clf()

    plt.figure(figsize=(12, 5))
    plt.title("S^2, " + title)
    plt.plot(x, S2_avg)
    plt.savefig(dir_path + "/S2.png", dpi=600)
    plt.clf()

    '''eigenvalues, _ = np.linalg.eig(cov[:, 1:, 1:])
    emin = np.amin(eigenvalues, axis=1)
    squeeze = 2 * emin * N * s_param / np.linalg.norm(S, axis=1)**2'''
    eigenvalues, _ = jnp.linalg.eig(cov[:, 1:,1:])
    emin = jnp.min(eigenvalues.real, axis=1)
    denom = jnp.sum(S * S, axis=1)
    squeeze = 2.0 * emin * N * s_param / denom
    print("Min val: " + str(np.min(squeeze)))
    print("Argmin: " + str(np.argmin(squeeze) * dt))
    np.save(dir_path + "/squeeze.npy", squeeze)

    plt.figure(figsize=(12, 5))
    plt.title("denom, " + title)
    plt.plot(x, denom)
    plt.savefig(dir_path + "/denom.png", dpi=600)
    plt.clf()
    
    plt.figure(figsize=(12, 5))
    plt.semilogy(x, squeeze, label=name)
    plt.title("Squeezing, " + title)
    plt.ylim(top=1)
    plt.savefig(dir_path + "/squeeze.png", dpi=600)
    plt.clf()

    def f(x):
        return s_param*N*np.cos(2*N*chi*x)

    y = f(x)

    plt.plot(x,S[:,0], label="sim", color='blue')
    plt.plot(x,y, label="theory", color='orange')
    plt.title("Cmp, " + title)
    plt.legend()
    plt.savefig(dir_path + "/cmp.png",dpi=600)
    plt.clf()

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    for i in range(3):
        axes[i].plot(x, S[:, i])
    fig.suptitle("Spin, " + title)
    plt.savefig(dir_path + "/spin.png", dpi=600)
    plt.clf()

    fig2, axes2 = plt.subplots(3, 3, figsize=(12, 12))
    for i in range(3):
        for j in range(3):
            axes2[i, j].plot(x, cov[:, i, j])
    fig2.suptitle("Covariance, " + title)
    plt.savefig(dir_path + "/cov.png", dpi=600)
    plt.clf()


if __name__ == "__main__":
    main()