import os
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np
import jax
import jax.numpy as jnp
from tqdm import tqdm
import matplotlib.pyplot as plt
import sys
from coefficients import contact, fCTACT, Zeeman2
from matrices import initial_state, initial_distribution, initial_trajectories
jax.config.update("jax_enable_x64", True)

if len(sys.argv) != 7:
    print("Usage: python dtwa.py <s> <log10(N)> <q> <n_t> <T> <name>")
    sys.exit(1)

s_param = float(sys.argv[1].replace(',', '.'))
pow_val = float(sys.argv[2].replace(',', '.'))
q = float(sys.argv[3].replace(',', '.'))
n_t = int(float(sys.argv[4].replace(',', '.')))
T = int(sys.argv[5].replace(',', '.'))
name = sys.argv[6]

D = int(2 * s_param + 1)
size = D**2 - 1
N = int(10**pow_val)
chi = 1 / N
NT = int(1e4)
dt = T/NT

interaction = None
if name == 'CTACT':
    interaction = fCTACT(s_param)
elif name == 'OAT':
    interaction = Zeeman2(s_param)
else:
    raise Exception("Wrong name, allowed CTACT or OAT") 
    exit(1)


contact = contact(s_param)
contact_sym = contact + contact.T

interaction_indices = jnp.array([i for i, v in interaction], dtype=jnp.int32)
interaction_values = jnp.array([v for i, v in interaction], dtype=jnp.float64)

f_np = np.load(f"{s_param}/structure_constant.npy")
f_sub = jnp.array(f_np[:, :3, :])
f_trun = jnp.array(f_np[:, interaction_indices, :])
f = jnp.array(f_np)

@jax.jit
def dH_contact(l):

    dot1 = 0.5*jnp.einsum('ijk,k->ij', f_sub, l)
    term1 = -2 * chi * jnp.sum(dot1 * l[:3], axis=1)

    l_sym = jnp.dot(contact_sym, l)
    term2 = -2 * chi * jnp.einsum('ijk,j,k->i', f, l_sym, l)

    dot3 = jnp.einsum('ijk,k->ij', f_trun, l)
    term3 = -q * jnp.sum(dot3 * interaction_values, axis=1)

    return term1 + term2 + term3

@jax.jit
def dH(l):

    dot1 = 0.5*jnp.einsum('ijk,k->ij', f_sub, l)
    term1 = -2 * chi * jnp.sum(dot1 * l[:3], axis=1)

    dot3 = jnp.einsum('ijk,k->ij', f_trun, l)
    term3 = -q * jnp.sum(dot3 * interaction_values, axis=1)

    return term1 + term3

@jax.jit
def single_trajectory_simulation(init_l):
    ''' Evaluates a single trajectory step-by-step, emitting only target metrics '''
    def rk4_step(l, _):
        k1 = dH(l)
        k2 = dH(l + 0.5 * dt * k1)
        k3 = dH(l + 0.5 * dt * k2)
        k4 = dH(l + dt * k3)
        l_next = l + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        
        s = l_next[:3]
        e = -chi * jnp.sum(s * s) - q * jnp.sum(l_next[interaction_indices] * interaction_values)
        ca = jnp.sum(l_next * l_next)
        cov_item = jnp.outer(s, s)
        
        return l_next, (s, e, ca, cov_item)

    def rk4_contact_step(l, _):
        k1 = dH_contact(l)
        k2 = dH_contact(l + 0.5 * dt * k1)
        k3 = dH_contact(l + 0.5 * dt * k2)
        k4 = dH_contact(l + dt * k3)
        l_next = l + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        
        s = l_next[:3]
        e = -chi * jnp.sum(s * s) - q * jnp.sum(l_next[interaction_indices] * interaction_values)
        ca = jnp.sum(l_next * l_next)
        cov_item = jnp.outer(s, s)
        
        return l_next, (s, e, ca, cov_item)

    # Compute initial states
    s_0 = init_l[:3]
    e_0 = -chi * jnp.sum(s_0 * s_0) - q * jnp.sum(init_l[interaction_indices] * interaction_values)
    ca_0 = jnp.sum(init_l * init_l)
    cov_0 = jnp.outer(s_0, s_0)
    
    # Fast compiled scan loop over time steps
    if s_param == 1 or s_param > 3:
        _, (s_hist, e_hist, ca_hist, cov_hist) = jax.lax.scan(rk4_step, init_l, None, length=NT-1)
    else:
        _, (s_hist, e_hist, ca_hist, cov_hist) = jax.lax.scan(rk4_contact_step, init_l, None, length=NT-1)
    
    # Prepend initial state metrics
    s_full = jnp.vstack([s_0[jnp.newaxis, :], s_hist])
    e_full = jnp.concatenate([jnp.array([e_0]), e_hist])
    ca_full = jnp.concatenate([jnp.array([ca_0]), ca_hist])
    cov_full = jnp.vstack([cov_0[jnp.newaxis, :, :], cov_hist])
    
    return s_full, e_full, ca_full, cov_full

# Vectorize execution over an entire mini-batch
batch_solver = jax.jit(jax.vmap(single_trajectory_simulation))

def main():
    trajectories_np = None
    try:
        trajectories_np = np.load(f"{s_param}/trajectories/{n_t}/{pow_val}.npy")
    except Exception:
        state = initial_state(s_param)
        distibution = initial_distribution(state,s_param)
        trajectories_np = initial_trajectories(distibution, N)

    trajectories = jnp.array(trajectories_np)

    for d in [f"{name}", f"{name}/{s_param}", f"{name}/{s_param}/{q}", f"{name}/{s_param}/{q}/N=10^{pow_val} q={q} n_t={n_t} T={T}"]:
        if not os.path.exists(d): os.mkdir(d)
    output_dir = f"{name}/{s_param}/{q}/N=10^{pow_val} q={q} n_t={n_t} T={T}"

    # Global Accumulators (Initial allocation)
    S_sum = jnp.zeros((NT, 3))
    E_sum = jnp.zeros(NT)
    Cas_sum = jnp.zeros(NT)
    cov_sum = jnp.zeros((NT, 3, 3))

    # Memory-safe execution in mini-batches
    batch_size = 200  
    num_batches = n_t // batch_size
    
    #print(f"Starting JAX-accelerated simulation across {num_batches} memory-isolated blocks...")
    for b in tqdm(range(num_batches)):
        start_idx = b * batch_size
        end_idx = start_idx + batch_size
        
        # Pull batch to GPU/CPU accelerated workspace
        b_s, b_e, b_ca, b_cov = batch_solver(trajectories[start_idx:end_idx])
        
        # Accumulate sums globally across all trajectories
        S_sum += jnp.sum(b_s, axis=0)
        E_sum += jnp.sum(b_e, axis=0)
        Cas_sum += jnp.sum(b_ca, axis=0)
        cov_sum += jnp.sum(b_cov, axis=0)

    # Compute Final Global Averages
    S = np.array(S_sum / n_t)
    E = np.array(E_sum / E_sum[0])
    cov = np.array(cov_sum / n_t)
    cov -= S[:, :, np.newaxis] * S[:, np.newaxis, :]
    Cas = np.array(Cas_sum / Cas_sum[0])

    # --- Save Data and Generate Plots (Identical to your legacy script) ---
    np.save(output_dir + "/S.npy", S)
    np.save(output_dir + "/E.npy", E)
    np.save(output_dir + "/cov.npy", cov)
    np.save(output_dir + "/casimir.npy", Cas)

    x = np.linspace(0, T, NT)
    title = f'N=10^{pow_val} q={q}'

    plt.figure(figsize=(12, 5))
    plt.title("Energy, " + title)
    plt.plot(x, E)
    plt.savefig(output_dir + "/energy.png", dpi=600)
    plt.clf()

    eigenvalues, _ = jnp.linalg.eig(cov[:, 1:, 1:])
    emin = jnp.min(eigenvalues.real, axis=1)
    denom = jnp.sum(S * S, axis=1)
    squeeze = 2.0 * emin * N * s_param / denom
    np.save(output_dir + "/squeeze.npy", squeeze)
    
    print(f"Min val: {np.min(squeeze)}")
    print(f"Argmin: {np.argmin(squeeze)*dt}")
        
    plt.semilogy(x, squeeze, label="sim", color='blue')
    plt.title("Squeezing, " + title)
    plt.legend()
    plt.ylim(top=1)
    plt.savefig(output_dir + "/squeeze.png", dpi=600)
    plt.clf()

    plt.plot(x, Cas)
    plt.title("Casimir, " + title)
    plt.savefig(output_dir + "/casimir.png", dpi=600)
    plt.clf()

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    for i in range(3):
        axes[i].plot(x, S[:, i])
    fig.suptitle("Spin, " + title)
    plt.savefig(output_dir + "/spin.png", dpi=600)
    plt.clf()

    fig2, axes2 = plt.subplots(3, 3, figsize=(12, 12))
    for i in range(3):
        for j in range(3):
            axes2[i, j].plot(x, cov[:, i, j])
    fig2.suptitle("Covariance, " + title)
    plt.savefig(output_dir + "/cov.png", dpi=600)
    plt.clf()

if __name__ == "__main__":
    main()