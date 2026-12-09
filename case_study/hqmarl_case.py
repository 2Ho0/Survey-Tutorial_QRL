"""Case study for the hybrid QMARL tutorial (running example).

Running example: two access points (APs) share two channels. In each slot, AP i
privately observes a traffic flag x_i in {0, 1} (1 = URLLC traffic that must be
protected), drawn i.i.d. with P(x_i = 1) = q, and picks a channel a_i in {0, 1}
without exchanging messages within the slot. The team reward is

    r = 1  if  a_1 XOR a_2 == (x_1 OR x_2),  else 0,

i.e., the APs should share one channel (leaving the other channel free) unless at
least one of them carries URLLC traffic, in which case they must use different
channels. This is the CHSH game up to a local relabeling of outputs, so any
classical strategy (with or without shared randomness) wins with probability at
most 3/4 at q = 1/2, and a strategy that measures a shared maximally entangled
pair wins with probability up to cos^2(pi/8).

Boundary placements compared (all trained with a centralized critic, i.e., CTDE):
  CA-CC : classical softmax actors, classical tabular critic
  CA-QC : classical softmax actors, PQC critic (4 qubits, hardware-efficient layers)
  QA-CC : unentangled PQC actors (each AP owns one qubit in |0>), classical critic
  QA-QC : unentangled PQC actors, PQC critic
  EA-CC : entanglement-assisted PQC actors (the APs share a two-qubit Werner state
          with visibility v), classical critic

Quantum circuits are simulated exactly with NumPy (density matrices for the actors,
unitaries for the critic). Finite-shot estimates are drawn from the exact Born
probabilities. Every circuit evaluation and every shot is counted. The PQC critic
counts only what a QPU would have to run: the parameter-shift rule is applied to the
angles inside the light cone of the measured qubit (11 of 16 for two layers, see
critic_active_mask), and the critic output for the loss is the value of the sampled
joint action, which is one of the four joint-action values already evaluated.

Usage: python -I hqmarl_case.py --out results   (writes JSON files to the folder)
"""
import argparse
import json
import os
import platform
import time

import numpy as np

# ----------------------------------------------------------------------------
# Game definition. Inputs and joint actions are indexed as 2*first + second.
# ----------------------------------------------------------------------------
BIT1 = np.array([0, 0, 1, 1])
BIT2 = np.array([0, 1, 0, 1])


def reward_table():
    rt = np.zeros((4, 4))
    for xi in range(4):
        for ai in range(4):
            rt[xi, ai] = float((BIT1[ai] ^ BIT2[ai]) == (BIT1[xi] | BIT2[xi]))
    return rt


REWARD = reward_table()
SIGN = np.array([1.0 if (BIT1[i] | BIT2[i]) == 0 else -1.0 for i in range(4)])  # +1: "same channel" wins


def input_dist(q):
    p = np.array([1.0 - q, q])
    return np.array([p[BIT1[i]] * p[BIT2[i]] for i in range(4)])


def win_prob(policy, q):
    """Expected team reward per slot of a joint policy policy[xi, ai]."""
    return float(input_dist(q) @ (policy * REWARD).sum(axis=1))


# ----------------------------------------------------------------------------
# Theoretical values
# ----------------------------------------------------------------------------
def classical_value(q):
    """Best deterministic local strategy (shared randomness cannot do better)."""
    pi = input_dist(q)
    best, arg = -1.0, None
    for f1 in range(4):  # f(0) = bit 0, f(1) = bit 1
        for f2 in range(4):
            val = 0.0
            for xi in range(4):
                a1 = (f1 >> BIT1[xi]) & 1
                a2 = (f2 >> BIT2[xi]) & 1
                val += pi[xi] * REWARD[xi, 2 * a1 + a2]
            if val > best + 1e-12:
                best, arg = val, (f1, f2)
    return best, arg


def _xor_bias(vecs_u, vecs_v, pi):
    return sum(pi[xi] * SIGN[xi] * float(vecs_u[BIT1[xi]] @ vecs_v[BIT2[xi]]) for xi in range(4))


def quantum_value(q, dim=2, restarts=400, seed=0):
    """Quantum value of the XOR game (Tsirelson): 1/2 + 1/2 max sum pi s <u_x1, v_x2>.

    Unit vectors are optimized in R^dim from many random starts (dim = 2 suffices
    for two inputs per party; dim = 3 is used as a check)."""
    from scipy.optimize import minimize

    pi = input_dist(q)
    rng = np.random.default_rng(seed)

    def unpack(z):
        vs = []
        for k in range(4):
            w = z[k * dim:(k + 1) * dim]
            vs.append(w / np.linalg.norm(w))
        return vs[:2], vs[2:]

    def neg(z):
        u, v = unpack(z)
        return -_xor_bias(u, v, pi)

    best = -np.inf
    for _ in range(restarts):
        z0 = rng.normal(size=4 * dim)
        res = minimize(neg, z0, method="BFGS")
        best = max(best, -res.fun)
    return 0.5 + 0.5 * best


def werner_entangled_value(q, v):
    """Best value of the entanglement-assisted circuit family with Werner visibility v."""
    return 0.5 + v * (quantum_value(q) - 0.5)


# ----------------------------------------------------------------------------
# Quantum primitives
# ----------------------------------------------------------------------------
def ry(t):
    c, s = np.cos(t / 2.0), np.sin(t / 2.0)
    return np.array([[c, -s], [s, c]])


def rz(t):
    return np.array([[np.exp(-0.5j * t), 0.0], [0.0, np.exp(0.5j * t)]])


PHI_PLUS = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2.0)
RHO_00 = np.diag([1.0, 0.0, 0.0, 0.0])


def werner(v):
    return v * np.outer(PHI_PLUS, PHI_PLUS) + (1.0 - v) * np.eye(4) / 4.0


def actor_circuit_probs(rho, t1, t2):
    """Joint outcome distribution of RY(t1) x RY(t2) applied to rho, then Z measurements."""
    u = np.kron(ry(t1), ry(t2))
    out = u @ rho @ u.T
    p = np.clip(np.real(np.diag(out)), 0.0, None)
    return p / p.sum()


def quantum_policy(theta, rho):
    pol = np.zeros((4, 4))
    for xi in range(4):
        pol[xi] = actor_circuit_probs(rho, theta[0, BIT1[xi]], theta[1, BIT2[xi]])
    return pol


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def classical_policy(logit):
    pol = np.zeros((4, 4))
    for xi in range(4):
        p1 = sigmoid(logit[0, BIT1[xi]])
        p2 = sigmoid(logit[1, BIT2[xi]])
        pol[xi] = np.kron([1.0 - p1, p1], [1.0 - p2, p2])
    return pol


# ----------------------------------------------------------------------------
# PQC critic: 4 qubits (x1, x2, a1, a2) in computational-basis encoding,
# L layers of RY and RZ on every qubit followed by a CNOT ring, observable Z on
# qubit 0, Q = (1 + <Z_0>) / 2.
# ----------------------------------------------------------------------------
NQ = 4
DIM = 2 ** NQ


def _cnot(c, t):
    m = np.zeros((DIM, DIM))
    for b in range(DIM):
        bits = [(b >> (NQ - 1 - w)) & 1 for w in range(NQ)]
        if bits[c]:
            bits[t] ^= 1
        b2 = sum(bit << (NQ - 1 - w) for w, bit in enumerate(bits))
        m[b2, b] = 1.0
    return m


RING = _cnot(3, 0) @ _cnot(2, 3) @ _cnot(1, 2) @ _cnot(0, 1)
Z0 = np.kron(np.diag([1.0, -1.0]), np.eye(DIM // 2))


def critic_unitary(phi):
    u = np.eye(DIM, dtype=complex)
    for layer in phi:  # layer shape (NQ, 2)
        g = np.array([[1.0]], dtype=complex)
        for w in range(NQ):
            g = np.kron(g, rz(layer[w, 1]) @ ry(layer[w, 0]))
        u = RING @ g @ u
    return u


def critic_z0(phi):
    """<Z_0> for every computational-basis input (vector of length 16)."""
    u = critic_unitary(phi)
    return np.real(np.einsum("ij,jk,ki->i", u.conj().T, Z0, u))


def critic_index(xi, ai):
    return 4 * xi + ai  # wires (x1, x2, a1, a2), wire 0 most significant


def critic_active_mask(layers, trials=3, tol=1e-9):
    """Boolean mask of the critic angles that can change <Z_0> for some basis input.

    The last CNOT ring maps Z_0 to Z_1 Z_2 Z_3, which commutes with every R_Z of the
    last layer and acts trivially on wire 0, so those five angles of the last layer
    are idle. The mask is found numerically with its own random generator, so the
    training random stream is unchanged."""
    rng = np.random.default_rng(12345)
    shape = (layers, NQ, 2)
    mask = np.zeros(shape, dtype=bool)
    for _ in range(trials):
        phi = rng.uniform(0.0, 2.0 * np.pi, size=shape)
        z0 = critic_z0(phi)
        for k in np.ndindex(shape):
            p2 = phi.copy()
            p2[k] += rng.uniform(0.5, 2.5)
            if np.max(np.abs(critic_z0(p2) - z0)) > tol:
                mask[k] = True
    return mask


# ----------------------------------------------------------------------------
# Optimizer
# ----------------------------------------------------------------------------
class Adam:
    def __init__(self, shape, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.t = 0
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps

    def step(self, grad):
        """Return the ascent step for the given gradient."""
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad ** 2
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        return self.lr * mh / (np.sqrt(vh) + self.eps)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
SHIFT = np.pi / 2.0


def estimate_probs(p, shots, rng):
    if shots is None:
        return p
    return rng.multinomial(shots, p) / shots


def estimate_z(z, shots, rng):
    if shots is None:
        return z
    k = rng.binomial(shots, (1.0 - z) / 2.0)
    return 1.0 - 2.0 * k / shots


def train(actor, critic, q=0.5, v=1.0, shots=None, updates=600, batch=16, seed=0,
          lr_actor=0.05, lr_critic=0.05, beta=0.2, critic_layers=2, log_every=10):
    """Train one boundary placement. shots=None means exact expectation values."""
    rng = np.random.default_rng(seed)
    pi = input_dist(q)
    cnt = {"train_circuit_evals": 0, "train_shots": 0, "rollout_shots": 0,
           "rollout_entangled_pairs": 0, "train_entangled_pairs": 0}

    if actor in ("EA", "QA"):
        theta = rng.uniform(0.0, 2.0 * np.pi, size=(2, 2))
        rho = werner(v) if actor == "EA" else RHO_00
        opt_a = Adam(theta.shape, lr_actor)
    else:
        logit = rng.normal(0.0, 0.1, size=(2, 2))
        opt_a = Adam(logit.shape, lr_actor)

    if critic == "CC":
        qtab = np.full((4, 4), 0.5)
    else:
        phi = rng.uniform(0.0, 2.0 * np.pi, size=(critic_layers, NQ, 2))
        opt_c = Adam(phi.shape, lr_critic)
        mask = critic_active_mask(critic_layers)
        active = [k for k in np.ndindex(phi.shape) if mask[k]]
    n_critic_params = 0 if critic == "CC" else phi.size
    n_critic_active = 0 if critic == "CC" else len(active)

    def policy():
        return quantum_policy(theta, rho) if actor in ("EA", "QA") else classical_policy(logit)

    log = {"update": [], "win_prob": [], "train_circuit_evals": [], "train_shots": []}

    for upd in range(updates + 1):
        pol = policy()
        if upd % log_every == 0:
            log["update"].append(upd)
            log["win_prob"].append(win_prob(pol, q))
            log["train_circuit_evals"].append(cnt["train_circuit_evals"])
            log["train_shots"].append(cnt["train_shots"])
        if upd == updates:
            break

        # ---- rollout: B slots of decentralized decisions -------------------
        xs = rng.choice(4, size=batch, p=pi)
        acts = np.array([rng.choice(4, p=pol[xi]) for xi in xs])
        rews = REWARD[xs, acts]
        if actor in ("EA", "QA"):
            cnt["rollout_shots"] += 2 * batch  # one single-shot measurement per AP per slot
            if actor == "EA":
                cnt["rollout_entangled_pairs"] += batch

        # ---- critic --------------------------------------------------------
        if critic == "CC":
            for xi, ai, r in zip(xs, acts, rews):
                qtab[xi, ai] += beta * (r - qtab[xi, ai])
            qhat = qtab[xs]  # (B, 4) critic values used by the actor update
        else:
            # values for all joint actions of each sample (4 evaluations per sample)
            z_now = critic_z0(phi)
            qhat = np.zeros((batch, 4))
            for b, xi in enumerate(xs):
                for ai in range(4):
                    qhat[b, ai] = 0.5 * (1.0 + estimate_z(z_now[critic_index(xi, ai)], shots, rng))
            cnt["train_circuit_evals"] += 4 * batch
            cnt["train_shots"] += 4 * batch * (shots or 0)
            # MSE gradient by the parameter-shift rule on the active angles: 2 * n_active
            # evaluations per sample. The critic output for the loss is the value of the
            # sampled joint action, already among the four values above.
            grad = np.zeros_like(phi)
            q_fwd = qhat[np.arange(batch), acts]
            idx = np.array([critic_index(xi, ai) for xi, ai in zip(xs, acts)])
            for k in active:
                pp, pm = phi.copy(), phi.copy()
                pp[k] += SHIFT
                pm[k] -= SHIFT
                zp, zm = critic_z0(pp), critic_z0(pm)
                for b in range(batch):
                    dz = 0.5 * (estimate_z(zp[idx[b]], shots, rng) - estimate_z(zm[idx[b]], shots, rng))
                    grad[k] += -2.0 * (q_fwd[b] - rews[b]) * 0.5 * dz / batch  # ascent on -MSE
            cnt["train_circuit_evals"] += batch * 2 * n_critic_active
            cnt["train_shots"] += batch * 2 * n_critic_active * (shots or 0)
            phi += opt_c.step(grad)

        # ---- actor: all-actions policy gradient sum_a dP(a|x)/dtheta * Q(x, a) --
        if actor in ("EA", "QA"):
            grad = np.zeros_like(theta)
            for b, xi in enumerate(xs):
                x1, x2 = BIT1[xi], BIT2[xi]
                for agent, inp in ((0, x1), (1, x2)):
                    tp, tm = theta.copy(), theta.copy()
                    tp[agent, inp] += SHIFT
                    tm[agent, inp] -= SHIFT
                    pp = estimate_probs(actor_circuit_probs(rho, tp[0, x1], tp[1, x2]), shots, rng)
                    pm = estimate_probs(actor_circuit_probs(rho, tm[0, x1], tm[1, x2]), shots, rng)
                    dp = 0.5 * (pp - pm)
                    grad[agent, inp] += float(dp @ qhat[b]) / batch
            n_eval = 4 * batch  # two shifted circuits for each of the two active angles
            cnt["train_circuit_evals"] += n_eval
            cnt["train_shots"] += n_eval * (shots or 0)
            if actor == "EA":
                cnt["train_entangled_pairs"] += n_eval * (shots or 0)
            theta += opt_a.step(grad)
        else:
            grad = np.zeros_like(logit)
            for b, xi in enumerate(xs):
                x1, x2 = BIT1[xi], BIT2[xi]
                p1, p2 = sigmoid(logit[0, x1]), sigmoid(logit[1, x2])
                m1, m2 = np.array([1 - p1, p1]), np.array([1 - p2, p2])
                d1 = p1 * (1 - p1) * np.array([-1.0, 1.0])
                d2 = p2 * (1 - p2) * np.array([-1.0, 1.0])
                grad[0, x1] += float(np.kron(d1, m2) @ qhat[b]) / batch
                grad[1, x2] += float(np.kron(m1, d2) @ qhat[b]) / batch
            logit += opt_a.step(grad)

    result = {
        "actor": actor, "critic": critic, "q": q, "v": v, "shots": shots,
        "updates": updates, "batch": batch, "seed": seed, "lr_actor": lr_actor,
        "lr_critic": lr_critic, "beta": beta, "critic_layers": critic_layers,
        "n_actor_quantum_params": 4 if actor in ("EA", "QA") else 0,
        "n_actor_classical_params": 4 if actor == "CA" else 0,
        "n_critic_quantum_params": n_critic_params,
        "n_critic_active_params": n_critic_active,
        "final_win_prob": log["win_prob"][-1], "counters": cnt, "log": log,
    }
    if actor in ("EA", "QA"):
        result["final_theta"] = theta.tolist()
    else:
        result["final_logit"] = logit.tolist()
    return result


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------
def meta():
    import scipy
    return {"numpy": np.__version__, "scipy": scipy.__version__, "python": platform.python_version(),
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}


def summarize(vals):
    vals = np.asarray(vals, dtype=float)
    n = len(vals)
    mean = float(vals.mean())
    sd = float(vals.std(ddof=1)) if n > 1 else 0.0
    from scipy.stats import t as tdist
    half = float(tdist.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
    return {"n": n, "mean": mean, "sd": sd, "ci95_half": half, "min": float(vals.min()), "max": float(vals.max())}


def run_placements(out, seeds, updates):
    """Experiment 1: five placements at q = 1/2, v = 1, exact expectations."""
    res = {"meta": meta(), "seeds": seeds, "runs": {}}
    for actor, critic in (("CA", "CC"), ("CA", "QC"), ("QA", "CC"), ("QA", "QC"), ("EA", "CC")):
        name = f"{actor}-{critic}"
        runs = [train(actor, critic, q=0.5, v=1.0, shots=None, updates=updates, seed=s) for s in seeds]
        res["runs"][name] = {
            "summary": summarize([r["final_win_prob"] for r in runs]),
            "counters_per_run": runs[0]["counters"],
            "evals_per_update": runs[0]["counters"]["train_circuit_evals"] / updates,
            "updates": runs[0]["log"]["update"],
            "curves": [r["log"]["win_prob"] for r in runs],
            "params": {k: runs[0][k] for k in ("n_actor_quantum_params", "n_actor_classical_params",
                                               "n_critic_quantum_params", "n_critic_active_params",
                                               "batch", "lr_actor", "lr_critic", "beta", "critic_layers")},
        }
        print(name, res["runs"][name]["summary"], flush=True)
    json.dump(res, open(os.path.join(out, "exp1_placements.json"), "w"), indent=1)


def run_shots(out, seeds, updates, shot_list):
    """Experiment 2: entanglement-assisted actors with finite shots."""
    res = {"meta": meta(), "seeds": seeds, "runs": {}}
    for s_ in shot_list:
        runs = [train("EA", "CC", q=0.5, v=1.0, shots=s_, updates=updates, seed=s) for s in seeds]
        key = "exact" if s_ is None else str(s_)
        res["runs"][key] = {
            "shots": s_,
            "summary": summarize([r["final_win_prob"] for r in runs]),
            "counters_per_run": runs[0]["counters"],
            "updates": runs[0]["log"]["update"],
            "train_shots": runs[0]["log"]["train_shots"],
            "curves": [r["log"]["win_prob"] for r in runs],
        }
        print("shots", key, res["runs"][key]["summary"], flush=True)
    json.dump(res, open(os.path.join(out, "exp2_shots.json"), "w"), indent=1)


def run_visibility(out, seeds, updates, v_list):
    """Experiment 3: entanglement-assisted actors with a Werner state of visibility v."""
    qv = quantum_value(0.5)
    res = {"meta": meta(), "seeds": seeds, "classical_value": classical_value(0.5)[0],
           "quantum_value": qv, "runs": {}}
    for v in v_list:
        runs = [train("EA", "CC", q=0.5, v=v, shots=None, updates=updates, seed=s) for s in seeds]
        res["runs"][f"{v:.4f}"] = {"v": v, "theory": 0.5 + v * (qv - 0.5),
                                   "summary": summarize([r["final_win_prob"] for r in runs])}
        print("v", v, res["runs"][f"{v:.4f}"], flush=True)
    json.dump(res, open(os.path.join(out, "exp3_visibility.json"), "w"), indent=1)


def run_traffic(out, seeds, updates, q_list):
    """Experiment 4: URLLC probability q; classical and entanglement-assisted placements."""
    res = {"meta": meta(), "seeds": seeds, "runs": {}}
    for q in q_list:
        cv, carg = classical_value(q)
        qv2 = quantum_value(q, dim=2)
        qv3 = quantum_value(q, dim=3, restarts=200, seed=1)
        ca = [train("CA", "CC", q=q, v=1.0, shots=None, updates=updates, seed=s)["final_win_prob"] for s in seeds]
        ea = [train("EA", "CC", q=q, v=1.0, shots=None, updates=updates, seed=s)["final_win_prob"] for s in seeds]
        res["runs"][f"{q:.2f}"] = {"q": q, "classical_value": cv, "classical_strategy": carg,
                                   "quantum_value_dim2": qv2, "quantum_value_dim3": qv3,
                                   "CA-CC": summarize(ca), "EA-CC": summarize(ea)}
        print("q", q, res["runs"][f"{q:.2f}"], flush=True)
    json.dump(res, open(os.path.join(out, "exp4_traffic.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--exp", default="all", choices=["all", "1", "2", "3", "4"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--updates", type=int, default=600)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = list(range(args.seeds))
    if args.exp in ("all", "1"):
        run_placements(args.out, seeds, args.updates)
    if args.exp in ("all", "2"):
        run_shots(args.out, seeds, args.updates, [None, 1000, 100, 10, 1])
    if args.exp in ("all", "3"):
        run_visibility(args.out, seeds, args.updates,
                       [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 1 / np.sqrt(2), 0.65, 0.6, 0.5])
    if args.exp in ("all", "4"):
        run_traffic(args.out, seeds, args.updates, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


if __name__ == "__main__":
    main()
