"""Experiment 6: noise in the actor circuits (extension of hqmarl_case.py).

Noise acts only at execution of the actor circuits:
  * gate noise: after each agent's local rotation RY, a single-qubit depolarizing
    channel with probability p acts on that agent's qubit,
        rho -> (1 - p) rho + p I/2   (Bloch vector shrinks by 1 - p);
    PennyLane's DepolarizingChannel(p_PL) is rho -> (1 - p_PL) rho + p_PL/3 (X rho X +
    Y rho Y + Z rho Z), whose Bloch shrink is 1 - 4 p_PL/3, hence p_PL = 3p/4.
  * readout noise: each agent's measured action bit flips with probability e.
The critic (classical table) and the classical actors are not affected.

hqmarl_case.py is not modified: the noisy circuit is installed by replacing
h.actor_circuit_probs at run time inside each worker process.

Usage: python -I -X utf8 hqmarl_noise.py --out results [--seeds 20 --updates 600]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # needed under python -I

import hqmarl_case as h

ORIG_PROBS = h.actor_circuit_probs  # noiseless circuit of hqmarl_case.py (kept for checks)
P_LIST =[0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
E_LIST = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10]
Q, SHOTS, UPDATES, BATCH = 0.5, None, 600, 16  # as run_visibility (train defaults for lr)
CONVENTION = ("Depolarizing after each local RY: rho -> (1-p) rho + p I/2 per qubit (Bloch shrink 1-p); "
              "PennyLane DepolarizingChannel(p_PL) with p_PL = 3p/4. Readout: each action bit flips with "
              "probability e. Noise only in actor circuits at execution (rollout, gradient circuits, and "
              "the evaluated win probability).")


# ----------------------------------------------------------------------------
# Noisy actor circuit
# ----------------------------------------------------------------------------
def _depolarize(rho, p, qubit):
    r = rho.reshape(2, 2, 2, 2)  # (a, b, a', b')
    if qubit == 0:
        red = np.einsum("abad->bd", r)  # partial trace over the depolarized qubit a
        new = 0.5 * np.einsum("ac,bd->abcd", np.eye(2), red)
    else:
        red = np.einsum("abcb->ac", r)
        new = 0.5 * np.einsum("ac,bd->abcd", red, np.eye(2))
    return ((1.0 - p) * r + p * new).reshape(4, 4)


def noisy_probs(rho, t1, t2, p=0.0, e=0.0):
    """Joint outcome distribution: RY(t1) x RY(t2), depolarizing p per qubit, readout flip e."""
    u = np.kron(h.ry(t1), h.ry(t2))
    out = u @ rho @ u.T
    if p > 0.0:
        out = _depolarize(_depolarize(out, p, 0), p, 1)
    pr = np.clip(np.real(np.diag(out)), 0.0, None)
    pr = pr / pr.sum()
    if e > 0.0:
        r = np.array([[1.0 - e, e], [e, 1.0 - e]])
        pr = np.kron(r, r) @ pr
    return pr


def noisy_policy(theta, rho, p, e):
    pol = np.zeros((4, 4))
    for xi in range(4):
        pol[xi] = noisy_probs(rho, theta[0, h.BIT1[xi]], theta[1, h.BIT2[xi]], p, e)
    return pol


def v_eff(v, p, e):
    return v * (1.0 - p) ** 2 * (1.0 - 2.0 * e) ** 2


# ----------------------------------------------------------------------------
# Training (worker)
# ----------------------------------------------------------------------------
def _task(args):
    actor, p, e, seed, updates = args
    h.actor_circuit_probs = lambda rho, t1, t2: noisy_probs(rho, t1, t2, p, e)
    r = h.train(actor, "CC", q=Q, v=1.0, shots=SHOTS, updates=updates, batch=BATCH, seed=seed)
    return (actor, p, e, seed, r["final_win_prob"])


def settings():
    s = [(p, 0.0) for p in P_LIST] + [(0.0, e) for e in E_LIST[1:]] + [(0.05, 0.02)]
    return s


def key(p, e):
    return f"p{p:.2f}_e{e:.2f}"


# ----------------------------------------------------------------------------
# Theory
# ----------------------------------------------------------------------------
def best_value_numeric(rho, p, e, restarts=60, seed=0):
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    pi = h.input_dist(Q)

    def neg(z):
        return -h.win_prob(noisy_policy(z.reshape(2, 2), rho, p, e), Q)

    best = -np.inf
    for _ in range(restarts):
        res = minimize(neg, rng.uniform(0, 2 * np.pi, 4), method="BFGS")
        best = max(best, -res.fun)
    return best


def check_veff(n=2000, seed=7):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n):
        t1, t2 = rng.uniform(0, 2 * np.pi, 2)
        v = rng.uniform(0, 1)
        p, e = rng.uniform(0, 0.4), rng.uniform(0, 0.3)
        a = noisy_probs(h.werner(v), t1, t2, p, e)
        b = ORIG_PROBS(h.werner(v_eff(v, p, e)), t1, t2)
        worst = max(worst, float(np.abs(a - b).max()))
    return worst


def thresholds(qv):
    """Noise levels at which the entangled theory value equals classical_value(q)."""
    cv = h.classical_value(Q)[0]
    veff_star = (cv - 0.5) / (qv - 0.5)
    p_star = 1.0 - np.sqrt(veff_star)          # (1-p)^2 = v_eff*
    e_star = 0.5 * (1.0 - np.sqrt(veff_star))  # (1-2e)^2 = v_eff*
    from scipy.optimize import brentq
    p_num = brentq(lambda p: h.werner_entangled_value(Q, v_eff(1.0, p, 0.0)) - cv, 0.0, 0.5)
    e_num = brentq(lambda e: h.werner_entangled_value(Q, v_eff(1.0, 0.0, e)) - cv, 0.0, 0.25)
    return {"veff_star": veff_star, "p_star_closed_form": p_star, "p_star_numeric": p_num,
            "e_star_closed_form": e_star, "e_star_numeric": e_num}


# ----------------------------------------------------------------------------
class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--check-seed", action="store_true", help="only reproduce exp3 v=1 seed 0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = Tee(os.path.join(args.out, "run_log_noise.txt"))
    seeds = list(range(args.seeds))
    t0 = time.time()
    log(f"=== Experiment 6 (actor-circuit noise) started {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
    log("convention:", CONVENTION)

    if args.check_seed:
        r = _task(("EA", 0.0, 0.0, 0, args.updates))
        log("exp6 EA p=0 e=0 seed 0:", repr(r[4]))
        h.actor_circuit_probs = ORIG_PROBS
        r0 = h.train("EA", "CC", q=Q, v=1.0, shots=None, updates=args.updates, seed=0)
        log("hqmarl_case.train EA v=1 seed 0 (original circuit):", repr(r0["final_win_prob"]))
        return

    qv = h.quantum_value(Q)
    cv = h.classical_value(Q)[0]
    log(f"classical_value={cv} quantum_value={qv}")

    # ---- theory -----------------------------------------------------------
    chk_veff = check_veff()
    log(f"v_eff check: max abs diff over 2000 random (angles, input pair, v, p, e) = {chk_veff:.3e}")
    thr = thresholds(qv)
    log("thresholds:", thr)
    theory = {}
    for p, e in settings():
        ve = v_eff(1.0, p, e)
        t_ea = h.werner_entangled_value(Q, ve)
        t_ea_num = best_value_numeric(h.werner(1.0), p, e, restarts=30, seed=1)
        t_qa = best_value_numeric(h.RHO_00, p, e, restarts=60, seed=2)
        theory[key(p, e)] = {"v_eff": ve, "EA": t_ea, "EA_numeric_check": t_ea_num, "QA": t_qa}
        log(key(p, e), theory[key(p, e)])

    # ---- training ---------------------------------------------------------
    tasks = [(a, p, e, s, args.updates) for (p, e) in settings() for a in ("EA", "QA") for s in seeds]
    t1 = time.time()
    with Pool(args.procs) as pool:
        out = pool.map(_task, tasks, chunksize=1)
    train_time = time.time() - t1
    res = {"meta": h.meta(), "seeds": seeds, "convention": CONVENTION,
           "classical_value": cv, "classical_reference_note":
           "classical actors are unaffected by qubit noise; reference = classical_value(q) from theory",
           "quantum_value": qv, "q": Q, "critic": "CC", "shots": SHOTS, "updates": args.updates,
           "batch": BATCH, "lr_actor": 0.05, "lr_critic": 0.05,
           "actors": {"EA": "entangled PQC actors, Bell state (v=1)",
                      "QA": "unentangled PQC actors, product |00> (QA-CC placement of exp1)"},
           "veff_check_max_abs_diff": chk_veff, "thresholds": thr,
           "train_wall_time_s": train_time, "n_processes": args.procs, "runs": {"EA": {}, "QA": {}}}
    for (p, e) in settings():
        for a in ("EA", "QA"):
            vals = [o[4] for o in sorted(out, key=lambda o: o[3]) if o[0] == a and o[1] == p and o[2] == e]
            res["runs"][a][key(p, e)] = {"p": p, "e": e, "v_eff": v_eff(1.0, p, e),
                                         "theory": theory[key(p, e)][a],
                                         "summary": h.summarize(vals), "final_values": vals}
            s = res["runs"][a][key(p, e)]
            log(a, key(p, e), f"mean={s['summary']['mean']:.5f} ci95={s['summary']['ci95_half']:.5f} "
                              f"theory={s['theory']:.5f}")
    res["theory_extra"] = theory
    json.dump(res, open(os.path.join(args.out, "exp6_noise.json"), "w"), indent=1)
    log(f"training wall time {train_time:.1f} s; total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
