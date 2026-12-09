"""Three-agent extension of the case study: the Mermin-GHZ game.

Task: agent i in {1, 2, 3} privately observes a bit x_i. The inputs (x_1, x_2, x_3)
are uniform over {000, 011, 101, 110}, so that x_1 XOR x_2 XOR x_3 = 0. Each agent
picks a_i in {0, 1} without exchanging messages, and the team reward is

    r = 1  if  a_1 XOR a_2 XOR a_3 == (x_1 OR x_2 OR x_3),  else 0.

Enumerating the 4^3 deterministic local strategies gives the classical value 3/4
(shared randomness cannot do better), and measuring a shared GHZ state wins with
probability 1.

Placements compared (all CTDE with the table critic "CC" of hqmarl_case.py):
  CA-CC : classical actors, one logit per agent and input value (sigmoid), 6 parameters
  QA-CC : independent PQC actors; each agent owns one qubit in |0>, applies
          RY(theta_{i,x_i}), and measures Z; 6 parameters
  EA-CC : entangled PQC actors on rho_v = v |GHZ><GHZ| + (1 - v) I/8 with
          |GHZ> = (|000> + |111>)/sqrt(2); agent i applies RZ(phi_{i,x_i}) and then H
          to its qubit and measures Z; 6 parameters. Then
          E[(-1)^(a_1+a_2+a_3)] = v cos(phi_{1,x_1} + phi_{2,x_2} + phi_{3,x_3}),
          and the best value of the circuit family is (1 + v)/2.
RY rotations alone do not suffice on the GHZ state: they measure in the X-Z plane,
<A_1 A_2 A_3> = -prod_i sin(theta_i) with RY(t) = exp(-i t Y/2) as in hqmarl_case.py,
and the best value of that family is the classical 3/4.

The circuits are simulated exactly with NumPy density matrices, and the training
loop mirrors train() in hqmarl_case.py. Every circuit evaluation and every shot
is counted.

Usage (from case_study/): python hqmarl_ghz.py --out results
"""
import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from hqmarl_case import SHIFT, Adam, estimate_probs, meta, ry, rz, sigmoid, summarize

# ----------------------------------------------------------------------------
# Game definition. The four inputs with x1 XOR x2 XOR x3 = 0 are indexed 0..3,
# and joint actions are indexed as 4*a1 + 2*a2 + a3 (agent 1 most significant).
# ----------------------------------------------------------------------------
INPUTS = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]])
INPUT_LABELS = ["000", "011", "101", "110"]
ACTIONS = np.array([[(a >> 2) & 1, (a >> 1) & 1, a & 1] for a in range(8)])
PI = np.full(4, 0.25)
N_AGENTS = 3


def reward_table():
    rt = np.zeros((4, 8))
    for xi, x in enumerate(INPUTS):
        for ai, a in enumerate(ACTIONS):
            rt[xi, ai] = float((a[0] ^ a[1] ^ a[2]) == (x[0] | x[1] | x[2]))
    return rt


REWARD = reward_table()
PARITY = np.array([(-1.0) ** a.sum() for a in ACTIONS])  # (-1)^(a1+a2+a3)
SIGN = np.array([1.0 if x.max() == 0 else -1.0 for x in INPUTS])  # winning value of PARITY


def win_prob(policy):
    """Expected team reward per slot of a joint policy policy[xi, ai]."""
    return float(PI @ (policy * REWARD).sum(axis=1))


def classical_value():
    """Enumerate the 4^3 deterministic local strategies; bit x of f_i is agent i's action on input x."""
    vals = {}
    for f1 in range(4):
        for f2 in range(4):
            for f3 in range(4):
                val = 0.0
                for xi, x in enumerate(INPUTS):
                    a = 4 * ((f1 >> x[0]) & 1) + 2 * ((f2 >> x[1]) & 1) + ((f3 >> x[2]) & 1)
                    val += PI[xi] * REWARD[xi, a]
                vals[(f1, f2, f3)] = val
    best = max(vals.values())
    optimal = [f for f, val in vals.items() if val > best - 1e-12]
    counts = {}
    for val in vals.values():
        counts[f"{val:.4f}"] = counts.get(f"{val:.4f}", 0) + 1
    return {"value": float(best), "n_strategies": len(vals), "n_optimal": len(optimal),
            "example_optimal_strategy": list(optimal[0]), "value_counts": counts}


# ----------------------------------------------------------------------------
# Quantum primitives. Gate families: "RY" (RY(t), as in hqmarl_case.py) and
# "RZH" (RZ(t) followed by H). Measurement in the Z basis.
# ----------------------------------------------------------------------------
H = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
GHZ = np.zeros(8)
GHZ[0] = GHZ[7] = 1.0 / np.sqrt(2.0)
RHO_000 = np.zeros((8, 8))
RHO_000[0, 0] = 1.0
ACTOR_GATE = {"QA": "RY", "EA": "RZH"}


def ghz_state(v):
    return v * np.outer(GHZ, GHZ) + (1.0 - v) * np.eye(8) / 8.0


def local_gate(gate, t):
    return ry(t) if gate == "RY" else H @ rz(t)


def circuit_probs(gate, rho, t1, t2, t3):
    """Joint outcome distribution of the local gates applied to rho, then Z measurements."""
    u = np.kron(np.kron(local_gate(gate, t1), local_gate(gate, t2)), local_gate(gate, t3))
    out = u @ rho @ u.conj().T
    p = np.clip(np.real(np.diag(out)), 0.0, None)
    return p / p.sum()


def quantum_policy(gate, theta, rho):
    pol = np.zeros((4, 8))
    for xi, x in enumerate(INPUTS):
        pol[xi] = circuit_probs(gate, rho, theta[0, x[0]], theta[1, x[1]], theta[2, x[2]])
    return pol


def classical_policy(logit):
    pol = np.zeros((4, 8))
    for xi, x in enumerate(INPUTS):
        p = sigmoid(logit[np.arange(N_AGENTS), x])  # P(a_i = 1)
        pol[xi] = np.kron(np.kron([1.0 - p[0], p[0]], [1.0 - p[1], p[1]]), [1.0 - p[2], p[2]])
    return pol


# ----------------------------------------------------------------------------
# Training (mirrors train() in hqmarl_case.py with the critic "CC")
# ----------------------------------------------------------------------------
def train(actor, v=1.0, shots=None, updates=600, batch=16, seed=0, lr_actor=0.05, beta=0.2,
          log_every=10):
    """Train one placement with the table critic. shots=None means exact expectation values."""
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    cnt = {"train_circuit_evals": 0, "train_shots": 0, "rollout_shots": 0,
           "rollout_entangled_states": 0, "train_entangled_states": 0}
    quantum = actor in ("EA", "QA")
    if quantum:
        theta = rng.uniform(0.0, 2.0 * np.pi, size=(N_AGENTS, 2))
        gate = ACTOR_GATE[actor]
        rho = ghz_state(v) if actor == "EA" else RHO_000
        opt_a = Adam(theta.shape, lr_actor)
    else:
        logit = rng.normal(0.0, 0.1, size=(N_AGENTS, 2))
        opt_a = Adam(logit.shape, lr_actor)
    qtab = np.full((4, 8), 0.5)

    def policy():
        return quantum_policy(gate, theta, rho) if quantum else classical_policy(logit)

    log = {"update": [], "win_prob": [], "train_circuit_evals": [], "train_shots": []}

    for upd in range(updates + 1):
        pol = policy()
        if upd % log_every == 0:
            log["update"].append(upd)
            log["win_prob"].append(win_prob(pol))
            log["train_circuit_evals"].append(cnt["train_circuit_evals"])
            log["train_shots"].append(cnt["train_shots"])
        if upd == updates:
            break

        # ---- rollout: B slots of decentralized decisions -------------------
        xs = rng.choice(4, size=batch, p=PI)
        acts = np.array([rng.choice(8, p=pol[xi]) for xi in xs])
        rews = REWARD[xs, acts]
        if quantum:
            cnt["rollout_shots"] += N_AGENTS * batch  # one single-shot measurement per agent per slot
            if actor == "EA":
                cnt["rollout_entangled_states"] += batch  # one GHZ state per slot

        # ---- critic: table over 4 inputs x 8 joint actions -----------------
        for xi, ai, r in zip(xs, acts, rews):
            qtab[xi, ai] += beta * (r - qtab[xi, ai])
        qhat = qtab[xs]  # (B, 8) critic values used by the actor update

        # ---- actor: all-actions policy gradient sum_a dP(a|x)/dtheta * Q(x, a) --
        if quantum:
            grad = np.zeros_like(theta)
            n_eval = 0
            for b, xi in enumerate(xs):
                x = INPUTS[xi]
                for agent in range(N_AGENTS):
                    tp, tm = theta.copy(), theta.copy()
                    tp[agent, x[agent]] += SHIFT
                    tm[agent, x[agent]] -= SHIFT
                    pp = estimate_probs(circuit_probs(gate, rho, tp[0, x[0]], tp[1, x[1]], tp[2, x[2]]),
                                        shots, rng)
                    pm = estimate_probs(circuit_probs(gate, rho, tm[0, x[0]], tm[1, x[1]], tm[2, x[2]]),
                                        shots, rng)
                    n_eval += 2
                    dp = 0.5 * (pp - pm)
                    grad[agent, x[agent]] += float(dp @ qhat[b]) / batch
            cnt["train_circuit_evals"] += n_eval
            cnt["train_shots"] += n_eval * (shots or 0)
            if actor == "EA":
                cnt["train_entangled_states"] += n_eval * (shots or 0)
            theta += opt_a.step(grad)
        else:
            grad = np.zeros_like(logit)
            for b, xi in enumerate(xs):
                x = INPUTS[xi]
                p = sigmoid(logit[np.arange(N_AGENTS), x])
                m = [np.array([1.0 - pk, pk]) for pk in p]
                d = [pk * (1.0 - pk) * np.array([-1.0, 1.0]) for pk in p]
                for agent in range(N_AGENTS):
                    f = [d[k] if k == agent else m[k] for k in range(N_AGENTS)]
                    grad[agent, x[agent]] += float(np.kron(np.kron(f[0], f[1]), f[2]) @ qhat[b]) / batch
            logit += opt_a.step(grad)

    result = {
        "actor": actor, "critic": "CC", "v": v, "shots": shots, "updates": updates, "batch": batch,
        "seed": seed, "lr_actor": lr_actor, "beta": beta, "log_every": log_every,
        "n_actor_quantum_params": theta.size if quantum else 0,
        "n_actor_classical_params": 0 if quantum else logit.size,
        "final_win_prob": log["win_prob"][-1], "counters": cnt, "log": log,
        "final_params": (theta if quantum else logit).tolist(),
        "wall_seconds": time.perf_counter() - t_start,
    }
    return result


# ----------------------------------------------------------------------------
# Numerical checks of the claims about the circuit families
# ----------------------------------------------------------------------------
def family_value(gate, rho, z):
    return win_prob(quantum_policy(gate, np.reshape(z, (N_AGENTS, 2)), rho))


def best_family_value(gate, rho, rng, restarts):
    """Best expected reward of a circuit family, from BFGS runs with random starts."""
    from scipy.optimize import minimize

    best, arg = -np.inf, None
    for _ in range(restarts):
        res = minimize(lambda z: -family_value(gate, rho, z), rng.uniform(0.0, 2.0 * np.pi, 6), method="BFGS")
        if -res.fun > best:
            best, arg = -res.fun, res.x
    return float(best), arg


def theory_checks(v_grid, restarts=20, n_random=1000, seed=2026):
    rng = np.random.default_rng(seed)
    out = {"seed": seed, "n_random_angle_sets": n_random, "bfgs_restarts": restarts}

    # (1) EA family: E[(-1)^(a1+a2+a3)] = v cos(phi_1 + phi_2 + phi_3), random angles and v
    # (2) RY family on the same state: E[(-1)^(a1+a2+a3)] = -v sin(t_1) sin(t_2) sin(t_3)
    err_ea, err_ry = 0.0, 0.0
    for _ in range(n_random):
        v = rng.uniform(0.0, 1.0)
        t = rng.uniform(0.0, 2.0 * np.pi, N_AGENTS)
        rho = ghz_state(v)
        err_ea = max(err_ea, abs(float(circuit_probs("RZH", rho, *t) @ PARITY) - v * np.cos(t.sum())))
        err_ry = max(err_ry, abs(float(circuit_probs("RY", rho, *t) @ PARITY) + v * np.prod(np.sin(t))))
    out["ea_correlator_formula"] = "E[(-1)^(a1+a2+a3)] = v cos(phi_1 + phi_2 + phi_3)"
    out["ea_correlator_max_abs_err"] = float(err_ea)
    out["ry_on_ghz_correlator_formula"] = "E[(-1)^(a1+a2+a3)] = -v sin(t_1) sin(t_2) sin(t_3)"
    out["ry_on_ghz_correlator_max_abs_err"] = float(err_ry)

    # (3) Mermin strategy phi_{i,0} = 0, phi_{i,1} = pi/2 at v = 1 (quantum value 1)
    mermin = np.array([[0.0, np.pi / 2.0]] * N_AGENTS)
    out["mermin_angles"] = mermin.tolist()
    out["mermin_value_v1"] = family_value("RZH", ghz_state(1.0), mermin)

    # (4) best value of the EA family against (1 + v)/2 on a grid of v
    grid = []
    for v in v_grid:
        best, _ = best_family_value("RZH", ghz_state(v), rng, restarts)
        grid.append({"v": float(v), "best_numerical": best, "best_exact": (1.0 + v) / 2.0,
                     "value_at_mermin_angles": family_value("RZH", ghz_state(v), mermin)})
    out["ea_best_value_grid"] = grid
    out["ea_best_value_max_abs_err"] = float(max(abs(g["best_numerical"] - g["best_exact"]) for g in grid))
    out["ea_mermin_value_max_abs_err"] = float(max(abs(g["value_at_mermin_angles"] - g["best_exact"]) for g in grid))
    tol = 1e-9
    exceeds = [g["best_numerical"] > 0.75 + tol for g in grid]
    out["ea_exceeds_classical_iff_v_above_half"] = bool(all(e == (g["v"] > 0.5 + tol) for e, g in zip(exceeds, grid)))
    out["ea_exceeds_classical_tolerance"] = tol

    # (5) best value of the RY family on the GHZ state (v = 1)
    best_ry, _ = best_family_value("RY", ghz_state(1.0), rng, restarts)
    out["ry_on_ghz_best_value_v1"] = best_ry
    return out


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------
def _train_job(job):
    actor, v, seed, updates = job
    return train(actor, v=v, shots=None, updates=updates, seed=seed)


def run_jobs(jobs, procs):
    if procs <= 1:
        return [_train_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=procs) as ex:
        return list(ex.map(_train_job, jobs, chunksize=1))


def collect(runs, best_value, keep_curves=True):
    """Summaries across seeds, computed with summarize() of hqmarl_case.py."""
    updates = runs[0]["log"]["update"]
    curves = np.array([r["log"]["win_prob"] for r in runs])
    per_update = [summarize(curves[:, k]) for k in range(len(updates))]
    counters = runs[0]["counters"]
    assert all(r["counters"] == counters for r in runs), "counters differ across seeds"
    n_upd, batch = runs[0]["updates"], runs[0]["batch"]
    k_back = updates.index(n_upd - 100)
    res = {
        "best_value": best_value,
        "summary": summarize(curves[:, -1]),
        "final_per_seed": curves[:, -1].tolist(),
        "logged": {"update": updates,
                   "mean": [s["mean"] for s in per_update],
                   "ci95_half": [s["ci95_half"] for s in per_update],
                   "sd": [s["sd"] for s in per_update],
                   "min": [s["min"] for s in per_update],
                   "max": [s["max"] for s in per_update]},
        "gain_over_last_100_updates": summarize(curves[:, -1] - curves[:, k_back]),
        "counters_per_run": counters,
        "counters_derived": {
            "circuit_evals_per_update": counters["train_circuit_evals"] / n_upd,
            "shots_per_decision": counters["rollout_shots"] / (n_upd * batch),
            "entangled_states_per_decision": counters["rollout_entangled_states"] / (n_upd * batch),
        },
        "params": {k: runs[0][k] for k in ("n_actor_quantum_params", "n_actor_classical_params", "batch",
                                           "lr_actor", "beta", "updates", "log_every", "shots", "v")},
        "final_params_per_seed": [r["final_params"] for r in runs],
        "cpu_seconds_sum": float(sum(r["wall_seconds"] for r in runs)),
    }
    if keep_curves:
        res["curves"] = curves.tolist()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--updates", type=int, default=600)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--supp-updates", type=int, default=0,
                    help="if > 0, also train --supp-placements for this many updates (supplementary)")
    ap.add_argument("--supp-placements", default="", help="comma-separated placements, e.g. CA-CC")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = list(range(args.seeds))
    v_list = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    placements = (("CA-CC", "CA", 1.0), ("QA-CC", "QA", 1.0), ("EA-CC", "EA", 1.0))
    t_all = time.perf_counter()

    cv = classical_value()
    print("classical value", cv, flush=True)
    t0 = time.perf_counter()
    checks = theory_checks(np.round(np.linspace(0.0, 1.0, 21), 10))
    t_checks = time.perf_counter() - t0
    print("theory checks", {k: val for k, val in checks.items() if k != "ea_best_value_grid"}, flush=True)

    jobs = []
    for _, actor, v in placements:
        jobs += [(actor, v, s, args.updates) for s in seeds]
    for v in v_list:
        jobs += [("EA", v, s, args.updates) for s in seeds]
    supp = [p for p in args.supp_placements.split(",") if p] if args.supp_updates > 0 else []
    for name in supp:
        actor = name.split("-")[0]
        jobs += [(actor, 1.0, s, args.supp_updates) for s in seeds]
    t0 = time.perf_counter()
    out_runs = run_jobs(jobs, args.procs)
    t_train = time.perf_counter() - t0

    n = len(seeds)
    res = {
        "meta": dict(meta(), platform=platform.platform(), cpu_count=os.cpu_count(), processes=args.procs,
                     command="python " + " ".join([os.path.basename(sys.argv[0])] + sys.argv[1:])),
        "seeds": seeds,
        "game": {"inputs": INPUT_LABELS, "input_probs": PI.tolist(),
                 "reward": "1[a1 XOR a2 XOR a3 == x1 OR x2 OR x3]",
                 "joint_action_index": "4*a1 + 2*a2 + a3"},
        "classical_value": cv["value"],
        "classical_enumeration": cv,
        "quantum_value": 1.0,
        "theory_checks": checks,
        "settings": {"updates": args.updates, "batch": 16, "lr_actor": 0.05, "adam": [0.9, 0.999, 1e-8],
                     "beta": 0.2, "critic": "table Q(x, a), 4 x 8 entries, initialized at 0.5",
                     "shift": SHIFT, "log_every": 10, "expectations": "exact (shots=None)",
                     "init": "angles uniform in [0, 2pi), logits normal(0, 0.1)"},
        "runs": {},
        "visibility": {"v_list": v_list, "runs": {}},
    }
    k = 0
    for name, actor, v in placements:
        res["runs"][name] = collect(out_runs[k:k + n], cv["value"] if actor != "EA" else (1.0 + v) / 2.0)
        print(name, res["runs"][name]["summary"], "gain_last100", res["runs"][name]["gain_over_last_100_updates"],
              "counters", res["runs"][name]["counters_per_run"], flush=True)
        k += n
    ea_main = out_runs[2 * n:3 * n]
    for v in v_list:
        runs = out_runs[k:k + n]
        entry = collect(runs, (1.0 + v) / 2.0, keep_curves=False)
        entry["v"] = v
        res["visibility"]["runs"][f"{v:.4f}"] = entry
        print("v", v, "best", (1.0 + v) / 2.0, entry["summary"], "gain_last100",
              entry["gain_over_last_100_updates"]["mean"], flush=True)
        if v == 1.0:
            res["visibility"]["v1_identical_to_main_EA"] = bool(
                all(a["log"]["win_prob"] == b["log"]["win_prob"] for a, b in zip(runs, ea_main)))
        k += n
    if supp:
        res["supplementary"] = {"note": "same settings with more updates; the main results are those in runs",
                                "updates": args.supp_updates, "runs": {}}
        for name in supp:
            runs = out_runs[k:k + n]
            res["supplementary"]["runs"][name] = collect(runs, cv["value"], keep_curves=False)
            print("supplementary", name, args.supp_updates, res["supplementary"]["runs"][name]["summary"],
                  "gain_last100", res["supplementary"]["runs"][name]["gain_over_last_100_updates"]["mean"],
                  flush=True)
            k += n
    assert k == len(out_runs)
    res["meta"]["runtime_seconds"] = {"theory_checks": t_checks, "training_wall": t_train,
                                      "total_wall": time.perf_counter() - t_all}
    with open(os.path.join(args.out, "exp5_ghz.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("runtime_seconds", res["meta"]["runtime_seconds"], flush=True)


if __name__ == "__main__":
    main()
