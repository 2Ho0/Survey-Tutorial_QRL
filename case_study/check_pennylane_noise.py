"""Cross-check the noisy actor circuits of hqmarl_noise.py against PennyLane (default.mixed).

Circuit: initial state (Werner state of visibility v, or |00>), RY on each wire, then
qml.DepolarizingChannel(3p/4) and qml.BitFlip(e) on each wire, joint probabilities.
Writes results/check_pennylane_noise.json.
"""
import json
import os
import sys

import numpy as np
import pennylane as qml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hqmarl_case as h
import hqmarl_noise as hn

rng = np.random.default_rng(2026)
dev = qml.device("default.mixed", wires=2)


@qml.qnode(dev)
def circ(rho0, t1, t2, p, e):
    qml.QubitDensityMatrix(rho0, wires=[0, 1])
    qml.RY(t1, wires=0)
    qml.RY(t2, wires=1)
    for w in (0, 1):
        qml.DepolarizingChannel(3.0 * p / 4.0, wires=w)
    for w in (0, 1):
        qml.BitFlip(e, wires=w)
    return qml.probs(wires=[0, 1])


N = 400
worst = {"werner": 0.0, "product": 0.0}
for i in range(N):
    t1, t2 = rng.uniform(0, 2 * np.pi, 2)
    p, e = rng.uniform(0, 0.4), rng.uniform(0, 0.3)
    if i % 2 == 0:
        v = rng.uniform(0, 1)
        rho0, kind = h.werner(v), "werner"
    else:
        rho0, kind = h.RHO_00, "product"
    a = np.array(circ(rho0, t1, t2, p, e))
    b = hn.noisy_probs(rho0, t1, t2, p, e)
    worst[kind] = max(worst[kind], float(np.abs(a - b).max()))

out = {"pennylane": qml.__version__, "numpy": np.__version__, "device": "default.mixed",
       "n_random_points": N, "convention": "DepolarizingChannel(3p/4), BitFlip(e), applied after RY",
       "max_abs_err_werner_v_random": worst["werner"], "max_abs_err_product": worst["product"],
       "max_abs_err_overall": max(worst.values())}
os.makedirs("results", exist_ok=True)
json.dump(out, open(os.path.join("results", "check_pennylane_noise.json"), "w"), indent=1)
print(out)
