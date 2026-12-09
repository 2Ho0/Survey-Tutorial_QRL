"""Cross-check the NumPy simulator in hqmarl_case.py against PennyLane.

Checks: (1) actor outcome probabilities for the shared Bell pair and for the
product state, (2) parameter-shift derivatives of these probabilities, and
(3) the PQC critic expectation <Z_0> on all 16 basis inputs.
Writes results/check_pennylane.json.
"""
import json
import os

import numpy as np
import pennylane as qml

import hqmarl_case as h

rng = np.random.default_rng(123)
out = {"pennylane": qml.__version__}

dev2 = qml.device("default.qubit", wires=2)


@qml.qnode(dev2, diff_method="parameter-shift")
def actor_bell(t1, t2):
    qml.Hadamard(0)
    qml.CNOT([0, 1])
    qml.RY(t1, wires=0)
    qml.RY(t2, wires=1)
    return qml.probs(wires=[0, 1])


@qml.qnode(dev2, diff_method="parameter-shift")
def actor_product(t1, t2):
    qml.RY(t1, wires=0)
    qml.RY(t2, wires=1)
    return qml.probs(wires=[0, 1])


err_p, err_g = 0.0, 0.0
for _ in range(50):
    t1, t2 = rng.uniform(0, 2 * np.pi, 2)
    for circ, rho in ((actor_bell, h.werner(1.0)), (actor_product, h.RHO_00)):
        p_pl = np.array(circ(t1, t2))
        p_np = h.actor_circuit_probs(rho, t1, t2)
        err_p = max(err_p, float(np.abs(p_pl - p_np).max()))
        jac = qml.jacobian(circ, argnums=0)(qml.numpy.array(t1, requires_grad=True), t2)
        d_np = 0.5 * (h.actor_circuit_probs(rho, t1 + h.SHIFT, t2) - h.actor_circuit_probs(rho, t1 - h.SHIFT, t2))
        err_g = max(err_g, float(np.abs(np.array(jac) - d_np).max()))
out["actor_probs_max_abs_err"] = err_p
out["actor_param_shift_max_abs_err"] = err_g

dev4 = qml.device("default.qubit", wires=4)


@qml.qnode(dev4)
def critic(bits, phi):
    qml.BasisState(np.array(bits), wires=range(4))
    for layer in phi:
        for w in range(4):
            qml.RY(layer[w, 0], wires=w)
            qml.RZ(layer[w, 1], wires=w)
        for c, t in ((0, 1), (1, 2), (2, 3), (3, 0)):
            qml.CNOT([c, t])
    return qml.expval(qml.PauliZ(0))


err_c = 0.0
for _ in range(10):
    phi = rng.uniform(0, 2 * np.pi, size=(2, 4, 2))
    z_np = h.critic_z0(phi)
    for b in range(16):
        bits = [(b >> (3 - w)) & 1 for w in range(4)]
        err_c = max(err_c, abs(float(critic(bits, phi)) - z_np[b]))
out["critic_expval_max_abs_err"] = err_c

os.makedirs("results", exist_ok=True)
json.dump(out, open(os.path.join("results", "check_pennylane.json"), "w"), indent=1)
print(out)
