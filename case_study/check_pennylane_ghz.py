"""Cross-check the NumPy simulator in hqmarl_ghz.py against PennyLane.

Checks for v in {1.0, 0.6} and random angles:
(1) the noisy GHZ state rho_v, prepared in PennyLane by H and two CNOTs followed by
    the global depolarizing channel rho -> v rho + (1 - v) I/8 (default.mixed),
    against ghz_state(v);
(2) the joint outcome distribution of the entangled actors (RZ then H on each qubit
    of rho_v, Z measurements) and its parameter-shift derivatives;
(3) the joint outcome distribution of the independent actors (RY on |000>) and its
    parameter-shift derivatives.
Writes results/check_pennylane_ghz.json.
"""
import itertools
import json
import os

import numpy as np
import pennylane as qml

import hqmarl_ghz as g

N_ANGLES = 50
rng = np.random.default_rng(123)
out = {"pennylane": qml.__version__, "n_random_angle_sets": N_ANGLES}

PAULI = [np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0.0, -1.0j], [1.0j, 0.0]]),
         np.diag([1.0, -1.0])]


def depolarizing_kraus(v):
    """Kraus operators of rho -> v rho + (1 - v) Tr(rho) I/8, from the 64 three-qubit Paulis."""
    ks = []
    for idx in itertools.product(range(4), repeat=3):
        w = (1.0 - v) / 64.0 + (v if idx == (0, 0, 0) else 0.0)
        ks.append(np.sqrt(w) * np.kron(np.kron(PAULI[idx[0]], PAULI[idx[1]]), PAULI[idx[2]]))
    return ks


dev_mixed = qml.device("default.mixed", wires=3)


def prepare(kraus):
    qml.Hadamard(0)
    qml.CNOT([0, 1])
    qml.CNOT([1, 2])
    qml.QubitChannel(kraus, wires=[0, 1, 2])


@qml.qnode(dev_mixed)
def noisy_ghz(kraus):
    prepare(kraus)
    return qml.density_matrix(wires=[0, 1, 2])


@qml.qnode(dev_mixed, diff_method="parameter-shift")
def actor_ea(phi, kraus):
    prepare(kraus)
    for w in range(3):
        qml.RZ(phi[w], wires=w)
        qml.Hadamard(w)
    return qml.probs(wires=[0, 1, 2])


dev_pure = qml.device("default.qubit", wires=3)


@qml.qnode(dev_pure, diff_method="parameter-shift")
def actor_qa(theta):
    for w in range(3):
        qml.RY(theta[w], wires=w)
    return qml.probs(wires=[0, 1, 2])


def numpy_shift_derivs(gate, rho, t):
    """Parameter-shift derivatives of the NumPy outcome distribution, one column per angle."""
    d = np.zeros((8, 3))
    for w in range(3):
        tp, tm = t.copy(), t.copy()
        tp[w] += g.SHIFT
        tm[w] -= g.SHIFT
        d[:, w] = 0.5 * (g.circuit_probs(gate, rho, *tp) - g.circuit_probs(gate, rho, *tm))
    return d


for v in (1.0, 0.6):
    kraus = depolarizing_kraus(v)
    rho = g.ghz_state(v)
    err_s = float(np.abs(np.array(noisy_ghz(kraus)) - rho).max())
    err_p, err_d = 0.0, 0.0
    for _ in range(N_ANGLES):
        phi = rng.uniform(0.0, 2.0 * np.pi, 3)
        p_pl = np.array(actor_ea(phi, kraus))
        err_p = max(err_p, float(np.abs(p_pl - g.circuit_probs("RZH", rho, *phi)).max()))
        jac = np.array(qml.jacobian(actor_ea, argnums=0)(qml.numpy.array(phi, requires_grad=True), kraus))
        err_d = max(err_d, float(np.abs(jac - numpy_shift_derivs("RZH", rho, phi)).max()))
    out[f"ea_v{v:.1f}"] = {"state_max_abs_err": err_s, "probs_max_abs_err": err_p,
                           "param_shift_max_abs_err": err_d}

err_p, err_d = 0.0, 0.0
for _ in range(N_ANGLES):
    th = rng.uniform(0.0, 2.0 * np.pi, 3)
    err_p = max(err_p, float(np.abs(np.array(actor_qa(th)) - g.circuit_probs("RY", g.RHO_000, *th)).max()))
    jac = np.array(qml.jacobian(actor_qa, argnums=0)(qml.numpy.array(th, requires_grad=True)))
    err_d = max(err_d, float(np.abs(jac - numpy_shift_derivs("RY", g.RHO_000, th)).max()))
out["qa"] = {"probs_max_abs_err": err_p, "param_shift_max_abs_err": err_d}
out["max_abs_err_overall"] = max(val for key, sub in out.items() if isinstance(sub, dict) for val in sub.values())

os.makedirs("results", exist_ok=True)
with open(os.path.join("results", "check_pennylane_ghz.json"), "w") as f:
    json.dump(out, f, indent=1)
print(out)
