# Case study: channel selection by two access points

This repository contains the code and the result files of the case study in Section VIII-C of the tutorial on hybrid quantum–classical multi-agent reinforcement learning (MARL) for communications and networking. The scripts are in `case_study/`, and the result files reported in the tutorial are in `case_study/results/`.

## Task

- Two access points (APs) share two channels.
- In each slot, AP i observes only its own URLLC flag x_i, which equals 1 with probability q, and selects a channel a_i.
- The team reward is 1 if a_1 XOR a_2 equals (x_1 OR x_2), and 0 otherwise.
- After a local relabeling of outputs, the task is the CHSH game. The best classical success probability is 3/4 at q = 1/2, and the best probability with a shared maximally entangled pair is cos²(π/8) ≈ 0.8536.

## Placements compared

All placements train under CTDE with a centralized critic.

| Name | Actors | Critic |
|---|---|---|
| CA-CC | classical softmax | table with 16 entries |
| CA-QC | classical softmax | PQC with 4 qubits, 2 layers, 16 parameters |
| QA-CC | unentangled PQCs (one qubit per AP, initialized in \|0⟩) | table |
| QA-QC | unentangled PQCs | PQC as in CA-QC |
| EA-CC | entangled PQCs (shared Werner state with visibility v) | table |

The PQC critic shifts only the 11 angles inside the light cone of the measured qubit, because the other 5 cannot change its output. Training uses the parameter-shift rule and Adam with learning rate 0.05, a batch size of 16, 600 updates, and 20 seeds. The expected reward of the current policy is computed exactly at evaluation.

## Files

All paths are relative to `case_study/`.

- `hqmarl_case.py`: the simulator, the training loop, and four experiments (`--exp 1|2|3|4|all`).
- `check_pennylane.py`: compares the NumPy simulator with PennyLane 0.45.1. The differences are at most 10⁻¹⁵ (see `results/check_pennylane.json`).
- `results/`:
  - `exp1_placements.json`: the five placements (q = 1/2, v = 1, exact expectation values).
  - `exp2_shots.json`: EA-CC with S ∈ {1, 10, 100, 1000} shots per circuit evaluation.
  - `exp3_visibility.json`: EA-CC with v ∈ [0.5, 1].
  - `exp4_traffic.json`: CA-CC and EA-CC for q ∈ {0.1, …, 0.9}, with the exact values.
  - `advantage_range.json`: the range of q in which the quantum value exceeds the classical value (about 0.29–0.71).
  - `run_log.txt`: the run log of Experiments 1–4, in which Experiment 1 had the first four placements.
  - `run_log_exp1_2026-12-05.txt`: the log of the rerun of Experiment 1 with all five placements, which wrote the current `exp1_placements.json`.

## Reproduction

```bash
pip install -r requirements.txt
cd case_study
python hqmarl_case.py --out results --exp all --seeds 20 --updates 600
python check_pennylane.py
```

The results were produced with Python 3.14.5, NumPy 2.5.0, SciPy 1.18.0, and PennyLane 0.45.1. PennyLane is used only for the cross-checks.

## Three-agent extension: Mermin–GHZ game

`hqmarl_ghz.py` extends the case study to three agents. It imports Adam, the parameter shift, and `summarize()` from `hqmarl_case.py`, which it leaves unchanged.

- Agent i ∈ {1, 2, 3} observes only its own bit x_i and selects a_i ∈ {0, 1}. The inputs are uniform over {000, 011, 101, 110}, so x_1 XOR x_2 XOR x_3 = 0.
- The team reward is 1 if a_1 XOR a_2 XOR a_3 equals (x_1 OR x_2 OR x_3), and 0 otherwise.
- Enumerating the 4³ deterministic local strategies gives the classical value 3/4. Measuring a shared GHZ state attains 1.

| Name | Actors | Critic |
|---|---|---|
| CA-CC | classical, one sigmoid logit per agent and input value (6 parameters) | table with 32 entries (4 inputs × 8 joint actions) |
| QA-CC | unentangled PQCs (one qubit per agent, initialized in \|0⟩, R_Y, 6 parameters) | table |
| EA-CC | entangled PQCs on ρ_v = v\|GHZ⟩⟨GHZ\| + (1 − v) I/8 (R_Z and then H on each qubit, 6 parameters) | table |

For EA-CC, E[(−1)^(a_1+a_2+a_3)] = v cos(φ_{1,x_1} + φ_{2,x_2} + φ_{3,x_3}), so the best value of the circuit family is (1 + v)/2, which exceeds 3/4 only for v > 1/2. R_Y rotations alone measure in the X–Z plane and reach at most 3/4 on the GHZ state. The script checks these statements numerically before training (`theory_checks` in the result file). The training settings are those of the two-agent study, with exact expectation values. The PQC actors use 96 circuit evaluations per update and 3 shots per decision, and EA-CC uses one GHZ state per decision. CA-CC still rises slowly at update 600, as in the two-agent study, so a supplementary run continues it to 3000 updates. The 600-update results are the main ones.

- `hqmarl_ghz.py`: the simulator, the training loop, and the experiments for three agents.
- `check_pennylane_ghz.py`: compares the NumPy simulator with PennyLane 0.45.1: the noisy GHZ state and the EA-CC circuit on `default.mixed` for v ∈ {1.0, 0.6}, the QA-CC circuit, and the parameter-shift derivatives of both. The differences are at most 10⁻¹⁵ (see `results/check_pennylane_ghz.json`).
- `results/exp5_ghz.json`: the classical value, the numerical checks, CA-CC, QA-CC, and EA-CC at v = 1, EA-CC for v ∈ {0.3, 0.4, …, 1.0}, and the supplementary CA-CC run.
- `results/run_log_ghz.txt`: the run log.

```bash
cd case_study
python hqmarl_ghz.py --out results --supp-updates 3000 --supp-placements CA-CC   # about 45 s on a 24-core PC
python check_pennylane_ghz.py
```

## Experiment 6: noise in the actor circuits

`hqmarl_noise.py` adds noise to the actor circuits only, at execution. It leaves `hqmarl_case.py` unchanged and swaps the actor-circuit function for a noisy one at run time.

- Gate noise: after each agent's local R_Y, a single-qubit depolarizing channel acts on that agent's qubit, rho -> (1 - p) rho + p I/2 (the Bloch vector shrinks by 1 - p). PennyLane's `DepolarizingChannel(p_PL)` is rho -> (1 - p_PL) rho + p_PL/3 (X rho X + Y rho Y + Z rho Z), whose Bloch vector shrinks by 1 - 4 p_PL/3, so p_PL = 3p/4.
- Readout noise: each agent's measured action bit flips with probability e (symmetric).
- The training settings are those of Experiment 3 (q = 1/2, table critic, exact expectation values, 600 updates, batch 16, 20 seeds, learning rate 0.05). EA uses the Bell state (v = 1), and QA uses the product state |00> (the QA-CC placement of Experiment 1).
- Classical actors are not affected by qubit noise, so the reference is the theoretical `classical_value(q)` = 3/4.
- Theory: for EA, the value of a Werner state with v_eff = v (1 - p)^2 (1 - 2e)^2, `werner_entangled_value(q, v_eff)` (the noisy joint distribution equals the noiseless Werner-state distribution, with a maximum difference of 2.2e-16 in the numerical check). For QA, the value of the angles optimized numerically under the noise (60 random restarts). The EA value equals 3/4 at p = 1 - 2^(-1/4) = 0.1591 (e = 0) and at e = (1 - 2^(-1/4))/2 = 0.0796 (p = 0).
- Settings: p in {0, 0.05, 0.10, 0.15, 0.20, 0.30} (e = 0), e in {0.02, ..., 0.10} (p = 0), and the combined point (p, e) = (0.05, 0.02).
- `check_pennylane_noise.py`: builds the same circuits on `default.mixed` with `DepolarizingChannel(3p/4)` and `BitFlip(e)` and compares them at 400 random points (differences at most 6e-14, see `results/check_pennylane_noise.json`).
- `results/exp6_noise.json`: per-setting summaries, per-seed final values, and the theory values. `results/run_log_noise.txt`: the run log.

```bash
cd case_study
python -I -X utf8 hqmarl_noise.py --out results     # about 70 s (20 processes)
python check_pennylane_noise.py
```

## License

The code and the result files are released under the MIT License (see `LICENSE`).
