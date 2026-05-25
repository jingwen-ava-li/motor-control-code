# Modular Robotic Motor Control

This repository implements recurrent controllers for bimanual motor control in
a differentiable musculoskeletal simulator. It includes centre-out reaching,
postural holding under stochastic endpoint loads, training sweeps and
checkpoint-based evaluation.

## Controllers

- **Bilateral w/ CC**: two GRU modules with learned delayed
  inter-module communication.
- **Bilateral w/o CC**: two GRU modules without inter-module communication.
- **Monolithic**: a single GRU controller.

All controllers output twelve muscle activations, with six activations for each
arm.

## Files

| File | Purpose |
| --- | --- |
| `models.py` | Controller architectures, motor noise and communication delay buffer |
| `tasks.py` | Bimanual reaching and postural-holding environments |
| `metrics.py` | Kinematic, actuation and lesion-related metrics |
| `sweep_bilateral_with_cc.py` | Training sweep for Bilateral w/ CC |
| `sweep_bilateral_without_cc.py` | Training sweep for Bilateral w/o CC |
| `sweep_monolithic.py` | Training sweep for Monolithic |
| `run_inference.py` | Checkpoint evaluation, lesion testing and shifted-condition evaluation |

## Environment

Python 3.10 is recommended. The code was tested with Python 3.10.19 and the
package versions in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch installation may depend on the available accelerator and platform.
Install the appropriate PyTorch build before the remaining dependencies when
required by the target machine.

## Experimental Settings

The default scripts implement the following settings:

| Setting | Value |
| --- | --- |
| Batch size | 128 |
| Learning rate | `1e-3` |
| TBPTT horizon | 10 steps |
| Reaching radius | `0.08 m` |
| Holding perturbation standard deviation | `0.5 N` per axis |
| Reach success tolerance | `0.02 m` |
| Hold variance tolerance | `2.5e-5 m^2` |
| Energy coefficients | `0`, `1e-4`, `1e-3`, `1e-2` |
| Motor-noise gains | `0`, `0.05`, `0.1`, `0.2` |
| Communication delays | `0`, `5`, `10`, `20` simulation steps |
| Random seeds | `0` to `9` |

Bilateral w/ CC uses hidden size 64 in each GRU module. Bilateral w/o CC
uses the same hidden size. Monolithic uses hidden size 128.

## Training

Run commands from the repository directory. Each training script uses ten
seeds by default. The `--seeds` argument selects the first `N` seeds from
`0` to `9`.

```bash
# Bilateral w/ CC
python sweep_bilateral_with_cc.py --device cpu --exp-name bilateral_with_cc_run

# Bilateral w/o CC
python sweep_bilateral_without_cc.py --device cpu --exp-name bilateral_without_cc_run

# Monolithic
python sweep_monolithic.py --device cpu --exp-name monolithic_run
```

Use `--device cuda` on a compatible GPU system. Sweeps can be divided across
independent workers with `--part` and `--total`, for example:

```bash
python sweep_bilateral_with_cc.py --device cuda --part 0 --total 4 --exp-name bilateral_with_cc_run
```

Training outputs are written beneath:

```text
results_sweep_interleaved/<experiment>/   # Bilateral w/ CC
results_sweep_ensemble/<experiment>/      # Bilateral w/o CC
results_unilateral/<experiment>/          # Monolithic
```

Each output folder contains TensorBoard logs, saved model checkpoints and
incremental JSON results.

## Inference And Lesion Evaluation

Evaluate trained checkpoints with:

```bash
python run_inference.py \
  --bilateral-dir results_sweep_interleaved/bilateral_with_cc_run/models \
  --ensemble-dir results_sweep_ensemble/bilateral_without_cc_run/models \
  --unilateral-dir results_unilateral/monolithic_run/models \
  --device cpu \
  --out-dir results_inference
```

For two-module controllers, inference evaluates the intact controller and two
module-lesion conditions. A lesion removes the selected module's outgoing
communication and motor-output contribution. The monolithic controller is
evaluated in the intact condition.

For compatibility with the training outputs, `--bilateral-dir` selects
Bilateral w/ CC checkpoints, `--ensemble-dir` selects Bilateral w/o CC
checkpoints and `--unilateral-dir` selects Monolithic checkpoints.

The JSON outputs include endpoint error, trajectory error, movement variance,
hold variance, energetic cost, co-contraction index and success-rate fields.
Two-module outputs additionally include the contralaterality index and
directional lesion index.

## Shifted Conditions

Two convenience presets evaluate changed task demands:

```bash
# Reach radius increases from 0.08 m to 0.16 m.
python run_inference.py <checkpoint arguments> --ood reach-16

# Holding perturbation standard deviation increases from 0.5 N to 2.0 N per axis.
python run_inference.py <checkpoint arguments> --ood hold-2N
```

Additional holding perturbation strengths can be specified directly:

```bash
python run_inference.py <checkpoint arguments> --external-force-std 1.5
python run_inference.py <checkpoint arguments> --external-force-std 4.0
```

Replace `<checkpoint arguments>` with the checkpoint-directory arguments shown
in the inference example above.

## Scope

This snapshot provides the controller definitions, task environments, training
sweeps and evaluation code for the retained experimental setup. It does not
include trained checkpoints or scripts for formatting final figures and
statistical summary tables.
