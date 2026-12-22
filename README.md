# Fractal-Inspired Hybrid Activation Functions: MNIST Experiments

Code and saved outputs for the manuscript *Fractal-Inspired Hybrid Activation Functions for Controlled
Multiscale Neural Learning* (R. Al-Jawfi).

DOI (Zenodo): https://doi.org/10.5281/zenodo.25504641 (all versions; resolves to the latest release)

## Layout

```
src/hybrid_activation/   activations, models, data/splits, training, diagnostics, checks, run loop
scripts/                 command-line entry points (see below)
paired_tests.py          paired comparisons across training seeds (reads results/)
figures/                 manuscript figures
results/                 saved outputs used in the manuscript (config, splits, runs, test evaluation, summaries)
requirements.txt  LICENSE  .gitignore
```

`results/` contains:

| Folder | Content |
|---|---|
| `config/` | `protocol_config.json`, `environment.json` (environment of the reported runs), `setup_manifest.json` |
| `splits/` | `MNIST_indices.pt`: stratified 50,000/10,000 train/validation indices (split seed 2026) and diagnostic subsets |
| `experiment_runs/` | 45 runs, `MNIST_<method>_seed<k>/`: `history.csv`, `summary.json`, `diagnostics_initial.json`, `diagnostics_selected.json`, `selected_model.pt`, learning curves |
| `test_evaluation/` | official MNIST test evaluation of six methods (30 evaluations) |
| `summaries/` | derivative-diagnostic summary tables used for the manuscript |

## Protocol (as reported in the manuscript)

- Network 784-256-128-10; Adam, learning rate 1e-3, batch size 128, 50 epochs, no early stopping.
- Five training seeds (0-4); nine activation methods; 45 runs. Checkpoint selected by minimum validation
  cross-entropy (earliest epoch on ties).
- Hybrid reference configuration: a=0.5, b=2, N=4, epsilon=0.1, alpha_0=0.25. No hyperparameter search.
- The official test set was evaluated once, for six of the nine methods.

## Usage

```bash
pip install -r requirements.txt

# 1. implementation checks (derivatives, bounds, sigmoid recovery, model construction)
python scripts/check_implementation.py

# 2. verify that the saved split is reproduced (downloads MNIST)
python scripts/prepare_splits.py --data-dir data --out-dir results

# 3. one run, or all 45 runs
python scripts/train_run.py --method hybrid_learnable --seed 0 --out-dir runs
python scripts/run_all.py --out-dir runs
```

### Paired statistical comparisons

```bash
python paired_tests.py
```

### Compare a short re-run with the saved run

```bash
python scripts/train_run.py --method hybrid_learnable --seed 0 --epochs 3 --out-dir runs_check
python scripts/compare_history.py results/experiment_runs/MNIST_hybrid_learnable_seed0/history.csv \
       runs_check/MNIST_hybrid_learnable_seed0/history.csv --epochs 3 --tol 1e-6
```

Reported runs used CPU only (Google Colab): Python 3.13, PyTorch 2.14.1 (CPU), torchvision 0.29.1,
NumPy 2.4.6. Reproducibility relies on fixed seeds, a seeded minibatch sampler and a fixed split; no
additional deterministic settings were enabled, so results on other hardware or software versions can
differ at floating-point level.

## Scope of this repository

- The functions in `src/` (activation, models, split, sampler, training, evaluation, diagnostics) were
  taken from the experiment notebook used for the reported runs.
- `runner.py` / `scripts/train_run.py` implement the run loop and the validation-based checkpoint
  selection that write the per-run files listed above.
- `paired_tests.py` recomputes the paired statistical comparisons reported in the manuscript from the
  saved outputs in `results/`.
- The scripts that ran the official test evaluation and generated the summary tables and manuscript figures
  are not included. Their outputs are provided in `results/test_evaluation/`, `results/summaries/` and `figures/`.

## Notes

- Manuscript figures: `B1.png` (validation curves), `mnist_activation_derivatives.png` (activation
  derivatives), `A3.png` (mixing coefficients), `A1.png` (learning curves of all nine methods).
- `protocol_config.json` lists Fashion-MNIST as part of the original protocol. That experiment was not
  carried out; all reported results concern MNIST.
- The `training_seconds` column of each `history.csv` gives the training time per epoch reported in the
  manuscript.
- The sigmoid, seed 0 run was recovered after an interruption of the Colab session (folder name ends with
  `_recovered`); the recovered model reproduced the recorded validation loss and accuracy of the original
  run (selected epoch 18).
- Optimizer states (`training_state.pt`) are not included.
- Exploratory pilot runs (1-5 epochs, smaller network) are not part of the reported results.

## Citation and license

See `CITATION.cff` (if present) and `LICENSE` (MIT).
