# Training PredHLM

Run all commands from the repository root in the ML environment. The [main README](README.md)
describes how to install both environments. Set the Python executable for neural models
once per shell, or pass `--dl_python` directly to `train.py`.

```bash
conda activate predhlm
export PREDHLM_DL_PYTHON="$(conda run -n predhlm-dl python -c 'import sys; print(sys.executable)')"
python train.py --help
```

## Fit the released configurations

These four commands retrain the three consensus members and the separate interpretation
model on the random split. Each uses its saved settings and trains five folds. Full neural
training is computationally intensive. A CUDA GPU is recommended. Set `--device cpu` to
run on CPU or `--device cuda` to require a GPU. The default `auto` uses CUDA if available.

```bash
python train.py --model xgboost --feature mordred
python train.py --model cmpnn_attn --feature morgan
python train.py --model unimol2
python train.py --model catboost --feature interp_mordred
```

The new models are written under `results/random/model/`. After fitting the corresponding
members, run the same prediction and evaluation code used with the released weights.

```bash
python predict.py --model consensus --model_dir results/random/model --dataset test --output results/random/consensus.csv
python predict.py --model interp --model_dir results/random/model --dataset test --output results/random/interpretation.csv
```

Each consensus component averages five log₁₀ predictions. The consensus averages those
three component values with equal weights, then raises 10 to that mean for minutes.
The interpretation model is an independent CatBoost ensemble.

## Supported training choices

| Algorithm selected by `--model` | Values for `--feature` | Random configurations |
|---|---|---:|
| `xgboost`, `catboost`, `lightgbm`, `random_forest`, `svm`, `krr`, `knn`, `ann` | `rdkit2d`, `mordred`, `morgan`, `maccs`, `interp`, `interp_mordred` | 48 |
| [`cmpnn`, `cmpnn_attn`](CMPNN/README.md) | `none`, `rdkit2d`, `mordred`, `morgan`, `maccs` | 10 |
| [`chemberta`, `unimol2`](Transformers/README.md) | Omit the option | 2 |

The `interp` and `interp_mordred` features use selected RDKit or Mordred descriptors,
predicted solubility and extended functional group counts. The vocabulary contains
fragments present in at least 10 training molecules and an additional category for
other fragments. For continuous features, complete training columns are retained,
constants are removed and connected groups with absolute Pearson correlation above
0.95 are reduced to their first column. Each fold applies its own training mean for
missing test cells and uses its own scaler. Morgan (2,048 bits) and MACCS (166 bits)
remain binary. The root script computes the same feature matrix for ML and CMPNN.

## Splits and cross-validation

Both [published splits](data/README.md) have 16,211 training molecules with fixed
`cv_fold` IDs and 1,800 eligible test molecules. One of the original 1,801 test
candidates in each split shared a Standard InChIKey with its training set. The folds
remain as used for model development. Four tautomer pairs sharing keys span validation
folds in each split. Test labels are used only for reporting.

The scaffold test set contains 1,620 molecules in the random training set. To evaluate
scaffold generalization, fit the three members on that split and set the SDC reference
to its training set.

```bash
python train.py --split scaffold --model xgboost --feature mordred
python train.py --split scaffold --model cmpnn_attn --feature morgan
python train.py --split scaffold --model unimol2
python predict.py --model consensus --model_dir results/scaffold/model --train data/scaffold_train.csv --input data/scaffold_test.csv --output results/scaffold/consensus.csv
```

For custom splits provide both `--train train.csv` and `--test test.csv` with columns
`smiles` and `value` (log₁₀ half-life in minutes). Use standardized structures and
check structural overlap before training. If supplied, `cv_fold` must contain integer
IDs from zero through the fold count minus one. A custom random training table without
these IDs uses shuffled K-fold CV. A custom scaffold split requires fold IDs. The
optional `scaffold` field groups compounds for checking fold integrity. The default
seed is 42. Use a separate `--output_dir` for each dataset or independent run.

## Fixed settings and tuning

[Fixed settings](configs/best_params/) cover the 60 random models and the three
scaffold consensus members. A configuration with no saved settings starts a search.
Use `--best_params path.json` to supply your own settings in the same format. Custom
data use the selected split's settings unless you request a new search.

```bash
python train.py --model xgboost --feature mordred --tune --n_trials 100 --output_dir results/tuned
python train.py --model cmpnn_attn --feature morgan --tune --n_trials 40 --output_dir results/tuned
python train.py --model chemberta --tune --n_trials 40 --output_dir results/tuned
python train.py --model unimol2 --tune --output_dir results/tuned
```

For each candidate the objective is the arithmetic mean of the validation MSEs across
the folds. The paper chose the representative from each family by mean random CV R².
The search budgets are 100 Optuna TPE trials per ML configuration, 40 per CMPNN
configuration or ChemBERTa, and the complete 16-point grid for Uni-Mol2. ChemBERTa
can prune trials after individual folds. Specifying `--n_trials` requests a search.
For Uni-Mol2 only 16 is accepted.

The same tuning command resumes the existing SQLite study or Uni-Mol2 grid. The
`--resume_trials` flag also requests this behavior. The trial count is the total
budget. Saved trials can be reused after an interruption, while final training
starts from fold zero. Interrupted searches and fresh runs can differ because of
sampler state, parallel execution, stochastic estimators and GPU arithmetic. Avoid
running concurrent jobs for the same model in one output directory.

## Outputs and reproducibility

Each run writes to `<output_dir>/model/<configuration>/`. The default output root is
`results/<split>`. Each configuration contains the selected `best_params.json`,
`training_config.json` with input checksums, model checkpoints, preprocessing
artifacts, `oof_predictions.csv` and `test_results.csv`. ML metrics are in
`cv_results.csv`, and neural metrics are in `final_metrics.json`. The test table's
`pred_std` measures spread across folds of one model. Consensus disagreement uses
the three component means.

Use the released weights and `predict.py` with the supplied evaluation CSVs to
check the paper's scores. The evaluation CSVs preserve neural batch metadata after
overlap filtering. Padding affects both CMPNN and Uni-Mol2. The Uni-Mol2 training worker and the released
predictor both restore the recorded groups and padding during evaluation. Removing
the batch columns or independently rebatching a filtered table can affect the
scores. Retraining can introduce additional variation. Recalibrate any SDC and
ensemble SD thresholds for new data or models before using review flags.

Run `python tests/test_training.py` to check argument combinations, folds, the
published hyperparameter files and the Uni-Mol2 selection rule without fitting models.
