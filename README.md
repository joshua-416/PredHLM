# PredHLM

PredHLM estimates metabolic half-life in human liver microsomes (HLM) from
SMILES. The regression target is **log₁₀ of half-life in minutes**. The
[revised dataset](data/README.md) contains 20,004 measurements for 18,012
standardized structures.

| Choose | Model | Use |
|---|---|---|
| `consensus` | Mordred–XGBoost, CMPNN with self-attention and Morgan fingerprints, Uni-Mol2 84M | Prediction, structural coverage and agreement between models |
| `interp` | CatBoost with 339 Mordred-Interp features | Prediction and feature attribution using SHAP |

Each component averages predictions from five folds in log space. The
consensus gives each of its three components equal weight and converts
the result to minutes with `10 ** pred`. Interp is a separate predictor.
Its SHAP values explain its own predictions.

## Installation

Run commands from the root of this repository. The examples use Linux and
Conda. The two environments preserve the RDKit and NumPy versions used for
the descriptor models and neural networks. Run the main scripts in
`predhlm`. They call the neural workers in `predhlm-dl` when needed.

```bash
conda env create -f environment.yaml
conda env create -f Transformers/environment.yaml
conda activate predhlm
export PREDHLM_DL_PYTHON="$(conda run -n predhlm-dl python -c 'import sys; print(sys.executable)')"
python download_models.py
python tests/test_prediction.py
```

Set `PREDHLM_DL_PYTHON` in each new shell or pass `--dl_python /path/to/python`.
For **Interp only**, create and activate the first environment, then run
`python download_models.py --model interp` and
`python tests/test_prediction.py --model interp`.

The [model installer](model/README.md) checks SHA-256 digests and skips
files already present. All four model bundles total about 2.14 GB.
Inference runs offline with the installed models. CPU is the default.
For GPU prediction add `--device cuda` and use a compatible PyTorch build
in the DL environment. The study used PyTorch 2.11.0 with CUDA 12.8.

## Predict from a CSV

Supply a `smiles` column, with one standardized parent structure per row.
Other columns such as compound IDs are carried through. For new compounds,
follow the [structure preparation procedure](data/README.md#structure-level-aggregation)
and omit the study's batch metadata. The predictor parses the supplied SMILES.
It does not perform the study's salt removal or neutralization steps.

```bash
python predict.py --model consensus --input data/example.csv --output results/consensus.csv
python predict.py --model interp --input data/example.csv --output results/interp.csv
```

For regression, an optional `value` column contains observed log₁₀ minutes.
For classification, an optional `label` column contains 1 for stable and 0
for unstable. The script automatically prints metrics for available labels.

| Output | Meaning |
|---|---|
| `pred`, `pred_half_life_min` | Predicted log₁₀ minutes and back-transformed minutes |
| `pred_label` | 1 for predicted half-life strictly above 30 minutes, 0 otherwise |
| `sdc` | Sum of distance-weighted contributions from the reference training set |
| `pred_xgboost`, `pred_cmpnn`, `pred_unimol2` | Five-fold component means in log₁₀ minutes |
| `ensemble_sd` | Population standard deviation of the three component means |
| `review_flag` | Random-split consensus prediction flagged for closer review |
| `unimol_2d_fallback` | The coordinate generator returned planar coordinates |
| `fold_std` | Standard deviation across the five Interp predictions |
| `status` | `ok` for valid predictions. Check this column before using results |

Identical input SMILES are computed once and mapped back to the original
rows. Mixed inputs retain invalid rows with a status and blank predictions.
An input with no valid structures stops with an error. Uni-Mol2 accepts up
to 128 heavy atoms. For new molecules the default batches group structures
by atom count to reduce sensitivity to other molecules in the same file.
For the study tables the script restores the recorded groups and padding.
Keep the supplied columns and row order for comparisons to the paper.
See [evaluation batching](data/README.md#preserving-model-input-order).

### Applicability domain and model agreement

SDC uses 2,048-bit ECFP4 fingerprints and Tanimoto similarity T. Each
training structure contributes `exp(-3 * (1 - T) / T)` for T > 0 and zero
otherwise. Higher scores indicate greater structural support. For the
released random model the review flag is set when SDC is below 0.007234
or ensemble SD reaches 0.280975. The code uses the
[unrounded thresholds](configs/ad_thresholds.json), derived from 16,203
out-of-fold predictions after excluding eight rows sharing structural
keys across folds.

The flag is a prompt for review. Its ability to separate larger and smaller
errors varied across external assays. It gives no individual error bound.
Recalibrate thresholds for a new model or training set. Use `--train` to
select its SDC reference and `--thresholds` for its calibration file.
PredHLM estimates an in vitro HLM endpoint. Predictions require experimental
confirmation before decisions that depend on an accurate half-life.

## Reproduce the evaluations

The same `predict.py` calculates regression or classification scores.
The following commands use the supplied random-split models.

```bash
python predict.py --model consensus --dataset test --output results/test.csv
python predict.py --model interp --dataset test --output results/test_interp.csv
python predict.py --model consensus --dataset classification --output results/classification.csv
python predict.py --model consensus --dataset external --output results/external.csv
```

| Model | Evaluation set | n | RMSE | MAE | R² |
|---|---|---:|---:|---:|---:|
| Consensus | Random test | 1,800 | 0.4606 | 0.3439 | 0.5108 |
| Interp | Random test | 1,800 | 0.4867 | 0.3692 | 0.4536 |
| Consensus | AstraZeneca | 702 | 0.4863 | 0.3997 | −0.2268 |
| Consensus | Biogen | 2,083 | 0.4493 | 0.3642 | 0.3158 |
| Consensus | Polaris | 225 | 0.4413 | 0.3568 | 0.3785 |

RMSE and MAE use log₁₀ minutes. The full external regression cohorts correspond
to Table S11B. Table 4 uses smaller subsets shared with other methods.
The 900-compound classification comparison has accuracy 0.6089, sensitivity
0.8873, specificity 0.3780, MCC 0.3019 and ROC-AUC 0.7832. AUC uses continuous
predictions. Hardware and numerical precision may affect the last digits.

**Scaffold evaluation requires separate training.** The random training set
contains 1,620 of the 1,800 scaffold test structures. Follow the
[scaffold training instructions](TRAINING.md#splits-and-cross-validation).

## Train a model

```bash
python train.py --model xgboost --feature mordred
python train.py --model cmpnn_attn --feature morgan
python train.py --model chemberta
python train.py --model unimol2
python train.py --model catboost --feature interp_mordred
```

The [training guide](TRAINING.md) lists all 60 algorithm and feature
combinations, split options and saved hyperparameters. Add `--tune` for
a new search. Uni-Mol2 minimizes mean validation MSE across five folds
over [16 configurations](Transformers/README.md#uni-mol2-84m).
The archived MSE and RMSE rankings agree for both published splits.

## Interpret a prediction

```bash
python shap_analysis.py --input data/example.csv --output_dir shap_results
```

CatBoost calculates SHAP contributions in the scaled space of each fold.
The script averages signed contributions over folds and verifies that the
baseline plus their sum equals each Interp prediction. It writes
`shap_values.csv`, `feature_values.csv`, `shap_importance.csv` and a
bar and beeswarm figure in `shap_summary.png`. Use `data/test.csv` for the
full held-out analysis. The [feature dictionary](configs/feature_dictionary.csv)
describes the 103 Mordred descriptors and 236 extended functional group
features. Contributions describe model behavior and do not establish a
metabolic mechanism.

## Verification and repository layout

```bash
python data/verify.py
python download_models.py --verify
python -m unittest discover -s tests -v
python tests/test_prediction.py
```

The prediction check compares eight held-out structures to the original
[Consensus](data/example_predictions_consensus.csv) and
[Interp](data/example_predictions_interp.csv) predictions, including
component scores, SDC and uncertainty outputs.

| Path | Contents |
|---|---|
| [data/](data/README.md) | Measurements, curation history, training, evaluation and example CSVs |
| [model/](model/README.md) | Release manifest and installed weights |
| [configs/](configs/) | Hyperparameters, Uni-Mol2 search results, feature definitions and thresholds |
| [CMPNN/](CMPNN/README.md) | Graph model and modified Chemprop components |
| [Transformers/](Transformers/README.md) | ChemBERTa-2 and Uni-Mol2 scripts and neural environment |
| [tests/](tests/) | Training, preprocessing and prediction checks |

## Citation and license

Jidon Jang, Nam-Chul Cho, Jae Yong Ryu and Kwang-Seok Oh.
[PredHLM: quantitative and interpretable prediction of metabolic half-life in human liver microsomes](https://doi.org/10.64898/2026.07.02.736062).
bioRxiv (2026). Please cite the study and record the release used in your work.

Contact Jidon Jang at jdjang@krict.re.kr.

The original PredHLM code is distributed under the [MIT license](LICENSE).
See [data sources and terms](data/README.md#attribution), [CMPNN credits](CMPNN/README.md)
and [pretrained model sources](Transformers/README.md) for third-party materials.
