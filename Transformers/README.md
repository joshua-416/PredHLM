# Transformer training

The comparison includes ChemBERTa-2 and Uni-Mol2 84M. The released consensus uses
Uni-Mol2. The [training guide](../TRAINING.md) describes the shared folds, data and
output layout. From the repository root, install [the DL environment](environment.yaml)
and run the launcher from the main ML environment.

```bash
conda env create -f Transformers/environment.yaml
conda activate predhlm
export PREDHLM_DL_PYTHON="$(conda run -n predhlm-dl python -c 'import sys; print(sys.executable)')"
python train.py --model chemberta
python train.py --model unimol2
```

Both commands load the selected hyperparameters and fine-tune the original pretrained
model. Initial training can download weights from Hugging Face. For offline use pass
`--checkpoint` pointing to a local ChemBERTa directory including its tokenizer, or
to the pretrained Uni-Mol2 84M `checkpoint.pt` file. Inference with downloaded
PredHLM weights uses local fine-tuned Uni-Mol2 files.

A CUDA GPU is recommended for training. Choose a GPU with `CUDA_VISIBLE_DEVICES`
before launching. With `--device cuda` a missing CUDA device is an error.
With `--device cpu` training uses full precision. The Uni-Mol2 GPU path uses
automatic mixed precision. ChemBERTa uses bfloat16 autocasting on compatible
CUDA devices. Use a PyTorch build compatible with the host driver.

## ChemBERTa-2

The base model is [DeepChem/ChemBERTa-77M-MLM](https://huggingface.co/DeepChem/ChemBERTa-77M-MLM).
Training tokenizes SMILES to at most 256 tokens. Each fold fits the target mean
and standard deviation on that fold's training rows. The Optuna TPE search covers
learning rate, batch size, weight decay, warmup ratio and dropout. Search training
runs up to 25 epochs with patience 4. Final training runs up to 40 epochs with
patience 5. Each fold saves its model, tokenizer and `scaler.json`.

## Uni-Mol2 84M

The base weights are [dptech/Uni-Mol2](https://huggingface.co/dptech/Uni-Mol2).
See the [original Uni-Mol notice](LICENSE-Uni-Mol.txt) from
[DP Technology](https://github.com/deepmodeling/Uni-Mol/blob/main/LICENSE).
Uni-Mol Tools 0.1.6 generates coordinates with RDKit, seed 42 and
`remove_hs=False`. Its `target_normalize=auto` target scaler is fit on the full
outer training table. Fold assignments come from the supplied `cv_fold` IDs.
The test set is excluded from fitting.

Run the 16-setting search with `python train.py --model unimol2 --tune`.

| Setting | Values |
|---|---|
| Learning rate | 0.00002, 0.00004, 0.0001, 0.0002 |
| Warmup ratio | 0.06, 0.1 |
| Maximum gradient norm | 1.0, 2.5 |
| Batch size | 8 |
| Search epochs / patience | 12 / 4 |
| Final epochs / patience | 40 / 8 |

The grid minimizes mean validation MSE over five folds. The original runs ranked
candidates by mean validation RMSE. Re-ranking by mean validation MSE retained
every position in the [random](../configs/best_params/random/unimol2_grid.csv)
and [scaffold](../configs/best_params/scaffold/unimol2_grid.csv) grids. The winners
were `cell06` and `cell10`, respectively. These archived scores document model
selection. Each new search stores its own progress in `grid_results.csv`.

The final ensemble includes `config.yaml`, `target_scaler.ss` and five
`model_k.pth` files. Use the root `predict.py` with the full consensus to
reproduce the published evaluations. Preserve `unimol_batch` and
`unimol_pad_atoms` when reusing filtered evaluation rows. The training worker and the
release predictor share the same evaluation batching code. Native Uni-Mol Tools
predictions can differ if batch padding changes.
