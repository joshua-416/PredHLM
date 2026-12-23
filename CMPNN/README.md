# CMPNN for HLM half-life regression

The consensus uses a communicative message-passing neural network with an additive
self-attention readout and a 2,048-bit Morgan fingerprint. Train from the repository
root with the [shared training interface](../TRAINING.md). The ML environment prepares
the features, and the [DL environment](../Transformers/environment.yaml) trains the graph
model. Set `PREDHLM_DL_PYTHON` to the DL Python executable as described in the training guide.

```bash
python train.py --model cmpnn --feature none
python train.py --model cmpnn_attn --feature morgan
python train.py --model cmpnn_attn --feature rdkit2d --tune --n_trials 40
```

The mean readout (`cmpnn`) and self-attention readout (`cmpnn_attn`) support
`none`, `morgan`, `maccs`, `rdkit2d` and `mordred`. The root command passes a
SMILES-keyed feature table to this directory's training worker. It preserves the
ML descriptor order and reduction, and omits MACCS bit zero. Continuous features
are standardized within each training fold. Fingerprints remain binary.

The search minimizes five-fold mean validation MSE using Optuna TPE. A tuning
trial uses up to 40 epochs per fold with patience 8. The final fit uses up to
150 epochs with patience 20. Early stopping and the learning-rate schedule use
the selected hyperparameters. Each `fold_k/best_model.pt` stores the model and
target scaling information. The global feature metadata are in
`global_features_names.json`.

## Evaluate the graph component alone

From the repository root, after installing the released consensus weights, run

```bash
"$PREDHLM_DL_PYTHON" CMPNN/predict.py --checkpoint_dir model/cmpnn_attn_morgan --smiles_path data/test.csv --output_path cmpnn_pred.csv --gpu -1
```

Use `--gpu 0` for the first visible CUDA device. The command accepts a CSV with
valid SMILES in a `smiles` column. For a descriptor-based variant provide
`--global_features_table` with the feature columns and order used in training.
Self-attention models can export per-atom weights with `--attention`. These
weights describe the neural readout. The paper's SHAP analysis uses the separate
CatBoost interpretation model.

BatchGRU pads the graph sequences to the longest molecule in each batch. The
released model used a batch size of 64. For paper evaluation the default mode
uses the `cmpnn_batch` groups. For other inputs it groups by atom count to avoid
padding. With `--batching sequential`, changing the row order can change the results.

## Acknowledgements and Citation

This code is built on the original **CMPNN** implementation and the
**chemprop / DMPNN** codebase. Please cite the original works if you use this
code:

```bibtex
@inproceedings{song2020cmpnn,
  title     = {Communicative Representation Learning on Attributed Molecular Graphs},
  author    = {Song, Ying and Zheng, Shuangjia and Niu, Zhangming and Fu, Zhang-Hua
               and Lu, Yutong and Yang, Yuedong},
  booktitle = {Proceedings of the Twenty-Ninth International Joint Conference on
               Artificial Intelligence (IJCAI-20)},
  pages     = {2831--2838},
  year      = {2020},
  doi       = {10.24963/ijcai.2020/392}
}

@article{yang2019dmpnn,
  title   = {Analyzing Learned Molecular Representations for Property Prediction},
  author  = {Yang, Kevin and Swanson, Kyle and Jin, Wengong and Coley, Connor and
             Eiden, Philipp and Gao, Hua and Guzman-Perez, Angel and Hopper, Timothy
             and Kelley, Brian and Mathea, Miriam and others},
  journal = {Journal of Chemical Information and Modeling},
  volume  = {59},
  number  = {8},
  pages   = {3370--3388},
  year    = {2019},
  doi     = {10.1021/acs.jcim.9b00237}
}
```

- [Original CMPNN implementation](https://github.com/SY575/CMPNN)
- [Chemprop](https://github.com/chemprop/chemprop)

The `chemprop/` directory contains code derived from these projects. We added
global features after readout, an optional self-attention readout and support
for the PredHLM input and checkpoint formats.

---

## License

The original PredHLM code uses the [MIT License](../LICENSE).
See the [Chemprop notice](chemprop/LICENSE.txt) from
[Chemprop 1.x](https://github.com/chemprop/chemprop/blob/v1.7.1/LICENSE.txt)
and the [upstream CMPNN repository](https://github.com/SY575/CMPNN)
for the third-party components.
