# Released models

The [manifest](manifest.json) pins the repository, release tag and SHA-256
digest of every archive and installed file. The model folders are local
installations excluded from Git. Run these commands from the project root.

```bash
python download_models.py --model consensus
python download_models.py --model interp
python download_models.py --verify
```

To install from locally saved release assets, run
`python download_models.py --from_dir /path/to/release_assets`.
Use `--model_dir` to select another destination and pass it to
`predict.py` as well. To apply the published review flags to a verified copy
of the same weights at a different path, pass `--thresholds configs/ad_thresholds.json`
and use the supplied random training set. A changed local file requires explicit `--force`
to replace it. Install into an empty directory to keep custom weights separate.
Only load checkpoints from trusted sources. The model formats use Python
object serialization.

| Archive | Files after installation |
|---|---|
| `xgboost_mordred.zip` | Five models and scalers, 558-column order and descriptor reduction record |
| `cmpnn_attn_morgan.zip` | Five graph checkpoints with target scalers and the Morgan feature schema |
| `unimol2_84m.zip` | Five fine-tuned checkpoints, configuration, target scaler and [DP Technology's MIT license](../Transformers/LICENSE-Uni-Mol.txt) |
| `catboost_mordred_interp.zip` | Five models and scalers, 339-column order, reduction record and EFG vocabulary |

The [Uni-Mol2](https://huggingface.co/dptech/Uni-Mol2) component is fine-tuned
from the 84M checkpoint. The [graph component](../CMPNN/README.md) uses a
modified CMPNN implementation. All four components used the
[random training split](../data/training.csv) and the same five validation folds.
