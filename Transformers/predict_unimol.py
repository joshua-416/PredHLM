"""Run the five locally fine-tuned Uni-Mol2 folds using the DL Python."""
import argparse
from collections import defaultdict
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
import torch
import yaml
from unimol_tools.data.conformer import UniMolV2Feature
from unimol_tools.models.unimolv2 import UniMolV2Model


def encode(generator, smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not 0 < mol.GetNumHeavyAtoms() <= generator.max_atoms:
            raise ValueError("Invalid or oversized structure")
        features, _ = generator.single_process(smiles)
        xyz = features["src_coord"]
        if not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError("Invalid coordinates")
        return features
    except (ValueError, RuntimeError, IndexError, AssertionError) as exc:
        warnings.warn(f"Could not generate Uni-Mol2 input for {smiles!r} ({exc})")
        return None


def batch_groups(frame, bs, mode):
    """Recover evaluation groups or form equal-size groups for arbitrary CSVs."""
    recorded = mode == "auto" and "unimol_batch" in frame
    if recorded:
        print("Uni-Mol2 uses recorded evaluation groups and padding.", flush=True)
        keys = frame.unimol_batch
        if ("unimol_pad_atoms" not in frame or keys.isna().any() or
                (keys.astype(str).str.strip() == "").any()):
            raise ValueError("Supply both unimol_batch and unimol_pad_atoms")
    elif mode == "sequential":
        print(f"Uni-Mol2 uses input order, {bs} per batch. Padding can change predictions.")
        keys = [0] * len(frame)
    else:
        print("Uni-Mol2 groups inputs by heavy atom count to avoid padding.", flush=True)
        keys = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in frame.smiles]
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    batches = []
    for idx in groups.values():
        width = None
        if recorded:
            sizes = {int(frame.unimol_pad_atoms.iloc[i]) for i in idx}
            if len(sizes) != 1 or not 1 <= min(sizes) <= 128 or len(idx) > bs:
                raise ValueError("Invalid Uni-Mol2 batch size or padding width")
            width = sizes.pop()
        batches.extend((idx[i:i+bs], width) for i in range(0, len(idx), bs))
    return batches


def collate(model, rows, width):
    """Restore zero padding after exclusions, including both axes of pair features."""
    batch = model.batch_collate_fn([(row, [0.]) for row in rows])[0]
    if width is None:
        return batch
    extra = width - batch["atom_mask"].shape[1]
    if extra < 0:
        raise ValueError("An input molecule exceeds its recorded unimol_pad_atoms")
    if extra:
        for key, tensor in batch.items():
            shape = list(tensor.shape)
            shape[1] += extra
            if key in ("pair_type", "edge_feat", "shortest_path", "attn_bias"):
                shape[2] += extra
            padded = tensor.new_zeros(shape)
            padded[tuple(slice(0, n) for n in tensor.shape)] = tensor
            batch[key] = padded
    return batch


def predict(frame, directory, device, n_jobs, mode, return_folds=False):
    """Return one mean or all five fold predictions plus planar-coordinate flags."""
    directory = Path(directory)
    config = yaml.safe_load((directory / "config.yaml").read_text())
    if (config["model_size"] != "84m" or config["model_name"] != "unimolv2"
            or config["kfold"] != 5):
        raise ValueError("Expected a five-fold Uni-Mol2 84M regression ensemble")
    bs = config["batch_size"]
    groups = batch_groups(frame, bs, mode)
    smiles = frame.smiles.tolist()
    seed = config["seed"]
    np.random.seed(seed)
    generator = UniMolV2Feature(seed=seed, remove_hs=config["remove_hs"])
    scaler = joblib.load(directory / "target_scaler.ss")
    paths = [str(directory / f"model_{k}.pth") for k in range(5)]
    # A local path bypasses the base-model download performed by the constructor.
    model = UniMolV2Model(output_dim=1, model_size=config["model_size"],
                          remove_hs=config["remove_hs"], pretrained_model_path=paths[0])
    model.to(device).eval()
    predictions = np.full((5, len(smiles)), np.nan)
    flat = np.zeros(len(smiles), dtype=bool)
    # Bound feature memory without splitting any recorded batches.
    for start in range(0, len(groups), 128):
        chunk = groups[start:start + 128]
        indices = [i for group, _ in chunk for i in group]
        rows = joblib.Parallel(n_jobs=n_jobs, prefer="threads")(
            joblib.delayed(encode)(generator, smiles[i]) for i in indices)
        features = dict(zip(indices, rows))
        idx, batches = [], []
        for group, width in chunk:
            valid = [i for i in group if features[i] is not None]
            if valid:
                batches.append(collate(model, [features[i] for i in valid], width))
                idx.extend(valid)
        if not batches:
            continue
        for i in idx:
            flat[i] = not features[i]["src_coord"][:, 2].any()
        for fold, path in enumerate(paths):
            model.load_pretrained_weights(path, strict=True)
            outputs = []
            with torch.inference_mode():
                for batch in batches:
                    y = model(**{key: v.to(device) for key, v in batch.items()})
                    outputs.append(y.cpu().numpy())
            pred = scaler.inverse_transform(np.concatenate(outputs).astype(float)).ravel()
            if not np.isfinite(pred).all():
                raise ValueError(f"Nonfinite prediction from {path}")
            predictions[fold, idx] = pred
    return (predictions if return_folds else predictions.mean(axis=0)), flat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--smiles_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--n_jobs", type=int, default=2)
    parser.add_argument("--batching", choices=["auto", "size", "sequential"], default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    frame = pd.read_csv(args.smiles_path, dtype=str, keep_default_na=False)
    frame["pred"], frame["unimol_2d_fallback"] = predict(
        frame, args.checkpoint_dir, args.device, args.n_jobs, args.batching)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_path, index=False)


if __name__ == "__main__":
    main()
