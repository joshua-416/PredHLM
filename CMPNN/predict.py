"""Predict with a CMPNN checkpoint directory. Run this file with the DL Python."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

from chemprop.data import MoleculeDataset, StandardScaler
from chemprop.data.utils import get_data_from_smiles
from chemprop.models import build_model
from train import compute_global_features, read_global_features_table

RDLogger.DisableLog("rdApp.warning")


def set_features(data, raw, scaler):
    """Use fold means only for missing continuous feature cells."""
    if scaler is None:
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite feature value without a fitted scaler")
        scaled = raw
    else:
        filled = np.where(np.isfinite(raw), raw, scaler.means)
        scaled = np.asarray(scaler.transform(filled), dtype=float)
        if not np.isfinite(scaled).all():
            raise ValueError("A scaled CMPNN descriptor is nonfinite")
    for dp, row in zip(data, scaled):
        dp.set_features(row)


def batches(frame, data, mode, batch_size):
    """Keep the original GRU padding for evaluation and avoid it for new molecules."""
    groups = defaultdict(list)
    if mode == "auto" and "cmpnn_batch" in frame:
        print("CMPNN uses the recorded evaluation groups in cmpnn_batch.")
        for i, group in enumerate(frame.cmpnn_batch):
            if not str(group).strip():
                raise ValueError("Missing cmpnn_batch group")
            groups[group].append(i)
        if any(len(idx) > batch_size for idx in groups.values()):
            raise ValueError("A recorded group exceeds the CMPNN batch size")
    elif mode == "sequential":
        print(f"CMPNN uses input order, {batch_size} per batch. Padding can change predictions.")
        groups[0] = list(range(len(data)))
    else:
        print("CMPNN groups molecules by atom count to avoid GRU padding. "
              "Use the supplied cmpnn_batch column to reproduce the paper.")
        for i, dp in enumerate(data):
            groups[dp.mol.GetNumAtoms()].append(i)
    return [idx[start:start + batch_size] for idx in groups.values()
            for start in range(0, len(idx), batch_size)]


def get_features(directory, smiles, table, consensus):
    meta = json.loads((directory / "global_features_names.json").read_text())
    generator, names = meta["generator"], meta["kept_names"]
    if table:
        columns, features = read_global_features_table(table, smiles, generator)
    else:
        columns, features = compute_global_features(generator, smiles)
    if consensus and (generator != "morgan" or len(names) != 2048 or names != columns):
        raise ValueError("Expected the 2,048-bit Morgan fingerprint in training order")
    return features[:, [columns.index(c) for c in names]]


def scaler(state):
    return StandardScaler(state["means"], state["stds"]) if state is not None else None


def predict(frame, args):
    paths = sorted(args.checkpoint_dir.glob("fold_*/best_model.pt"))
    if not paths:
        raise FileNotFoundError(f"No fold checkpoints in {args.checkpoint_dir}")
    if args.consensus and [p.parent.name for p in paths] != [f"fold_{i}" for i in range(5)]:
        raise ValueError("Consensus requires five CMPNN folds numbered 0 to 4")
    device = "cpu" if args.gpu < 0 else f"cuda:{args.gpu}"
    if args.gpu >= 0:
        torch.cuda.set_device(args.gpu)
    smiles = frame.smiles.tolist()
    data = get_data_from_smiles(smiles)
    if data.smiles() != smiles:
        raise ValueError("CMPNN could not parse every input. Check the SMILES.")
    predictions = np.empty((len(paths), len(smiles)))
    attention = []
    for fold, path in enumerate(paths):
        # Only load trusted checkpoints. These files include the training Namespace.
        state = torch.load(path, map_location="cpu", weights_only=False)
        config = state["args"]
        config.cuda = args.gpu >= 0
        if args.consensus and not (config.self_attention and config.use_input_features):
            raise ValueError("Expected a self-attention CMPNN with global features")
        if fold == 0:
            groups = batches(frame, data, args.batching, args.batch_size or config.batch_size)
            if config.use_input_features:
                raw = get_features(args.checkpoint_dir, smiles, args.global_features_table,
                                   args.consensus)
        if config.use_input_features:
            set_features(data, raw, scaler(state["features_scaler"]))
        model = build_model(config)
        model.load_state_dict(state["state_dict"], strict=True)
        model.to(device).eval()
        target = scaler(state["data_scaler"])
        if args.attention:
            if not config.self_attention:
                raise ValueError("This checkpoint has no self-attention readout")
            attention.append([None] * len(smiles))
        with torch.inference_mode():
            for idx in groups:
                batch = MoleculeDataset([data[i] for i in idx])
                y = model(batch.smiles(), batch.features()).cpu().numpy()
                if target is not None:
                    y = target.inverse_transform(y)
                predictions[fold, idx] = y.ravel()
                if args.attention:
                    weights = model.encoder.encoder.attn_readout.last_attention_weights
                    for i, w in zip(idx, weights):
                        attention[fold][i] = w.tolist()
    if not np.isfinite(predictions).all():
        raise ValueError("A CMPNN fold produced nonfinite predictions")
    out = frame.copy()
    out["pred"] = predictions.mean(axis=0)
    out["pred_std"] = predictions.std(axis=0)
    out["pred_half_life_min"] = 10.0 ** out.pred
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_path, index=False)
    if args.attention:
        destination = args.output_path.with_name(args.output_path.stem + "_attention.json")
        records = [dict(smiles=s, pred=float(out.pred.iloc[i]),
                        atom_weights=np.mean([a[i] for a in attention], axis=0).tolist())
                   for i, s in enumerate(smiles)]
        destination.write_text(json.dumps(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--smiles_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--global_features_table")
    parser.add_argument("--gpu", type=int, default=-1, help="Use -1 for CPU")
    parser.add_argument("--batch_size", type=int, help="Default is the training batch size")
    parser.add_argument("--batching", choices=["auto", "size", "sequential"], default="auto")
    parser.add_argument("--attention", action="store_true", help="Export per-atom attention weights")
    parser.add_argument("--consensus", action="store_true", help="Check the PredHLM architecture")
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch_size must be positive")
    frame = pd.read_csv(args.smiles_path, dtype=str, keep_default_na=False)
    predict(frame, args)


if __name__ == "__main__":
    main()
