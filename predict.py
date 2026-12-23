#!/usr/bin/env python
"""Predict log10 HLM half-life (minutes) and evaluate any supplied value or label.

Run in the ML environment. For consensus, set PREDHLM_DL_PYTHON to the Python
executable in the DL environment or provide --dl_python. Only load trusted models.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import confusion_matrix, matthews_corrcoef, r2_score, roc_auc_score

import features

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "model"
EXTERNAL_SOURCES = ("astrazeneca", "biogen", "polaris")
STABLE = np.log10(30.0)


def descriptor_matrix(smiles, directory, feature, n_jobs=1):
    """Return raw values in saved training order. Imputation is fold-specific."""
    directory = Path(directory)
    names = pd.read_csv(directory / f"{feature}_names.csv", keep_default_na=False).Descriptor.tolist()
    vocab = None
    if feature in features.INTERP_TYPES:
        vocab = json.loads((directory / "efg_vocabulary.json").read_text())
    return features.build_features(smiles, feature, names_in=names, efg_vocabulary=vocab,
                                   n_jobs=n_jobs, strict=True)


def load_ml_folds(directory):
    for k in range(5):
        path = Path(directory) / f"fold_{k}"
        yield joblib.load(path / "model.pkl"), joblib.load(path / "scaler.pkl")


def ml_predictions(smiles, directory, feature, n_jobs):
    x, _ = descriptor_matrix(smiles, directory, feature, n_jobs)
    folds = []
    for model, scaler in load_ml_folds(directory):
        values = features.transform_fold(scaler, x)
        if feature == "mordred":
            model.set_params(n_jobs=n_jobs)
            y = model.predict(values)
        else:
            y = model.predict(values, thread_count=n_jobs)
        folds.append(np.asarray(y, dtype=float))
    if not np.isfinite(folds).all():
        raise ValueError("A descriptor model produced nonfinite predictions")
    return np.stack(folds)


def compute_sdc(query_smiles, train_smiles):
    """Sum exp(-3(1-T)/T) across training ECFP4 similarities, with zero weight at T=0."""
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=False)

    def fingerprint(s):
        mol = Chem.MolFromSmiles(s)
        if mol is None or not mol.GetNumHeavyAtoms():
            raise ValueError(f"Invalid SDC reference or query SMILES {s!r}")
        return generator.GetFingerprint(mol)

    reference = [fingerprint(s) for s in train_smiles]
    if not reference:
        raise ValueError("Empty SDC training reference")
    scores = []
    for s in query_smiles:
        t = np.asarray(DataStructs.BulkTanimotoSimilarity(fingerprint(s), reference))
        t = t[t > 0]
        scores.append(np.exp(-3 * (1 - t) / t).sum())
    return np.asarray(scores)


def neural_predictions(frame, args):
    """Exchange only unique structures, optional batch IDs and predictions with the DL workers."""
    python = shutil.which(args.dl_python)
    if not python:
        raise ValueError(f"Cannot locate DL interpreter {args.dl_python!r}. Set --dl_python.")
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = str(args.n_jobs)
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        frame.to_csv(path / "input.csv", index=False)

        def worker(script, key, extra):
            output = path / f"{key}.csv"
            cmd = [os.path.abspath(python), "-B", str(ROOT / script),
                   "--checkpoint_dir", str(args.model_dir.resolve() / key),
                   "--smiles_path", str(path / "input.csv"), "--output_path", str(output), *extra]
            try:
                subprocess.run(cmd, env=env, cwd=tmp, check=True)
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"{key} failed. Check the DL environment and checkpoint files.") from exc
            result = pd.read_csv(output, dtype={"smiles": str}, float_precision="round_trip")
            if result.smiles.tolist() != frame.smiles.tolist():
                raise ValueError(f"{key} changed the input rows")
            return result

        graph = worker("CMPNN/predict.py", "cmpnn_attn_morgan", [
            "--gpu", "0" if args.device == "cuda" else "-1",
            "--batching", args.cmpnn_batching, "--consensus"])
        uni = worker("Transformers/predict_unimol.py", "unimol2_84m", [
            "--device", args.device, "--n_jobs", str(args.n_jobs),
            "--batching", args.unimol_batching])
    return graph.pred, uni.pred, uni.unimol_2d_fallback


def predict_unique(frame, args):
    """Predict once per distinct input string and restore repeated measurements later."""
    interpret = args.model == "interp"
    feature = "interp_mordred" if interpret else "mordred"
    directory = args.model_dir / ("catboost_mordred_interp" if interpret else "xgboost_mordred")
    smiles = frame.smiles.tolist()
    folds = ml_predictions(smiles, directory, feature, args.n_jobs)
    result = pd.DataFrame(index=frame.index)
    if interpret:
        result["pred"] = folds.mean(axis=0)
        result["fold_std"] = folds.std(axis=0)
    else:
        print("Running CMPNN and Uni-Mol2...", flush=True)
        graph, uni, flat = neural_predictions(frame, args)
        result["pred_xgboost"] = folds.mean(axis=0)
        result["pred_cmpnn"] = graph
        result["pred_unimol2"] = uni
        result["unimol_2d_fallback"] = flat.astype("boolean")
        members = result[["pred_xgboost", "pred_cmpnn", "pred_unimol2"]].to_numpy()
        result["pred"] = members.mean(axis=1)
        result["ensemble_sd"] = members.std(axis=1, ddof=0)
    result["pred_half_life_min"] = 10.0 ** result.pred
    result["pred_label"] = (result.pred > STABLE).astype("Int64")
    print("Computing SDC against the training set...", flush=True)
    reference = pd.read_csv(args.train, usecols=["smiles"], keep_default_na=False)
    result["sdc"] = compute_sdc(smiles, reference.smiles)
    if not interpret:
        # The supplied thresholds were calibrated only for the released random split.
        threshold_path = args.thresholds
        if (threshold_path is None and args.model_dir.resolve() == MODELS.resolve()
                and args.train.resolve() == (DATA / "training.csv").resolve()):
            threshold_path = ROOT / "configs/ad_thresholds.json"
        if threshold_path is not None:
            cut = json.loads(threshold_path.read_text())
            if cut.get("ddof", 0) != 0 or cut.get("n_train", len(reference)) != len(reference):
                raise ValueError("Threshold calibration does not match the SDC reference or SD definition")
            result["review_flag"] = ((result.sdc < cut["sdc_p05"]) |
                                     (result.ensemble_sd >= cut["std_p95"])).astype("boolean")
        else:
            print("Skipping review flags for custom weights or reference. Supply calibrated --thresholds.")
    failed = ~np.isfinite(result.pred)
    if failed.any():
        result.loc[failed, :] = pd.NA
    return result


def input_status(s, consensus):
    mol = Chem.MolFromSmiles(s)
    if mol is None or not mol.GetNumHeavyAtoms():
        return "invalid_smiles"
    if consensus and mol.GetNumHeavyAtoms() > 128:
        return "exceeds_unimol_atom_limit"
    return "ok"


def predict(frame, args):
    if "smiles" not in frame or frame.empty:
        raise ValueError("Provide a non-empty CSV with a smiles column")
    smiles = frame.smiles.str.strip()
    status = smiles.map(lambda s: input_status(s, args.model == "consensus"))
    valid = status == "ok"
    if not valid.any():
        raise ValueError("No valid SMILES for this model")
    work = pd.DataFrame({"smiles": smiles[valid]})
    if args.model == "consensus":
        if args.cmpnn_batching == "auto" and "cmpnn_batch" in frame:
            work["cmpnn_batch"] = frame.loc[valid, "cmpnn_batch"]
        if args.unimol_batching == "auto" and {"unimol_batch", "unimol_pad_atoms"} & set(frame):
            for field in ("unimol_batch", "unimol_pad_atoms"):
                if field not in frame:
                    raise ValueError("Supply both unimol_batch and unimol_pad_atoms")
                work[field] = frame.loc[valid, field]
        if work.drop_duplicates().smiles.duplicated().any():
            raise ValueError("Duplicate SMILES have conflicting evaluation batch metadata")
    unique = work.drop_duplicates("smiles").reset_index(drop=True)
    print(f"Predicting {len(unique)} unique structures from {len(frame)} rows...", flush=True)
    preds = predict_unique(unique, args)
    preds.index = unique.smiles
    output = frame.copy()
    for name in preds:
        output[name] = smiles.map(preds[name])
    output["status"] = status.mask(valid & output.pred.isna(), "unimol_input_failed")
    return output


def evaluate(frame, name):
    """Score only rows with a valid prediction and a numeric reference."""
    result = {"dataset": name}
    for key in ("value", "label"):
        if key not in frame:
            continue
        target = pd.to_numeric(frame[key], errors="coerce")
        keep = np.isfinite(target) & np.isfinite(frame.pred)
        if not keep.any():
            continue
        y = target[keep].to_numpy()
        p = frame.pred[keep].to_numpy()
        if key == "value":
            result.update(n=len(y), RMSE=np.sqrt(np.mean((p - y) ** 2)), MAE=np.abs(p - y).mean(),
                          R2=r2_score(y, p) if len(y) > 1 and np.ptp(y) else np.nan)
        else:
            if not np.isin(y, [0, 1]).all():
                raise ValueError("Classification labels must be 0 or 1")
            positive = (p > STABLE).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, positive, labels=[0, 1]).ravel()
            result.update(n_classification=len(y), accuracy=(tp + tn) / len(y),
                          sensitivity=tp / (tp + fn) if tp + fn else np.nan,
                          specificity=tn / (tn + fp) if tn + fp else np.nan,
                          MCC=matthews_corrcoef(y, positive) if np.ptp(y) else np.nan,
                          ROC_AUC=roc_auc_score(y, p) if np.ptp(y) else np.nan)
    return result


def read_inputs(args):
    if args.input:
        paths = [args.input]
    elif args.dataset == "test":
        paths = [DATA / "test.csv"]
    elif args.dataset == "classification":
        paths = [DATA / "external/classification.csv"]
    else:
        paths = [DATA / "external" / f"{s}.csv" for s in EXTERNAL_SOURCES]
    if any(p.resolve() == args.output.resolve() for p in [*paths, args.train]):
        raise ValueError("Choose an output path different from the input and training CSVs")
    # Read identifiers as strings so leading zeroes and missing values survive export.
    return pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False, skip_blank_lines=False)
                      for p in paths], ignore_index=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["consensus", "interp"], default="consensus")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="CSV containing smiles and optional value or label")
    source.add_argument("--dataset", choices=["test", "classification", "external"],
                        help="Evaluate the released random test, binary labels or three regression sets")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--model_dir", type=Path, default=MODELS)
    parser.add_argument("--train", type=Path, default=DATA / "training.csv", help="SDC reference")
    parser.add_argument("--thresholds", type=Path, help="Calibrated SDC and ensemble SD cutoffs (JSON)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dl_python", default=os.getenv("PREDHLM_DL_PYTHON", sys.executable))
    parser.add_argument("--n_jobs", type=int, default=2)
    parser.add_argument("--cmpnn_batching", choices=["auto", "size", "sequential"], default="auto",
                        help="auto honors cmpnn_batch if present and otherwise groups by atom count. "
                             "size forces atom-count groups. sequential uses the training batch size.")
    parser.add_argument("--unimol_batching", choices=["auto", "size", "sequential"], default="auto",
                        help="auto honors unimol_batch and unimol_pad_atoms when supplied, otherwise "
                             "uses heavy atom counts. sequential uses the training batch size.")
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error("--n_jobs must be positive")
    return args


def main():
    args = parse_args()
    try:
        frame = read_inputs(args)
        if args.input and args.input.resolve() == (DATA / "scaffold_test.csv").resolve():
            if args.train.resolve() == (DATA / "training.csv").resolve() or args.model_dir.resolve() == MODELS.resolve():
                raise ValueError("Use scaffold-trained models and --train data/scaffold_train.csv "
                                 "to evaluate the scaffold test set.")
        out = predict(frame, args)
        if args.dataset == "external":
            scores = [evaluate(group, name) for name, group in out.groupby("dataset", sort=False)]
        else:
            scores = [evaluate(out, args.dataset or args.input.stem)]
        if any(len(score) > 1 for score in scores):
            print(pd.DataFrame(scores).to_string(index=False, float_format=lambda x: f"{x:.6f}"))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.output, index=False)
        print(f"Saved {len(out)} rows to {args.output}. Status counts {out.status.value_counts().to_dict()}")
    except FileNotFoundError as exc:
        raise SystemExit(f"{exc}\nFor released weights run python download_models.py --model {args.model}") from exc
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
