#!/usr/bin/env python
"""
features.py - molecular featurisation shared by train.py, predict.py and
shap_analysis.py.

Feature sets
------------
rdkit2d   RDKit 2D descriptors.
mordred   Mordred 2D descriptors.
morgan    ECFP4, 2048 bits (binary).
maccs     MACCS keys, 166 bits (binary).
interp    Interpretable set: physicochemical / constitutional RDKit
          descriptors + a predicted aqueous solubility + Extended Functional
          Group (EFG) counts.  Built so that every column is a quantity a
          chemist can read directly:
            - the binned surface-area descriptor families of RDKit
              (PEOE_VSA*, SMR_VSA*, SlogP_VSA*, EState_VSA*, VSA_EState*) are
              excluded because an individual bin has no stand-alone meaning;
            - the RDKit `fr_*` fragment counts are excluded because the EFG
              decomposition covers the same information with a complete,
              non-overlapping fragmentation of the molecule;
            - EFG counts (Lu et al., github.com/HelloJocelynLu/EFGs, after
              Ertl, J Cheminform 2017, 9:36) are added over a vocabulary
              learned on the training set only.
interp_mordred   Selected Mordred physicochemical and structural descriptors,
                 including FilterItLogS, plus the same train-defined EFG counts.

Redundancy reduction (`reduce_descriptors`)
-------------------------------------------
For the descriptor sets, constant columns are dropped and columns correlated
at |Pearson r| > 0.95 are grouped into connected components, keeping one
representative per component.  Both statistics are computed over the training
molecules only.
"""
from __future__ import annotations

import json
import os
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, MACCSkeys

RDLogger.logger().setLevel(RDLogger.CRITICAL)

INTERP_TYPES = ('interp', 'interp_mordred')
FEATURE_TYPES = ('rdkit2d', 'mordred', 'morgan', 'maccs', *INTERP_TYPES)
FINGERPRINT_TYPES = ('morgan', 'maccs')
DESCRIPTOR_TYPES = ('rdkit2d', 'mordred', *INTERP_TYPES)
DESCRIPTOR_MISSING_POLICY = 'fold_mean_v1'

# Ipc grows factorially with molecule size and overflows to ~1e31.
RDKIT2D_DENY = {'Ipc'}

# binned surface-area families excluded from the interpretable set
_BINNED_PREFIXES = ('PEOE_VSA', 'SMR_VSA', 'SlogP_VSA', 'EState_VSA', 'VSA_EState')

_INTERP_MORDRED_FAMILIES = {
    'Aromatic', 'AtomCount', 'BondCount', 'CarbonTypes', 'HydrogenBond',
    'LogS', 'McGowanVolume', 'RingCount', 'RotatableBond', 'SLogP',
    'TopoPSA', 'Weight',
}

CORR_THRESHOLD = 0.95


# ---------------------------------------------------------------------------
# RDKit 2D
# ---------------------------------------------------------------------------
def _rdkit2d_descriptors():
    """(name, fn) pairs, de-duplicated and with Ipc excluded."""
    seen, out = set(), []
    for name, fn in Descriptors._descList:
        if name in RDKIT2D_DENY or name in seen:
            continue
        seen.add(name)
        out.append((name, fn))
    return out


def _is_interpretable(name: str) -> bool:
    return not name.startswith(_BINNED_PREFIXES) and not name.startswith('fr_')


# ---------------------------------------------------------------------------
# Extended functional groups
# ---------------------------------------------------------------------------
def efg_fragments(smiles: str):
    """Multiset of EFG fragment labels for one molecule."""
    from EFGs import mol2frag
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    try:
        a, b = mol2frag(mol)
    except Exception:
        return []
    return list(a) + list(b)


def build_efg_vocabulary(smiles, min_count: int = 10):
    """EFG labels occurring in at least `min_count` training molecules."""
    counts = Counter()
    for s in smiles:
        counts.update(set(efg_fragments(s)))
    return sorted([f for f, n in counts.items() if n >= min_count])


def efg_counts(smiles, vocabulary):
    index = {f: i for i, f in enumerate(vocabulary)}
    X = np.zeros((len(smiles), len(vocabulary) + 1), dtype=float)
    for i, s in enumerate(smiles):
        for frag, n in Counter(efg_fragments(s)).items():
            j = index.get(frag)
            if j is None:
                X[i, -1] += n            # fragments outside the vocabulary
            else:
                X[i, j] = n
    return X


# ---------------------------------------------------------------------------
# Feature matrices
# ---------------------------------------------------------------------------
def _drop_abnormal(df: pd.DataFrame):
    """Select complete numeric training columns before correlation filtering."""
    bad = [c for c in df.columns
           if df[c].isnull().any()
           or not df[c].apply(lambda x: isinstance(x, (int, float, np.integer, np.floating))
                              and np.isfinite(x)).all()]
    return df.drop(columns=bad), bad


def transform_fold(scaler, X):
    """Impute individual missing cells with this fold's fitted training means.

    Keep the raw input unchanged so every fold can use its own scaler.
    """
    valid = np.isfinite(X)
    if not valid.all():
        if scaler.mean_ is None or not np.isfinite(scaler.mean_).all():
            raise ValueError('Missing finite training means in the fold scaler')
        X = np.where(valid, X, scaler.mean_)
    return scaler.transform(X)


def build_features(smiles, feature_type: str, names_in=None, efg_vocabulary=None,
                   n_jobs: int = 1, strict: bool = False):
    """Return (X, column_names).  `names_in` selects an exact column set.

    Training selects complete descriptor columns. With a saved `names_in`
    schema, keep every valid cell and mark missing cells as NaN until
    `transform_fold` applies each model's training means. In strict mode
    a descriptor unavailable in the installed toolkit raises an error.
    """
    smiles = list(smiles)

    if feature_type == 'rdkit2d':
        desc = _rdkit2d_descriptors()
        df = _descriptor_frame(smiles, desc, n_jobs)

    elif feature_type == 'interp':
        desc = [(n, f) for n, f in _rdkit2d_descriptors() if _is_interpretable(n)]
        df = _descriptor_frame(smiles, desc, n_jobs)
        df['FilterItLogS'] = _filterit_logs(smiles, n_jobs)
    elif feature_type in ('mordred', 'interp_mordred'):
        from mordred import Calculator, descriptors as mordred_descriptors
        calc = Calculator(mordred_descriptors, ignore_3D=True)
        if feature_type == 'interp_mordred':
            selected = [d for d in calc.descriptors
                        if type(d).__module__.rsplit('.', 1)[-1] in _INTERP_MORDRED_FAMILIES
                        or str(d) == 'LabuteASA']
            calc = Calculator(selected, ignore_3D=True)
        df = _mordred_frame(smiles, calc, n_jobs)

    elif feature_type == 'morgan':
        arr = np.zeros((len(smiles), 2048), dtype=np.int8)
        tmp = np.zeros(2048, dtype=np.int8)
        for i, s in enumerate(smiles):
            fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), radius=2, nBits=2048)
            DataStructs.ConvertToNumpyArray(fp, tmp)
            arr[i] = tmp
        return arr.astype(float), None

    elif feature_type == 'maccs':
        arr = np.zeros((len(smiles), 166), dtype=np.int8)
        tmp = np.zeros(167, dtype=np.int8)
        for i, s in enumerate(smiles):
            DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(Chem.MolFromSmiles(s)), tmp)
            arr[i] = tmp[1:]
        return arr.astype(float), None

    else:
        raise ValueError(f'Unknown feature type: {feature_type}')

    if feature_type in INTERP_TYPES:
        if efg_vocabulary is None:
            raise ValueError(f"feature_type='{feature_type}' needs an EFG vocabulary")
        efg = efg_counts(smiles, efg_vocabulary)
        efg_names = [f'EFG:{f}' for f in efg_vocabulary] + ['EFG:other']
        df = pd.concat([df, pd.DataFrame(efg, columns=efg_names, index=df.index)], axis=1)

    if names_in is None:
        df, _ = _drop_abnormal(df)
        return df.values.astype(float), list(df.columns)

    names = list(names_in)
    unavailable = [c for c in names if c not in df.columns]
    if unavailable:
        msg = (f'{len(unavailable)} descriptor(s) required by the model are not '
               f'produced by the installed toolkit: {unavailable[:8]}'
               f'{" ..." if len(unavailable) > 8 else ""}. This usually means the '
               f'RDKit/Mordred version differs from the one used for training.')
        if strict:
            raise RuntimeError(msg)
        warnings.warn(msg)
    aligned = df.reindex(columns=names).apply(pd.to_numeric, errors='coerce')
    X = aligned.to_numpy(dtype=float, na_value=np.nan)
    missing = ~np.isfinite(X)
    if missing.any():
        X = np.where(missing, np.nan, X)
        warnings.warn(f'{missing.sum()} missing descriptor value(s) across '
                      f'{missing.any(axis=1).sum()} molecule(s) will use fold training means')
    return X, names


def _chunk_rows(args):
    names, chunk = args
    lookup = dict(_rdkit2d_descriptors())
    fns = [lookup[n] for n in names]
    return [[fn(Chem.MolFromSmiles(s)) for fn in fns] for s in chunk]


def _descriptor_frame(smiles, desc, n_jobs):
    names = [n for n, _ in desc]
    if n_jobs > 1 and len(smiles) > 200:
        from joblib import Parallel, delayed
        k = max(1, len(smiles) // (n_jobs * 4))
        chunks = [smiles[i:i + k] for i in range(0, len(smiles), k)]
        out = Parallel(n_jobs=n_jobs)(delayed(_chunk_rows)((names, c)) for c in chunks)
        rows = [r for part in out for r in part]
    else:
        rows = [[fn(Chem.MolFromSmiles(s)) for _, fn in desc] for s in smiles]
    return pd.DataFrame(rows, columns=names)


def _mordred_frame(smiles, calc, n_jobs):
    """Use process-local Mordred calculators for each chunk."""
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    if n_jobs > 1 and len(mols) > 200:
        from joblib import Parallel, delayed
        k = max(1, len(mols) // (n_jobs * 4))
        chunks = [mols[i:i + k] for i in range(0, len(mols), k)]
        parts = Parallel(n_jobs=n_jobs)(
            delayed(lambda c: calc.pandas(c, nproc=1, quiet=True))(c) for c in chunks)
        return pd.concat(parts, ignore_index=True)
    return calc.pandas(mols, nproc=1, quiet=True)


def _filterit_logs(smiles, n_jobs=1):
    """Predicted aqueous solubility (Mordred's FilterItLogS)."""
    from mordred import Calculator
    from mordred.LogS import LogS
    calc = Calculator([LogS()], ignore_3D=True)
    out = _mordred_frame(smiles, calc, n_jobs)
    return pd.to_numeric(out.iloc[:, 0], errors='coerce').values


# ---------------------------------------------------------------------------
# Redundancy reduction
# ---------------------------------------------------------------------------
def reduce_descriptors(X: np.ndarray, names, threshold: float = CORR_THRESHOLD,
                       prefer=None):
    """Drop constant columns, then keep one representative per |r|>threshold
    connected component.  Returns (kept_names, report)."""
    df = pd.DataFrame(X, columns=names)
    constant = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    df = df.drop(columns=constant)

    corr = df.corr().abs().fillna(0.0).values
    np.fill_diagonal(corr, 0.0)
    cols = list(df.columns)
    adj = {c: set() for c in cols}
    for i in range(len(cols)):
        for j in np.where(corr[i] > threshold)[0]:
            if j > i:
                adj[cols[i]].add(cols[j])
                adj[cols[j]].add(cols[i])

    prefer = prefer or (lambda c: 0)
    seen, kept, clusters = set(), [], []
    for c in cols:
        if c in seen:
            continue
        stack, comp = [c], []
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            comp.append(u)
            stack.extend(adj[u] - seen)
        comp = sorted(comp)
        rep = sorted(comp, key=lambda c2: (prefer(c2), cols.index(c2)))[0]
        kept.append(rep)
        if len(comp) > 1:
            clusters.append({'representative': rep, 'members': comp})
    kept = [c for c in cols if c in set(kept)]
    report = {'n_input': len(names), 'n_constant': len(constant),
              'constant': constant, 'n_kept': len(kept),
              'clusters': clusters, 'threshold': threshold}
    return kept, report


def save_reduction(path, kept, report):
    with open(path, 'w') as fh:
        json.dump({'kept': list(kept), 'report': report}, fh, indent=1)


def load_reduction(path):
    with open(path) as fh:
        return json.load(fh)['kept']
