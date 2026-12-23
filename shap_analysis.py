"""Explain CatBoost Mordred-Interp predictions in log10 minutes using native SHAP."""
import argparse
from pathlib import Path

from catboost import Pool
import numpy as np
import pandas as pd
from rdkit import Chem

from features import transform_fold
from predict import descriptor_matrix, load_ml_folds

ROOT = Path(__file__).resolve().parent


def explain(raw, model_dir, threads):
    """Average signed contributions, expected values and predictions over folds."""
    contributions, baselines, predictions = [], [], []
    for k, (model, scaler) in enumerate(load_ml_folds(model_dir)):
        print(f'Calculating SHAP for fold {k}', flush=True)
        scaled = transform_fold(scaler, raw)
        fold = model.get_feature_importance(
            Pool(scaled, thread_count=threads), type='ShapValues',
            shap_calc_type='Regular', shap_mode='NoPreCalc', model_output='Raw',
            thread_count=threads)
        pred = model.predict(scaled, thread_count=threads)
        np.testing.assert_allclose(fold.sum(axis=1), pred, atol=1e-9, rtol=0)
        contributions.append(fold[:, :-1])
        baselines.append(fold[:, -1])
        predictions.append(pred)
    phi = np.mean(contributions, axis=0)
    base = np.mean(baselines, axis=0)
    pred = np.mean(predictions, axis=0)
    np.testing.assert_allclose(base + phi.sum(axis=1), pred, atol=1e-9, rtol=0)
    return phi, base, pred


def plot(raw, phi, importance, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    colors = LinearSegmentedColormap.from_list('value', ['#1165c6', '#7856a4', '#de244c'])
    rng = np.random.default_rng(42)
    fig, (bar, bees) = plt.subplots(1, 2, sharey=True, figsize=(12, max(3, .34 * len(importance) + 1.4)),
                                    gridspec_kw={'width_ratios': [1, 1.45]}, layout='constrained')
    rows = np.arange(len(importance))
    bar.barh(rows, importance.mean_abs_shap, color='#245777', height=.6)
    bar.set_yticks(rows, importance.feature)
    bar.invert_yaxis()
    bar.set_xlabel('Mean |SHAP value|')
    bees.axvline(0, color='#778b9d', linewidth=1)
    bees.set_xlabel('Contribution to predicted log₁₀ half-life (minutes)')
    width = max(1e-10, np.ptp(phi[:, importance.index]) / 120)
    for y, col in enumerate(importance.index):
        values = phi[:, col]
        observed = raw[:, col]
        valid = np.isfinite(observed)
        color = np.full(len(raw), .5)
        if valid.any():
            lo, hi = np.percentile(observed[valid], [5, 95])
            if lo == hi:
                lo, hi = observed[valid].min(), observed[valid].max()
            if hi > lo:
                color[valid] = np.clip((observed[valid] - lo) / (hi - lo), 0, 1)
        # A beeswarm preserves each contribution on the horizontal axis.
        bins = np.floor(values / width).astype(int)
        labels, counts = np.unique(bins, return_counts=True)
        offsets = np.zeros(len(values))
        for label, count in zip(labels, counts):
            if count > 1:
                height = .37 * np.sqrt(count / counts.max())
                offsets[rng.permutation(np.flatnonzero(bins == label))] = np.linspace(-height, height, count)
        points = bees.scatter(values, y + offsets, c=color, cmap=colors, vmin=0, vmax=1,
                              s=12 if len(raw) < 100 else 4, edgecolors='none', alpha=.85)
    for ax in (bar, bees):
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e1e8ed', linestyle=':')
    cb = fig.colorbar(points, ax=bees, pad=.02, aspect=35)
    cb.set_ticks([0, 1], labels=['Low', 'High'])
    cb.set_label('Feature value')
    fig.savefig(out / 'shap_summary.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, required=True, help='CSV with a smiles column')
    ap.add_argument('--model_dir', type=Path, default=ROOT / 'model',
                    help='Model root or a trained CatBoost Mordred-Interp directory')
    ap.add_argument('--output_dir', type=Path, default=Path('shap_results'))
    ap.add_argument('--top_n', type=int, default=20)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--no_plot', action='store_true')
    args = ap.parse_args()
    if min(args.top_n, args.threads) < 1:
        ap.error('Use positive values for --threads and --top_n.')
    model_dir = args.model_dir
    if not (model_dir / 'interp_mordred_names.csv').is_file():
        model_dir = model_dir / 'catboost_mordred_interp'
    frame = pd.read_csv(args.input, keep_default_na=False)
    if 'smiles' not in frame or frame.empty:
        ap.error('Supply at least one SMILES in a smiles column.')
    smiles = frame.smiles.astype(str).str.strip().tolist()
    for line, text in enumerate(smiles, 2):
        mol = Chem.MolFromSmiles(text)
        if not mol or not mol.GetNumAtoms():
            ap.error(f'Invalid SMILES in record {line} (including header).')
    raw, names = descriptor_matrix(smiles, model_dir, 'interp_mordred')
    phi, base, pred = explain(raw, model_dir, args.threads)
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    identifiers = pd.DataFrame({'smiles': smiles, 'base': base, 'pred': pred})
    pd.concat([identifiers, pd.DataFrame(phi, columns=names)], axis=1).to_csv(
        out / 'shap_values.csv', index=False)
    pd.DataFrame(raw, columns=names).assign(smiles=smiles)[['smiles', *names]].to_csv(
        out / 'feature_values.csv', index=False)
    importance = pd.DataFrame({'feature': list(names), 'mean_abs_shap': np.abs(phi).mean(axis=0),
                               'mean_shap': phi.mean(axis=0)}).sort_values(
        'mean_abs_shap', ascending=False, kind='stable')
    importance.insert(0, 'rank', np.arange(1, len(names) + 1))
    importance.to_csv(out / 'shap_importance.csv', index=False)
    if not args.no_plot:
        plot(raw, phi, importance.head(args.top_n), out)
    print(f'Verified SHAP additivity for {len(pred)} rows. Baseline {base[0]:.6f}. Files in {out}')


if __name__ == '__main__':
    main()
