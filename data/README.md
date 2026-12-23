# PredHLM data

The regression target `value` is **log10 of the HLM half-life in minutes**.
Use `10 ** value` to recover minutes. All CSV files use UTF-8. Read identifiers
as strings to preserve leading zeros. Empty metadata cells indicate missing
or inapplicable information.

Run `python data/verify.py` from the repository root to check the measurement
conversions, structure-level targets, split membership, overlap, external
labels and clearance conversions. The script checks the 11 study files against
[their SHA-256 digests](checksums.sha256) and uses only the Python standard
library. The [prediction test](../tests/test_prediction.py) checks the example
against the model outputs separately.

## Internal splits

| File | Rows | Use |
|---|---:|---|
| [dataset_curated.csv](dataset_curated.csv) | 18,012 | One target per standardized SMILES with membership in both splits |
| [training.csv](training.csv) | 16,211 | Random split training and SDC reference for the released models |
| [test.csv](test.csv) | 1,800 | Random split evaluation with the released models |
| [scaffold_train.csv](scaffold_train.csv) | 16,211 | Separate scaffold training run |
| [scaffold_test.csv](scaffold_test.csv) | 1,800 | Evaluation of models trained on the scaffold split |

**Use the matching training set.** The released weights saw 1,620 of the
scaffold test structures during random-split training. Retrain on
`scaffold_train.csv` before evaluating the scaffold test set.

The two 90/10 splits used seed 1234. In each split, one of 1,801 candidate
test structures shared a full Standard InChIKey with the training set. The
integrated table marks this row `excluded_overlap` in `random_split` or
`scaffold_split`. Neither evaluation CSV includes its respective excluded row.

The training column `cv_fold` gives the validation fold (0–4) shared by all
models. Random CV used a shuffled K-fold split with seed 42. Scaffold splitting
used Bemis–Murcko scaffolds without chirality. Acyclic structures form one
group with an empty scaffold string. We assigned intact training scaffolds
in descending size order to the smallest fold. Four pairs of different
SMILES with matching Standard InChIKeys span validation folds in each split.
Use the held-out sets for evaluation.

## Measurement history

[measurements.csv](measurements.csv) contains the 20,004 retained measurements.
Join to the integrated table on `smiles`. [excluded_measurements.csv](excluded_measurements.csv)
records the source identifiers, reported values and first exclusion reason for
development records omitted during curation. It contains no external test data.

| Source | Screened | Excluded at screening | Reported half-lives retained | Converted half-lives retained |
|---|---:|---:|---:|---:|
| ChEMBL 37 | 20,206 | 4,225 | 8,856 | 7,125 |
| PubChem | 988 | 339 | 562 | 87 |
| Korea Chemical Bank (KCB) | 3,954 | 580 | 0 | 3,374 |
| **Total** | **25,148** | **5,144** | **9,418** | **10,586** |

The exclusion file distinguishes `stage=screen` (5,144 rows) from
`stage=prescreen` (7,027 earlier ChEMBL exclusions). Of 27,233 ChEMBL
candidates, 3,163 failed the initial filters, 1,120 had incompatible assays,
148 had ambiguous conditions, 1,512 had unresolved endpoints and 1,084 lacked
a unique positive measurement time. We counted inequalities before other
screening exclusions. We also excluded separate upper bounds, invalid
percentages, zero half-lives, approximate qualifiers, missing structures and
a retracted record. We treated 120 min in PubChem AID 1963597 as a reporting
limit (339 records).

KCB contributed 30 min percent remaining measurements. We set aside a
separate KCB half-life export before screening. Its 3,360 positive values
matched conversions of the same compound and batch within rounding precision,
and 38 entries were negative. These entries are outside both measurement files.

### Column guide

* **Identity.** `source_id` gives the ChEMBL molecule ID, PubChem CID or KCB
  compound ID. Use `activity_id` for ChEMBL, `assay_id` (AID) and `sid` for
  PubChem, or `source_id` and `batch_id` for KCB to identify a measurement.
  ChEMBL rows also include the assay and document IDs.
* **Raw endpoint.** `reported_type`, `reported_relation`, `reported_value`,
  `reported_unit` and `upper_value` preserve source fields. For `endpoint=reported`
  we converted supplied half-lives to minutes. Sampling schedules were
  sometimes unavailable.
* **Conversion.** For `endpoint=remaining`, the parent percentage is the
  reported value. For `endpoint=depletion`, we subtracted the value from 100
  and reversed any inequality in `interpreted_relation`. We used
  `half_life_min = incubation_min * ln(2) / ln(100 / remaining_pct)` when
  0 < remaining_pct < 100. Only equality-qualified values enter the model.
* **Conditions.** Single-time-point measurements used 5–360 min for ChEMBL,
  60 min for PubChem and 30 min for KCB. The documented microsomal protein
  concentration was 0.5 mg/mL for KCB and 648 PubChem records (AIDs 1555,
  624452 and 1963597). We left `protein_mg_ml` empty and set
  `protein_basis=unknown` for AID 624142 and ChEMBL, where protein
  concentrations could not be established consistently. `dose_value` and
  `dose_unit` store single ChEMBL DOSE entries when available and the initial
  substrate concentration for KCB and AID 1555. Dose and microsomal protein
  concentration are distinct quantities.
* **Annotations.** `curation_note` marks ChEMBL stability entries reported in
  minutes and reclassified as half-lives, activity 3272717 (the ChEMBL
  depletion value was retained), and PubChem CID 60749 (source stereochemistry
  retained). ChEMBL assigned the two compound labels 2a and 2b to
  CHEMBL1079753. Their stereochemical assignment remains uncertain. The table
  preserves both measurements under the structure used for training.

### Structure-level aggregation

We used RDKit 2026.09.3 for structure cleanup, selection of the largest
fragment with preference for organic fragments, neutralization where possible
and stereochemistry reassignment. We retained specified stereochemistry
and isotopes without canonicalizing tautomers. The 18,012 distinct canonical
isomeric SMILES correspond to 18,007 distinct Standard InChIKeys.

Each measurement contributed equally to the mean of `log10_half_life_min`
for its SMILES. The resulting half-life in minutes is the geometric mean.
`n_records` counts contributing rows, and `source` lists contributing sources
separated by `|`. The study used no outlier trimming or capping.

## External evaluation

Only the final evaluation rows are provided. We removed full Standard
InChIKey matches against all 18,012 integrated structures, including both
internal test sets.

* [Classification](external/classification.csv) contains 900 compounds
  from [Ryu et al.](https://doi.org/10.1093/bioinformatics/btab547) and
  [Aliagas et al.](https://doi.org/10.1007/s10822-015-9838-3). Of 958
  candidates, 50 matched the integrated set and 8 more matched FP-ADMET
  training structures. The original binary labels are preserved (408
  stable, 492 unstable). A predicted half-life **above 30 min** is classified
  as stable (`label=1`). ROC-AUC uses continuous log predictions.
* The three regression tables contain **3,010 measurements** across
  2,994 distinct SMILES and 2,993 full Standard InChIKeys. Repeated measurements
  and cross-source matches remain in the tables. Use `dataset` and `source_id`
  together to identify rows. Report metrics by source. The supplied sets
  correspond to the full PredHLM evaluations in Table S11B. The paired
  comparisons in Table 4 use smaller common subsets because of invalid
  comparator outputs (panel A) and comparator training overlap (panel B).

| Regression file | Rows | Source value x | Half-life in minutes |
|---|---:|---|---|
| [AstraZeneca](external/astrazeneca.csv) | 702 | CLint in µL/min/mg | 1386 / x |
| [Biogen](external/biogen.csv) | 2,083 | log10 CLint in mL/min/kg | 1247.4 / 10^x |
| [Polaris](external/polaris.csv) | 225 | CLint in µL/min/mg | 693 / (0.415 × x) |

Each table preserves the original clearance value and unit. We used
`693 / (CLint × protein_mg_ml)` with CLint in µL/min/mg. For Biogen we
back-calculated CLint as `10**x × 1000 / (45 × 20)`. After overlap screening
we excluded 351 inequality-qualified AstraZeneca values, 947 Biogen values at
the suspected lower reporting limit and 53 Polaris rows with CLint below
10 µL/min/mg or overlapping ASAP IDs.

### Preserving model input order

Padding depends on the largest molecule in each batch. Changing batch
membership can change predictions. `cmpnn_batch` and `unimol_batch` are
zero-based IDs for the original groups of up to 64 and 8 structures,
respectively. `unimol_pad_atoms` is the maximum heavy atom count in that
original Uni-Mol2 batch (RDKit 2026.09.2). A shortened group can retain a
larger padding width than the remaining members require. For example, the
three retained members of classification group 62 use a width of 31.

Keep the file order for reproduction. Use
`predict.py --dataset external` for the regression tables together. Their
batch IDs follow the first occurrence of each unique SMILES across AstraZeneca,
Biogen and Polaris, in that order. Predictions map back to every measured row.
For new queries provide a `smiles` column and omit these three batch fields.

## Attribution

The repository MIT license covers the project code. Data have source-specific
terms. Cite PredHLM and the relevant original data providers when reusing the
tables.

* [ChEMBL 37](https://www.ebi.ac.uk/chembl/) data are provided under
  [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
  The tables here reflect the filtering, unit conversions, structure cleanup
  and aggregation described above.
* PubChem BioAssays [1555](https://pubchem.ncbi.nlm.nih.gov/bioassay/1555),
  [624452](https://pubchem.ncbi.nlm.nih.gov/bioassay/624452),
  [624142](https://pubchem.ncbi.nlm.nih.gov/bioassay/624142) and
  [1963597](https://pubchem.ncbi.nlm.nih.gov/bioassay/1963597), and the
  Korea Chemical Bank supplied the remaining development data.
* External clearance data come from [Wenlock and Tomkinson, AstraZeneca](https://pubchem.ncbi.nlm.nih.gov/bioassay/1159394),
  [Fang et al., Biogen](https://doi.org/10.1021/acs.jcim.3c00160) and
  [ASAP Discovery on Polaris](https://polarishub.io/datasets/asap-discovery/antiviral-admet-2025-unblinded).
