"""Check the published tables with Python's standard library. No model is loaded."""

import csv
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent


def read(filename):
    with (DATA / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_measurements(compounds):
    values = defaultdict(list)
    sources = defaultdict(set)
    endpoints = Counter()
    for index, row in enumerate(read("measurements.csv"), start=2):
        key = row["smiles"]
        name = f"measurements.csv row {index}"
        require(row["interpreted_relation"] == "=", f"Unexpected bound in {name}")
        x = float(row["reported_value"])
        if row["endpoint"] == "reported":
            minutes = x * {"min": 1, "hr": 60}[row["reported_unit"].lower()]
            endpoints["reported"] += 1
        else:
            remaining = {"remaining": x, "depletion": 100 - x}[row["endpoint"]]
            require(math.isclose(remaining, float(row["remaining_pct"])), name)
            minutes = float(row["incubation_min"]) * math.log(2) / math.log(100 / remaining)
            endpoints["converted"] += 1
        log_value = float(row["log10_half_life_min"])
        require(math.isclose(minutes, float(row["half_life_min"]), rel_tol=1e-10), name)
        require(math.isclose(math.log10(minutes), log_value, abs_tol=1e-10), name)
        values[key].append(log_value)
        sources[key].add(row["source"])
    require(endpoints == {"reported": 9418, "converted": 10586}, "Measurement types")
    excluded = Counter(row["stage"] for row in read("excluded_measurements.csv"))
    require(excluded == {"prescreen": 7027, "screen": 5144}, "Exclusion counts")
    require(values.keys() == compounds.keys(), "Measurement to structure mapping")
    for key, group in values.items():
        row = compounds[key]
        require(len(group) == int(row["n_records"]), f"Record count for {key}")
        require(sources[key] == set(row["source"].split("|")), f"Sources for {key}")
        average = math.fsum(group) / len(group)
        require(abs(average - float(row["value"])) < 1e-12, f"Target for {key}")


def check_batches(rows, n_batches, shortened):
    """Check the retained counts and padding metadata from the original batches."""
    pads = {}
    ids = []
    for r in rows:
        batch = int(r["unimol_batch"])
        width = int(r["unimol_pad_atoms"])
        require(int(r["cmpnn_batch"]) == batch // 8, "CMPNN group mismatch")
        require(pads.setdefault(batch, width) == width and width > 0, "Uni-Mol2 padding")
        ids.append(batch)
    expected = {i: shortened.get(i, 8) for i in range(n_batches)}
    require(ids == sorted(ids) and Counter(ids) == expected, "Uni-Mol2 group membership")


def check_split(compounds, split, train_name, test_name):
    train, test = read(train_name), read(test_name)
    require(len(train) == 16211 and len(test) == 1800, f"{split} split sizes")
    for subset, rows in (("train", train), ("test", test)):
        keys = {key for key, r in compounds.items() if r[split + "_split"] == subset}
        require(len(keys) == len(rows) and keys == {r["smiles"] for r in rows},
                f"{split} {subset} membership")
        for r in rows:
            original = compounds[r["smiles"]]
            for field in ("value", "standard_inchikey", "source", "n_records"):
                require(r[field] == original[field], f"{split} {subset} {field}")
    train_keys = {r["standard_inchikey"] for r in train}
    test_keys = {r["standard_inchikey"] for r in test}
    require(len(test_keys) == 1800 and train_keys.isdisjoint(test_keys), f"{split} overlap")
    counts = Counter(r["cv_fold"] for r in train)
    require(counts == {str(k): 3242 + (k == 0) for k in range(5)}, f"{split} folds")
    if split == "scaffold":
        check_batches(test, 225, {})
        folds = {}
        for r in train:
            fold = folds.setdefault(r["scaffold"], r["cv_fold"])
            require(r["cv_fold"] == fold, "Scaffold crosses validation folds")
    else:
        check_batches(test, 226, {127: 7, 225: 1})


def check_external(internal_keys):
    classification = read("external/classification.csv")
    labels = Counter(r["label"] for r in classification)
    keys = {r["standard_inchikey"] for r in classification}
    require(labels == {"1": 408, "0": 492} and len(keys) == 900, "Classification set")
    require(internal_keys.isdisjoint(keys), "Classification overlap")
    check_batches(classification, 114, {22: 6, 62: 3, 63: 7, 113: 4})
    require(all(r["unimol_pad_atoms"] == "31" for r in classification
                if r["unimol_batch"] == "62"), "Classification group 62 padding")
    seen, keys = {}, set()
    for source, size in (("astrazeneca", 702), ("biogen", 2083), ("polaris", 225)):
        rows = read(f"external/{source}.csv")
        require(len(rows) == size == len({r["source_id"] for r in rows}), f"{source} size")
        for r in rows:
            x = float(r["reported_value"])
            clearance = 10**x * 1000 / (45 * 20) if source == "biogen" else x
            minutes = 693 / (clearance * float(r["protein_mg_ml"]))
            require(math.isclose(minutes, float(r["half_life_min"])), f"{source} clearance")
            require(abs(math.log10(minutes) - float(r["value"])) < 1e-10, f"{source} target")
            first = seen.setdefault(r["smiles"], r)
            for field in ("cmpnn_batch", "unimol_batch", "unimol_pad_atoms"):
                require(first[field] == r[field], f"{source} duplicate {field}")
            keys.add(r["standard_inchikey"])
    require(len(seen) == 2994 and len(keys) == 2993, "External regression structures")
    require(internal_keys.isdisjoint(keys), "External regression overlap")
    check_batches(seen.values(), 375, {374: 2})


def main():
    rows = read("dataset_curated.csv")
    compounds = {r["smiles"]: r for r in rows}
    keys = {r["standard_inchikey"] for r in rows}
    require(len(compounds) == len(rows) == 18012 and len(keys) == 18007, "Integrated set")
    check_measurements(compounds)
    check_split(compounds, "random", "training.csv", "test.csv")
    check_split(compounds, "scaffold", "scaffold_train.csv", "scaffold_test.csv")
    check_external(keys)
    for entry in (DATA / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        expected, filename = entry.split()
        content = (DATA / filename).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(content).hexdigest() == expected, f"File changed: {filename}")
    print("Verified 20,004 measurements, 18,012 targets, both splits and four external sets.")


if __name__ == "__main__":
    main()
