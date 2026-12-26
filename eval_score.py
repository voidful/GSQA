"""Score spoken-QA transcripts locally. Only --nmsqa uses Hugging Face."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import string
import unicodedata


def normalize_text(text, mode="english"):
    if mode == "literal":
        return text
    if mode == "chars":
        return "".join(c for c in text.casefold()
                       if not c.isspace() and not unicodedata.category(c).startswith("P"))
    if mode != "english":
        raise ValueError(f"Unknown mode {mode}")
    words = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", words).split())


def overlap(prediction, target):
    """Multiset F1. Each reference occurrence can match at most one occurrence."""
    size = len(prediction) + len(target)
    if not size:
        return 1.0
    hits = sum((Counter(prediction) & Counter(target)).values())
    return 2 * hits / size


def paired(pred, gt):
    if len(pred) != len(gt) or not len(pred):
        raise ValueError(f"Expected matching nonempty lists, got {len(pred)} and {len(gt)}")
    return zip(pred, gt)


def exact_match(pred, gt):
    return 100 * sum(normalize_text(p) == normalize_text(g) for p, g in paired(pred, gt)) / len(pred)


def compute_f1_score(pred, gt):
    def tokens(value):
        return value if isinstance(value, list) else normalize_text(value).split()

    return 100 * sum(overlap(tokens(p), tokens(g)) for p, g in paired(pred, gt)) / len(pred)


def read_rows(path):
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a nonempty JSON array")
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: row {number} must be an object")
    return rows


def index_rows(rows, field):
    indexed = {}
    for number, row in enumerate(rows, 1):
        key = row.get("id")
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{field} row {number}: supply a nonempty string id")
        if key in indexed:
            raise ValueError(f"{field} row {number}: duplicate id {key!r}")
        if field not in row:
            raise ValueError(f"{field} row {number}: missing {field}")
        indexed[key] = row[field]
    return indexed


def join_answers(rows, reference_rows):
    predictions = index_rows(rows, "pred")
    answers = index_rows(reference_rows, "gt")
    if predictions.keys() != answers.keys():
        missing = sorted(answers.keys() - predictions.keys())
        extra = sorted(predictions.keys() - answers.keys())
        raise ValueError(f"Unmatched IDs. Missing predictions {missing[:5]}, extra predictions {extra[:5]}")
    return [{"id": key, "pred": pred, "gt": answers[key]} for key, pred in predictions.items()]


def score(rows, mode="english", details=False):
    if not rows:
        raise ValueError("No examples to score")
    if any("id" in row for row in rows):
        index_rows(rows, "pred")
    scores = []
    counts = Counter()
    for n, row in enumerate(rows, 1):
        pred, gt = row.get("pred"), row.get("gt")
        refs = gt if isinstance(gt, list) else [gt]
        if not isinstance(pred, str):
            raise ValueError(f"Row {n}: expected a string pred (use \"\" for no answer)")
        if not refs or not all(isinstance(answer, str) for answer in refs):
            raise ValueError(f"Row {n}: gt must be a string or a nonempty list of strings")
        p = normalize_text(pred, mode)
        normalized = [normalize_text(ref, mode) for ref in refs]
        units = list if mode == "chars" else str.split
        best = max(overlap(units(p), units(g)) for g in normalized)
        counts["raw_exact_match"] += pred in refs
        counts["exact_match"] += p in normalized
        counts["f1"] += best
        counts["empty"] += not pred.strip()
        if details:
            scores.append({"id": row.get("id", n), "raw_exact": pred in refs,
                           "exact": p in normalized, "f1": 100 * best})
    result = {"mode": mode, "count": len(rows), "empty_predictions": counts["empty"]}
    for key in ("raw_exact_match", "exact_match", "f1"):
        result[key] = 100 * counts[key] / len(rows)
    if details:
        result["items"] = scores
    return result


def nmsqa():
    """Original HuBERT comparisons against first reference in dataset order."""
    from datasets import load_dataset

    data = load_dataset("voidful/NMSQA-CODE")
    for split in ("dev", "train"):
        text = []
        for item in data[split]:
            if item["hubert_100_answer_unit"] != "":
                text.append(item["answers"]["text"][0])
            if split == "train" and len(text) == 10000:
                break
        rows = read_rows(Path(f"hubert_{split}_pred.json"))
        pred = [row["pred"] for row in rows]
        truth = [row["gt"] for row in rows]
        for name, left, right in (("Unit", pred, truth), ("Text", pred, text), ("GT", truth, text)):
            print(f"HuBERT {name} EM on {split} set: {exact_match(left, right)}")
            print(f"HuBERT {name} F1-score on {split} set: {compute_f1_score(left, right)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", help="JSON array of {pred, gt} or {id, pred} with --references")
    parser.add_argument("--references", type=Path, help="Separate JSON array of {id, gt}, matched by string id")
    parser.add_argument("--mode", choices=("english", "chars", "literal"), default="english",
                        help="English QA normalization (default), Unicode characters, or unmodified EM")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a summary")
    parser.add_argument("--details", action="store_true", help="Include per-answer scores, without text")
    parser.add_argument("--nmsqa", action="store_true", help="Run the original train/dev HuBERT comparisons")
    args = parser.parse_args()
    try:
        if args.nmsqa:
            if args.file or args.references or args.mode != "english" or args.json or args.details:
                parser.error("Use --nmsqa by itself")
            return nmsqa()
        if args.file is None:
            parser.error("Pass a JSON file, e.g. examples/answers.json --mode chars")
        rows = read_rows(args.file)
        if args.references:
            rows = join_answers(rows, read_rows(args.references))
        result = score(rows, args.mode, args.details)
    except (ValueError, OSError, ImportError, KeyError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(f"{result['count']} items ({result['empty_predictions']} blank predictions), mode={args.mode}")
        print(f"Raw EM {result['raw_exact_match']:.2f}%  EM {result['exact_match']:.2f}%  F1 {result['f1']:.2f}%")
        for item in result.get("items", []):
            print(json.dumps(item, ensure_ascii=False))


if __name__ == "__main__":
    main()
