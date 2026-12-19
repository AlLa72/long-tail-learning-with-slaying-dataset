import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.error import URLError

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.metrics import precision_recall_fscore_support, recall_score
from sklearn.model_selection import GroupShuffleSplit

from baseline import L2_STRENGTH, fit_classifier, load_dataset, prepare_examples, split_by_term


TAUS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)


def prepare_multilabel_examples(rows, classes):
    # Keep annotated rows with at least one tag in the baseline vocabulary.
    documents, targets, groups = [], [], []
    for row in rows:
        communities = set(row["communities"])
        target = [community in communities for community in classes]
        if not any(target):
            continue
        documents.append("\n".join(row[field] for field in ("term", "definition", "sentence")))
        targets.append(target)
        groups.append(" ".join(row["term"].casefold().split()))
    return np.asarray(documents), np.asarray(targets, dtype=bool), np.asarray(groups)


def extend_term_split(groups, baseline_train_groups, baseline_test_groups, seed):
    # Preserve the baseline split and hold out about 20% of the additional terms.
    train_terms = set(baseline_train_groups)
    test_terms = set(baseline_test_groups)
    extra_terms = sorted(set(groups) - train_terms - test_terms)
    if len(extra_terms) >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        train, test = next(splitter.split(extra_terms, groups=extra_terms))
        train_terms.update(extra_terms[index] for index in train)
        test_terms.update(extra_terms[index] for index in test)
    else:
        train_terms.update(extra_terms)

    train_mask = np.isin(groups, sorted(train_terms))
    test_mask = np.isin(groups, sorted(test_terms))
    return train_mask, test_mask


def binary_loss_and_gradient(parameters, features, targets, offsets):
    coefficients = parameters.reshape(-1, targets.shape[1])
    weights, bias = coefficients[:-1], coefficients[-1]
    adjusted_logits = features @ weights + bias + offsets

    # Stable binary cross-entropy for every example-label decision.
    signed_logits = np.where(targets, -adjusted_logits, adjusted_logits)
    binary_loss = np.logaddexp(0.0, signed_logits).mean()
    penalty = 0.5 * L2_STRENGTH * np.sum(weights**2)

    residual = (expit(adjusted_logits) - targets) / targets.size
    weight_gradient = features.T @ residual + L2_STRENGTH * weights
    bias_gradient = residual.sum(axis=0)
    return binary_loss + penalty, np.vstack((weight_gradient, bias_gradient)).ravel()


def fit_multilabel_classifier(features, targets, offsets):
    num_labels = targets.shape[1]
    initial = np.zeros((features.shape[1] + 1) * num_labels)
    fit = minimize(
        binary_loss_and_gradient,
        initial,
        args=(features, targets, offsets),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not fit.success:
        raise ValueError(f"Multi-label classifier did not converge: {fit.message}")
    coefficients = fit.x.reshape(-1, num_labels)
    return coefficients[:-1], coefficients[-1]


def evaluate(targets, predictions):
    positive_recall = (targets & predictions).sum(axis=0) / targets.sum(axis=0)
    negative_recall = (~targets & ~predictions).sum(axis=0) / (~targets).sum(axis=0)
    multi = targets.sum(axis=1) > 1
    multi_recall = ((targets[multi] & predictions[multi]).sum(axis=1) / targets[multi].sum(axis=1)).mean()
    return (
        f1_score(targets, predictions, average="macro", zero_division=0),
        f1_score(targets, predictions, average="micro", zero_division=0),
        (0.5 * (positive_recall + negative_recall)).mean(),
        accuracy_score(targets, predictions),
        accuracy_score(targets[multi], predictions[multi]),
        multi_recall,
        predictions.sum(axis=1).mean(),
    )


def single_label_metrics(targets, predictions):
    return {
        "accuracy": accuracy_score(targets, predictions),
        "balanced_accuracy": balanced_accuracy_score(targets, predictions),
        "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
        "recall": recall_score(targets, predictions, average=None).tolist(),
    }


def shared_metrics(targets, predictions):
    names = ("macro_f1", "micro_f1", "balanced_accuracy", "exact_match",
             "multi_exact", "multi_recall", "mean_tags")
    return dict(zip(names, map(float, evaluate(targets, predictions))))


def collect_experiment(rows, seed, detailed=True):
    single_docs, single_targets, single_groups, labels = prepare_examples(rows, min_terms=5)
    single_train, single_test = split_by_term(single_targets, single_groups, len(labels), seed)
    docs, targets, groups = prepare_multilabel_examples(rows, labels)
    train, test = extend_term_split(groups, single_groups[single_train], single_groups[single_test], seed)
    train_targets, test_targets = targets[train], targets[test]
    if not all(np.all(part.any(axis=0) & (~part).any(axis=0)) for part in (train_targets, test_targets)):
        raise ValueError("Each community needs positives and negatives in both partitions. Try another --seed.")
    multi_test = int((test_targets.sum(axis=1) > 1).sum())
    if multi_test == 0:
        raise ValueError("The test partition has no multi-label examples. Try another --seed.")

    # Fit a common vocabulary on the original single-label training rows.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    single_train_features = vectorizer.fit_transform(single_docs[single_train])
    single_test_features = vectorizer.transform(single_docs[single_test])
    train_features = vectorizer.transform(docs[train])
    test_features = vectorizer.transform(docs[test])

    single_train_targets = single_targets[single_train]
    single_test_targets = single_targets[single_test]
    indicators = np.eye(len(labels), dtype=bool)
    single_train_counts = np.bincount(single_train_targets, minlength=len(labels))
    softmax_offsets = np.log(single_train_counts / len(single_train))
    priors = (train_targets.sum(axis=0) + 0.5) / (len(train_targets) + 1.0)
    bce_offsets = np.log(priors) - np.log1p(-priors)

    sweep = []
    for tau in TAUS if detailed else (1.0,):
        weights, bias = fit_classifier(single_train_features, single_train_targets, tau * softmax_offsets)
        singleton_softmax = (single_test_features @ weights + bias).argmax(axis=1)
        shared_softmax = indicators[(test_features @ weights + bias).argmax(axis=1)]

        weights, bias = fit_multilabel_classifier(train_features, train_targets, tau * bce_offsets)
        singleton_bce = (single_test_features @ weights + bias).argmax(axis=1)
        # Training includes the prior. Inference uses raw scores at threshold zero.
        shared_bce = test_features @ weights + bias >= 0
        sweep.append({
            "tau": tau,
            "softmax_single": single_label_metrics(single_test_targets, singleton_softmax),
            "bce_single_argmax": single_label_metrics(single_test_targets, singleton_bce),
            "softmax_shared": shared_metrics(test_targets, shared_softmax),
            "bce_shared": shared_metrics(test_targets, shared_bce),
        })
        if tau == 1:
            adjusted_softmax = shared_softmax
            adjusted_bce = shared_bce
            adjusted_singleton = singleton_softmax
        if tau == 0:
            plain_bce = shared_bce

    if not detailed:
        return {"seed": seed, "multi_test": multi_test, "sweep": sweep}

    # Reuse the full-cohort offsets in both fits to isolate the extra training data.
    ablation = []
    for tau in (0, 1):
        weights, bias = fit_multilabel_classifier(
            single_train_features, indicators[single_train_targets], tau * bce_offsets,
        )
        predictions = test_features @ weights + bias >= 0
        ablation.append({
            "tau": tau,
            "singleton": shared_metrics(test_targets, predictions),
            "extended": next(row["bce_shared"] for row in sweep if row["tau"] == tau),
        })

    def label_metrics(predictions):
        values = precision_recall_fscore_support(test_targets, predictions, zero_division=0)
        return [value.tolist() for value in values]

    result = {
        "seed": seed, "labels": labels, "sweep": sweep, "ablation": ablation,
        "single_train_counts": single_train_counts.tolist(),
        "single_test_counts": np.bincount(single_test_targets, minlength=len(labels)).tolist(),
        "extended_train_counts": train_targets.sum(axis=0).tolist(),
        "extended_test_counts": test_targets.sum(axis=0).tolist(),
        "shared_softmax_label_metrics": label_metrics(adjusted_softmax),
        "shared_bce_label_metrics": label_metrics(adjusted_bce),
        "shared_bce_plain_label_metrics": label_metrics(plain_bce),
        "labels_per_row": dict(Counter(len(row["communities"]) for row in rows)),
        "terms_single_train": len(set(single_groups[single_train])),
        "terms_single_test": len(set(single_groups[single_test])),
        "terms_extended_train": len(set(groups[train])),
        "terms_extended_test": len(set(groups[test])),
        "vocabulary": len(vectorizer.vocabulary_),
        "extended_train": int(train.sum()), "extended_test": int(test.sum()),
        "multi_train": int((train_targets.sum(axis=1) > 1).sum()), "multi_test": multi_test,
        "mean_reference_tags": float(test_targets.sum(axis=1).mean()),
    }
    if {"gay", "gay male"}.issubset(labels):
        gay, gay_male = labels.index("gay"), labels.index("gay male")
        predicted_pair = adjusted_bce[:, gay] & adjusted_bce[:, gay_male]
        annotated_pair = test_targets[:, gay] & test_targets[:, gay_male]
        result["gay_analysis"] = {
            "singleton_errors": dict(Counter(
                labels[index] for index in adjusted_singleton[single_test_targets == gay]
            )),
            "shared_gay_positives": int(test_targets[:, gay].sum()),
            "shared_gay_softmax_true_positives": int((test_targets[:, gay] & adjusted_softmax[:, gay]).sum()),
            "shared_gay_bce_true_positives": int((test_targets[:, gay] & adjusted_bce[:, gay]).sum()),
            "shared_gay_bce_predicted_positives": int(adjusted_bce[:, gay].sum()),
            "predicted_both": int(predicted_pair.sum()),
            "annotated_both": int(annotated_pair.sum()),
            "correct_both": int((predicted_pair & annotated_pair).sum()),
        }
    return result


def print_metrics_table(title, headings, rows):
    print(f"\n{title}")
    formatted = [[f"{value:.4f}" if isinstance(value, float) else str(value) for value in row] for row in rows]
    widths = [max(map(len, column)) for column in zip(headings, *formatted)]
    print("  ".join(value.ljust(width) for value, width in zip(headings, widths)))
    for name, *values in formatted:
        print("  ".join((name.ljust(widths[0]), *(value.rjust(width) for value, width in zip(values, widths[1:])))))


def print_report(report):
    data = report["main"]
    sweep = {row["tau"]: row for row in data["sweep"]}
    print(f"Multi-label experiment (seed={data['seed']}): "
          f"{data['extended_train']} train rows, {data['extended_test']} test rows")
    print(f"Distinct terms: {data['terms_extended_train']} train, {data['terms_extended_test']} test")
    print(f"Rows with multiple in-vocabulary tags: {data['multi_train']} train, {data['multi_test']} test")
    print(f"Mean reference tags per test row: {data['mean_reference_tags']:.4f}")

    single_methods = (
        ("Ordinary cross-entropy", sweep[0]["softmax_single"]),
        ("Eq. (10) softmax (tau=1)", sweep[1]["softmax_single"]),
        ("Multi-label BCE, argmax (tau=1)", sweep[1]["bce_single_argmax"]),
    )
    keys = ("accuracy", "balanced_accuracy", "macro_f1")
    print_metrics_table("Single-label test set (Table 2)", ("Method", "Accuracy", "Bal. acc.", "Macro F1"),
                        [(name, *(metrics[key] for key in keys)) for name, metrics in single_methods])

    shared_methods = [("Eq. (10) softmax (tau=1)", sweep[1]["softmax_shared"])]
    shared_methods.extend((f"BCE (tau={tau:g})", row["bce_shared"]) for tau, row in sweep.items())
    print_metrics_table("Shared test set (Table 4 and BCE sweep)",
                        ("Method", "Macro F1", "Micro F1", "Bal. acc.", "Exact",
                         "Multi exact", "Multi recall", "Mean tags"),
                        [(name, *metrics.values()) for name, metrics in shared_methods])

    counts = data["extended_train_counts"]
    order = sorted(range(len(counts)), key=counts.__getitem__, reverse=True)
    precision, recall, f1, _ = data["shared_bce_label_metrics"]
    plain_precision, plain_recall, plain_f1, _ = data["shared_bce_plain_label_metrics"]
    softmax_recall = data["shared_softmax_label_metrics"][1]
    print_metrics_table(
        "Per-community shared results (Table 5)",
        ("Community", "Train +", "Test +", "Softmax recall", "BCE recall", "BCE precision",
         "BCE F1", "Plain precision", "Plain recall", "Plain F1"),
        [(data["labels"][i], counts[i], data["extended_test_counts"][i], softmax_recall[i],
          recall[i], precision[i], f1[i], plain_precision[i], plain_recall[i], plain_f1[i]) for i in order],
    )

    sweep_keys = ("softmax_single", "bce_single_argmax", "softmax_shared", "bce_shared")
    print_metrics_table(
        "Balanced accuracy sweep (Figure 2)",
        ("Tau", "Single softmax", "Single BCE argmax", "Shared softmax", "Shared BCE"),
        [(f"{row['tau']:g}", *(row[key]["balanced_accuracy"] for key in sweep_keys))
         for row in data["sweep"]],
    )
    ablation_keys = ("macro_f1", "balanced_accuracy", "multi_exact")
    print_metrics_table(
        "BCE training-data ablation, with offsets held fixed at each tau (Table 6)",
        ("Training data", "Tau", "Macro F1", "Bal. acc.", "Multi exact"),
        [(name, row["tau"], *(row[key][metric] for metric in ablation_keys))
         for row in data["ablation"] for name, key in (("Singleton", "singleton"), ("Extended", "extended"))],
    )

    if "gay_analysis" in data:
        analysis = data["gay_analysis"]
        singleton = ", ".join(f"{label}={count}" for label, count in sorted(analysis["singleton_errors"].items()))
        print(f"\nPredictions for single-label rows annotated gay: {singleton}")
        print(f"Shared test gay: {analysis['shared_gay_positives']} annotated, "
              f"{analysis['shared_gay_softmax_true_positives']} correct softmax predictions, "
              f"{analysis['shared_gay_bce_true_positives']} correct out of "
              f"{analysis['shared_gay_bce_predicted_positives']} BCE predictions")
        print(f"Shared gay + gay male pairs: {analysis['annotated_both']} annotated, "
              f"{analysis['predicted_both']} predicted by BCE, {analysis['correct_both']} correct")

    partitions = [(data["seed"], data["multi_test"], sweep[1])]
    partitions.extend((other["seed"], other["multi_test"], other["sweep"][0])
                      for other in report["other_splits"])
    print_metrics_table(
        "Term-disjoint split sensitivity at tau=1 (Table 7)",
        ("Seed", "Multi-tag rows", "Softmax macro F1", "BCE macro F1",
         "Softmax multi exact", "BCE multi exact"),
        [(seed, multi, row["softmax_shared"]["macro_f1"], row["bce_shared"]["macro_f1"],
          row["softmax_shared"]["multi_exact"], row["bce_shared"]["multi_exact"])
         for seed, multi, row in partitions],
    )


def collect_report(rows, seed=42, include_sensitivity=True):
    primary = collect_experiment(rows, seed)
    other = []
    if include_sensitivity:
        for other_seed in (13, 71):
            other.append(collect_experiment(rows, other_seed, detailed=False))
    return {"main": primary, "other_splits": other}


def main():
    parser = argparse.ArgumentParser(description="SLAyiNG multi-label log-odds adjustment experiment.")
    parser.add_argument("--data", type=Path, help="Local SLAyiNG JSON (default: download pinned release).")
    parser.add_argument("--seed", type=int, help="Run one grouped split (default experiment also checks seeds 13 and 71).")
    parser.add_argument("--results-json", type=Path, help="Optional path for the exact metrics behind the report tables.")
    args = parser.parse_args()
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")
    try:
        rows = load_dataset(args.data)
        seed = 42 if args.seed is None else args.seed
        report = collect_report(rows, seed, include_sensitivity=args.seed is None)
        print_report(report)
        if args.results_json is not None:
            args.results_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved exact metrics to {args.results_json}")
    except URLError as error:
        parser.exit(1, f"Could not download SLAyiNG: {error}. Use --data with a local JSON file.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
