import argparse
from pathlib import Path
from urllib.error import URLError

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit

from baseline import L2_STRENGTH, fit_classifier, load_dataset, prepare_examples, split_by_term


TAUS = (0.0, 0.25, 0.5, 1.0)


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


def print_results(targets, predictions_by_method, classes, priors, train_targets):
    print("\nShared test set (fractions, except mean predicted tags)")
    print(f"{'Method':<21} {'Macro F1':>9} {'Micro F1':>9} {'Bal. acc.':>9} {'Exact':>8} "
          f"{'Multi exact':>11} {'Multi recall':>12} {'Mean tags':>9}")
    for name, predictions in predictions_by_method.items():
        metrics = evaluate(targets, predictions)
        print(f"{name:<21}" + " ".join(f"{metric:>9.4f}" for metric in metrics))

    # Compare unadjusted BCE and the full adjustment by community.
    plain = precision_recall_fscore_support(targets, predictions_by_method["BCE (tau=0)"], zero_division=0)
    adjusted = precision_recall_fscore_support(targets, predictions_by_method["BCE (tau=1)"], zero_division=0)
    print("\nPer-community support and results (ordinary / fully adjusted BCE)")
    print(f"{'Community':<16} {'Train +':>7} {'Test +':>7} {'Prior':>8} "
          f"{'Precision':>15} {'Recall':>15} {'F1':>15}")
    for index, label in enumerate(classes):
        pairs = [f"{plain[metric][index]:.3f} / {adjusted[metric][index]:.3f}" for metric in range(3)]
        print(f"{label:<16} {train_targets[:, index].sum():>7} {targets[:, index].sum():>7} "
              f"{priors[index]:>8.4f}" + "".join(f"{pair:>15}" for pair in pairs))


def run(args):
    rows = load_dataset(args.data)
    single_documents, single_targets, single_groups, classes = prepare_examples(rows, min_terms=5)
    single_train, single_test = split_by_term(single_targets, single_groups, len(classes), args.seed)
    documents, targets, groups = prepare_multilabel_examples(rows, classes)
    train, test = extend_term_split(groups, single_groups[single_train], single_groups[single_test], args.seed)
    train_targets, test_targets = targets[train], targets[test]
    if not all(np.all(part.any(axis=0) & (~part).any(axis=0)) for part in (train_targets, test_targets)):
        raise ValueError("Each community needs positives and negatives in both partitions. Try another --seed.")
    if not np.any(test_targets.sum(axis=1) > 1):
        raise ValueError("The test partition has no multi-label examples. Try another --seed.")

    print(f"Task IV (seed={args.seed}): {train.sum()} train rows, {test.sum()} test rows")
    print(f"Distinct terms: {len(set(groups[train]))} train, {len(set(groups[test]))} test")
    print(f"Rows with multiple in-vocabulary tags: {(train_targets.sum(axis=1) > 1).sum()} train, "
          f"{(test_targets.sum(axis=1) > 1).sum()} test")
    print(f"Mean reference tags per test row: {test_targets.sum(axis=1).mean():.4f}")

    # Reproduces the baseline.py features and fitted baseline on its singleton training rows.
    # Reuse the same vocabulary for the multi-label models so text features are held fixed.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    single_features = vectorizer.fit_transform(single_documents[single_train])
    train_features = vectorizer.transform(documents[train])
    test_features = vectorizer.transform(documents[test])
    single_counts = np.bincount(single_targets[single_train], minlength=len(classes))
    single_offsets = np.log(single_counts / len(single_train))
    weights, bias = fit_classifier(single_features, single_targets[single_train], single_offsets)
    top_label = (test_features @ weights + bias).argmax(axis=1)
    predictions = {"Eq. (10) softmax": np.eye(len(classes), dtype=bool)[top_label]}

    # The two outcomes for each tag are present and absent. Smooth their counts
    # by half an observation each so the log odds remain finite.
    priors = (train_targets.sum(axis=0) + 0.5) / (len(train_targets) + 1.0)
    log_odds = np.log(priors) - np.log1p(-priors)
    for tau in TAUS:
        weights, bias = fit_multilabel_classifier(train_features, train_targets, tau * log_odds)
        # Training includes the prior. Inference uses the raw score at threshold zero.
        predictions[f"BCE (tau={tau:g})"] = test_features @ weights + bias >= 0.0

    print_results(test_targets, predictions, classes, priors, train_targets)


def main():
    parser = argparse.ArgumentParser(description="SLAyiNG multi-label log-odds adjustment experiment.")
    parser.add_argument("--data", type=Path, help="Local SLAyiNG JSON (default: download pinned release).")
    parser.add_argument("--seed", type=int, default=42, help="Grouped split seed (default: 42).")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")
    try:
        run(args)
    except URLError as error:
        parser.exit(1, f"Could not download SLAyiNG: {error}. Use --data with a local JSON file.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
