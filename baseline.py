import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold


# The revision and checksum pin the default dataset to a reproducible snapshot.
DATA_REVISION = "f9f3324d94e281d02825fe8539339a3cf205417e"
DATA_URL = f"https://huggingface.co/datasets/leonorv/slaying/resolve/{DATA_REVISION}/slaying.json"
DATA_SHA256 = "60d4fc10a959bee2f357d45abc53847a55019e79bad8d4be2eccbec14f257af2"
L2_STRENGTH = 1e-3


def load_dataset(path):
    if path is None:
        with urlopen(DATA_URL, timeout=45) as response:
            raw_data = response.read()
    else:
        raw_data = path.read_bytes()

    digest = hashlib.sha256(raw_data).hexdigest()
    if path is None and digest != DATA_SHA256:
        raise ValueError("The downloaded dataset does not match the pinned SLAyiNG revision.")
    print(f"Dataset SHA-256: {digest}")
    return json.loads(raw_data)


def prepare_examples(rows, min_terms):
    examples = []
    terms_by_label = defaultdict(set)
    for row in rows:
        # The used softmax loss expects exactly one target class per example.
        if len(row["communities"]) != 1:
            continue
        label = row["communities"][0]
        # Group case and whitespace variants so examples of a term stay together.
        # The text fields are model inputs and the community annotation is the target.
        term_group = " ".join(row["term"].casefold().split())
        document = "\n".join(row[field] for field in ("term", "definition", "sentence"))
        examples.append((document, label, term_group))
        terms_by_label[label].add(term_group)

    # Count distinct terms so repeated sentences cannot qualify a label for inclusion.
    class_names = sorted(label for label, terms in terms_by_label.items() if len(terms) >= min_terms)
    if len(class_names) < 2:
        raise ValueError("At least two labels must meet --min-terms.")
    print(f"Rows: {len(rows)} total, {len(examples)} with exactly one community")
    print(f"Retained {len(class_names)} labels with at least {min_terms} distinct terms each.")
    excluded = sorted(terms_by_label.keys() - set(class_names))
    if excluded:
        print("Excluded labels (distinct terms): " + ", ".join(
            f"{label} ({len(terms_by_label[label])})" for label in excluded
        ))

    # Sorted labels give target IDs, priors, and model outputs the same column order.
    label_to_index = {label: index for index, label in enumerate(class_names)}
    documents, targets, groups = zip(*(
        (document, label_to_index[label], group)
        for document, label, group in examples if label in label_to_index
    ))
    return np.asarray(documents), np.asarray(targets), np.asarray(groups), class_names


def split_by_term(targets, groups, num_classes, seed):
    # A row-level split could put the same term and definition in both sets.
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    class_counts = np.bincount(targets, minlength=num_classes)
    best_split = None
    best_deviation = np.inf

    # Pick the fold closest to holding out 20% of each class. Use labels for
    # stratification only. Model predictions play no role in selecting the fold.
    for train, test in splitter.split(targets, targets, groups):
        test_counts = np.bincount(targets[test], minlength=num_classes)
        if np.any(test_counts == 0) or np.any(test_counts == class_counts):
            continue
        deviation = np.mean(np.abs(test_counts / class_counts - 0.2))
        if deviation < best_deviation:
            best_split = train, test
            best_deviation = deviation

    if best_split is None:
        raise ValueError("No fold had every label on both sides. Raise --min-terms or change --seed.")
    return best_split


def loss_and_gradient(parameters, text_features, labels, logit_offsets):
    num_classes = len(logit_offsets)
    coefficients = parameters.reshape(-1, num_classes)
    weights, bias = coefficients[:-1], coefficients[-1]
    row_indices = np.arange(len(labels))

    # Eq. (10): cross-entropy of f(x) + tau * log(training_class_prior).
    adjusted_logits = text_features @ weights + bias + logit_offsets
    # Compute log-softmax directly for numerical stability.
    log_probabilities = adjusted_logits - logsumexp(adjusted_logits, axis=1, keepdims=True)
    cross_entropy = -log_probabilities[row_indices, labels].mean()
    # Regularize the text weights while leaving each class intercept unpenalized.
    penalty = 0.5 * L2_STRENGTH * np.sum(weights**2)

    # The gradient with respect to each logit is softmax minus the one-hot target.
    residual = np.exp(log_probabilities)
    residual[row_indices, labels] -= 1.0
    residual /= len(labels)
    weight_gradient = text_features.T @ residual + L2_STRENGTH * weights
    bias_gradient = residual.sum(axis=0)
    return cross_entropy + penalty, np.vstack((weight_gradient, bias_gradient)).ravel()


def fit_classifier(features, labels, logit_offsets):
    # Each class has one weight per text feature plus a bias term.
    initial_parameters = np.zeros((features.shape[1] + 1) * len(logit_offsets))
    fit = minimize(
        loss_and_gradient,
        initial_parameters,
        args=(features, labels, logit_offsets),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not fit.success:
        raise ValueError(f"Classifier did not converge: {fit.message}")
    coefficients = fit.x.reshape(-1, len(logit_offsets))
    return coefficients[:-1], coefficients[-1]


def run(args):
    rows = load_dataset(args.data)
    documents, targets, groups, classes = prepare_examples(rows, args.min_terms)
    train, test = split_by_term(targets, groups, len(classes), args.seed)
    train_counts = np.bincount(targets[train], minlength=len(classes))
    test_counts = np.bincount(targets[test], minlength=len(classes))
    # Estimate class frequencies from training rows to avoid using test labels in the loss.
    priors = train_counts / len(train)
    print(f"Split (seed={args.seed}): {len(train)} train, {len(test)} test")
    print(f"Distinct terms: {len(set(groups[train]))} train, {len(set(groups[test]))} test")

    # Learn the vocabulary and IDF weights on training text, then reuse them at test time.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    train_features = vectorizer.fit_transform(documents[train])
    test_features = vectorizer.transform(documents[test])
    print(f"Training vocabulary: {train_features.shape[1]} TF-IDF features")

    recall_by_method = []
    print("\nHeld-out metrics")
    print(f"{'Method':<26} {'Accuracy':>10} {'Balanced acc.':>14} {'Macro F1':>10}")
    # Both methods use the same model, features, and split. Only the loss offsets differ.
    for name, offsets in (
        ("Ordinary cross-entropy", np.zeros(len(classes))),
        (f"Logit adjustment (tau={args.tau:g})", args.tau * np.log(priors)),
    ):
        weights, bias = fit_classifier(train_features, targets[train], offsets)
        # The training-time method predicts from the raw logits (no offset).
        predictions = (test_features @ weights + bias).argmax(axis=1)
        accuracy = accuracy_score(targets[test], predictions)
        # Balanced accuracy averages recall across communities, giving each equal weight.
        balanced_accuracy = balanced_accuracy_score(targets[test], predictions)
        macro_f1 = f1_score(targets[test], predictions, average="macro", zero_division=0)
        recall_by_method.append(recall_score(targets[test], predictions, average=None))
        print(f"{name:<26} {accuracy:>10.4f} {balanced_accuracy:>14.4f} {macro_f1:>10.4f}")

    train_term_counts = Counter(zip(targets[train], groups[train]))
    test_term_counts = Counter(zip(targets[test], groups[test]))
    print("\nPer-class recall and support")
    print(f"{'Community':<16} {'Train rows':>10} {'Test rows':>10} {'Train terms':>12} "
          f"{'Test terms':>11} {'Prior':>7} {'Ordinary':>9} {'Adjusted':>9}")
    for index, label in enumerate(classes):
        train_terms = sum(class_id == index for class_id, _ in train_term_counts)
        test_terms = sum(class_id == index for class_id, _ in test_term_counts)
        ordinary, adjusted = (recalls[index] for recalls in recall_by_method)
        print(f"{label:<16} {train_counts[index]:>10} {test_counts[index]:>10} {train_terms:>12} "
              f"{test_terms:>11} {priors[index]:>7.3f} {ordinary:>9.4f} {adjusted:>9.4f}")


def main():
    parser = argparse.ArgumentParser(description="Task III: reproduce logit-adjusted softmax loss on SLAyiNG.")
    parser.add_argument("--data", type=Path, help="Local SLAyiNG JSON (default: download pinned release).")
    parser.add_argument("--tau", type=float, default=1.0, help="Logit adjustment strength (default: 1).")
    parser.add_argument("--seed", type=int, default=42, help="Grouped split seed (default: 42).")
    parser.add_argument("--min-terms", type=int, default=5, help="Minimum distinct terms per label (default: 5).")
    args = parser.parse_args()
    if not np.isfinite(args.tau) or args.tau < 0:
        parser.error("--tau must be a finite nonnegative number.")
    if args.min_terms < 2:
        parser.error("--min-terms must be at least 2.")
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
