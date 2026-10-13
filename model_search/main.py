import argparse
import json
import os
import random

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    parser = argparse.ArgumentParser(description="Train and validate the paper's TabPFN model.")
    parser.add_argument("--config", default=os.path.join(BASE_DIR, "config.yaml"))
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--validation-data-path", default=None)
    parser.add_argument("--scoring", default=None)
    parser.add_argument("--oversampling", choices=["true", "false"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-trials", type=int, default=None, help="Accepted for runner compatibility; unused.")
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--exp-name", default=None)
    parser.add_argument("--tabpfn-device", choices=["auto", "cpu", "cuda"], default=None)
    return parser.parse_args()


def parse_bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value == "true":
        return True
    if value == "false":
        return False
    raise ValueError(f"Unsupported boolean value: {value}")


def resolve_path(path, base_dir):
    return os.path.abspath(path if os.path.isabs(path) else os.path.join(base_dir, path))


def load_cohort(path, dictionary_path):
    frame = pd.read_csv(path, sep=";", encoding="cp1251")
    dictionary = pd.read_csv(dictionary_path)
    header_to_canonical = {}
    for row in dictionary.itertuples(index=False):
        for header in (row.train_header, row.validation_header):
            if isinstance(header, str) and header:
                header_to_canonical[header] = row.canonical_name
    frame = frame.rename(columns={column: header_to_canonical.get(column, column) for column in frame.columns})
    return frame.rename(columns={"Gender": "sex"})


def prepare_data(training_path, validation_path, dictionary_path):
    training = load_cohort(training_path, dictionary_path)
    validation = load_cohort(validation_path, dictionary_path)
    predictor_groups = {"gray_matter_predictor", "white_matter_predictor", "lesion_volume"}
    dictionary = pd.read_csv(dictionary_path)
    imaging_features = dictionary.loc[dictionary.group.isin(predictor_groups), "canonical_name"].tolist()
    feature_names = ["sex", "age_years", "post_onset_months"] + [
        name for name in imaging_features if name in training.columns and name in validation.columns
    ]
    categorical_features = ["sex"]
    numerical_features = [name for name in feature_names if name != "sex"]
    if training[feature_names].isnull().any().any() or validation[feature_names].isnull().any().any():
        raise ValueError("Predictors contain missing values; imputation must be defined before training.")
    return (
        training[feature_names],
        (training["severity_level"] >= 2).astype(int),
        validation[feature_names],
        (validation["severity_level"] >= 2).astype(int),
        numerical_features,
        categorical_features,
    )


def resolve_device(device):
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_pipeline(numerical_features, categorical_features, device, seed):
    from tabpfn import TabPFNClassifier

    preprocessor = ColumnTransformer(
        [
            ("numerical", StandardScaler(), numerical_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )
    model = TabPFNClassifier(n_estimators=4, device=device, random_state=seed)
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def positive_class_probability(model, features):
    probabilities = model.predict_proba(features)
    classes = list(model.named_steps["model"].classes_)
    return probabilities[:, classes.index(1)]


def calculate_metrics(y_true, y_pred, y_probability):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "sensitivity": recall_score(y_true, y_pred, pos_label=1),
        "specificity": recall_score(y_true, y_pred, pos_label=0),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1),
        "roc_auc": roc_auc_score(y_true, y_probability),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
    }


def cross_validate_model(X, y, numerical_features, categorical_features, device, seed, cv):
    fold_metrics = []
    predictions = np.zeros(len(y), dtype=int)
    probabilities = np.zeros(len(y), dtype=float)
    for train_index, test_index in cv.split(X, y):
        model = make_pipeline(numerical_features, categorical_features, device, seed)
        model.fit(X.iloc[train_index], y.iloc[train_index])
        predictions[test_index] = model.predict(X.iloc[test_index])
        probabilities[test_index] = positive_class_probability(model, X.iloc[test_index])
        fold_metrics.append(calculate_metrics(y.iloc[test_index], predictions[test_index], probabilities[test_index]))
    return {
        metric: f"{np.mean([fold[metric] for fold in fold_metrics]):.3f} ± {np.std([fold[metric] for fold in fold_metrics]):.3f}"
        for metric in fold_metrics[0]
    }, confusion_matrix(y, predictions).tolist()


def format_validation_metrics(metrics):
    return {f"validation_{metric}": round(value, 3) for metric, value in metrics.items()}


def main():
    args = parse_args()
    config_path = os.path.abspath(args.config)
    config_dir = os.path.dirname(config_path)
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    seed = args.seed if args.seed is not None else config["seed"]
    device = resolve_device(args.tabpfn_device or config.get("tabpfn_device", "auto"))
    oversampling = parse_bool(args.oversampling) if args.oversampling is not None else config.get("oversampling", False)
    if oversampling:
        raise ValueError("The paper's reported TabPFN model does not use SMOTE; set --oversampling false.")

    training_path = resolve_path(args.data_path or config["data_path"], config_dir)
    validation_path = resolve_path(args.validation_data_path or config["validation_data_path"], config_dir)
    dictionary_path = resolve_path(config["data_dictionary_path"], config_dir)
    X, y, X_validation, y_validation, numerical_features, categorical_features = prepare_data(
        training_path, validation_path, dictionary_path
    )

    np.random.seed(seed)
    random.seed(seed)
    cv = StratifiedKFold(
        n_splits=config["cross_validation"]["n_splits"],
        shuffle=config["cross_validation"]["shuffle"],
        random_state=seed,
    )
    training_metrics, training_confusion = cross_validate_model(
        X, y, numerical_features, categorical_features, device, seed, cv
    )

    final_model = make_pipeline(numerical_features, categorical_features, device, seed)
    final_model.fit(X, y)
    validation_predictions = final_model.predict(X_validation)
    validation_probabilities = positive_class_probability(final_model, X_validation)
    validation_metrics = calculate_metrics(y_validation, validation_predictions, validation_probabilities)
    validation_confusion = confusion_matrix(y_validation, validation_predictions).tolist()

    output_root = os.path.abspath(args.output_root or config.get("output_root", BASE_DIR))
    experiment_name = args.exp_name or "TabPFN_binary_n_estimators=4_SMOTE=False"
    experiment_dir = os.path.join(output_root, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)
    model_path = os.path.join(experiment_dir, "TabPFNClassifier.joblib")
    joblib.dump(final_model, model_path)

    result = {
        "idx": 0,
        "combination": "[[0, 1], [2, 3, 4, 5]]",
        "sample_size": len(X),
        **training_metrics,
        **format_validation_metrics(validation_metrics),
        "best_params": {"n_estimators": 4, "device": device, "smote": False, "seed": seed},
    }
    result_path = os.path.join(experiment_dir, f"{experiment_name}_TabPFNClassifier.csv")
    pd.DataFrame([result]).to_csv(result_path, index=False)
    with open(os.path.join(experiment_dir, "confusion_matrices.json"), "w", encoding="utf-8") as file:
        json.dump({"training_cv": training_confusion, "validation": validation_confusion}, file, indent=2)

    print(f"Training cohort: {len(X)} samples")
    print(f"Validation cohort: {len(X_validation)} samples")
    print(f"TabPFN device: {device}")
    print(f"Training CV metrics: {training_metrics}")
    print(f"Validation metrics: {validation_metrics}")
    print(f"Validation confusion matrix [[TN, FP], [FN, TP]]: {validation_confusion}")
    print(f"Model saved to: {model_path}")
    print(f"Results saved to: {result_path}")


if __name__ == "__main__":
    main()
