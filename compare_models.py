import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    PrecisionRecallDisplay,
)
import warnings
from sklearn.exceptions import UndefinedMetricWarning

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)


EXPECTED_COLUMNS = [
    "senior_citizen",
    "tenure",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
    "has_partner",
    "has_dependents",
    "churned",
]

TARGET = "churned"
FEATURES = [col for col in EXPECTED_COLUMNS if col != TARGET]


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a production-ready model comparison pipeline."
    )

    parser.add_argument(
        "--data-path",
        required=True,
        help="Path to the input CSV dataset."
    )

    parser.add_argument(
        "--output-dir",
        default="./output",
        help="Directory where results and plots will be saved."
    )

    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds."
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducibility."
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data and show configuration without training models."
    )

    return parser.parse_args()


def load_data(data_path):
    data_path = Path(data_path)

    if not data_path.exists():
        logging.error(f"Data file not found: {data_path}")
        sys.exit(1)

    logging.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)

    logging.info(f"Loaded data with shape: {df.shape}")
    return df


def validate_data(df):
    missing_columns = [col for col in EXPECTED_COLUMNS if col not in df.columns]

    if missing_columns:
        logging.error(f"Missing required columns: {missing_columns}")
        logging.error(f"Available columns: {list(df.columns)}")
        sys.exit(1)

    if df[TARGET].nunique() != 2:
        logging.error("Target column must contain exactly two classes.")
        sys.exit(1)

    logging.info("Data validation passed.")
    logging.info(f"Class distribution:\n{df[TARGET].value_counts(normalize=True)}")


def build_models(random_seed):
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=random_seed))
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            random_state=random_seed
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=random_seed
        ),
        "Balanced Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced",
            random_state=random_seed
        ),
    }


def show_dry_run_config(df, args, models, output_dir):
    logging.info("Dry run mode enabled. No models will be trained.")
    logging.info(f"Dataset shape: {df.shape}")
    logging.info(f"Features: {FEATURES}")
    logging.info(f"Target: {TARGET}")
    logging.info(f"Models to compare: {list(models.keys())}")
    logging.info(f"CV folds: {args.n_folds}")
    logging.info(f"Random seed: {args.random_seed}")
    logging.info(f"Output directory: {output_dir}")


def train_and_evaluate(df, models, n_folds, random_seed):
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_seed
    )

    cv = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=random_seed
    )

    results = []
    fitted_models = {}

    for name, model in models.items():
        logging.info(f"Training and evaluating: {name}")

        cv_scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "average_precision"],
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        fitted_models[name] = model

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        results.append({
            "model": name,
            "cv_pr_auc_mean": cv_scores["test_average_precision"].mean(),
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred, zero_division=0),
            "test_recall": recall_score(y_test, y_pred, zero_division=0),
            "test_f1": f1_score(y_test, y_pred, zero_division=0),
            "test_pr_auc": average_precision_score(y_test, y_prob),
        })

    results_df = pd.DataFrame(results).sort_values(
        by="test_pr_auc",
        ascending=False
    )

    return results_df, fitted_models, X_test, y_test


def save_results(results_df, fitted_models, X_test, y_test, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "metrics.csv"
    summary_path = output_dir / "summary.txt"
    pr_curve_path = output_dir / "pr_curves.png"

    results_df.to_csv(metrics_path, index=False)
    logging.info(f"Saved metrics to {metrics_path}")

    best_model = results_df.iloc[0]["model"]

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("Model Comparison Summary\n")
        file.write("========================\n\n")
        file.write(results_df.to_string(index=False))
        file.write(f"\n\nBest model by PR-AUC: {best_model}\n")

    logging.info(f"Saved summary to {summary_path}")

    fig, ax = plt.subplots(figsize=(8, 6))

    top_3_models = results_df.head(3)["model"].tolist()

    for name in top_3_models:
        PrecisionRecallDisplay.from_estimator(
            fitted_models[name],
            X_test,
            y_test,
            name=name,
            ax=ax
        )

    ax.set_title("Precision-Recall Curves for Top 3 Models")
    plt.tight_layout()
    plt.savefig(pr_curve_path)
    plt.close()

    logging.info(f"Saved PR curve plot to {pr_curve_path}")


def main():
    setup_logging()
    args = parse_args()

    output_dir = Path(args.output_dir)

    df = load_data(args.data_path)
    validate_data(df)

    models = build_models(args.random_seed)

    if args.dry_run:
        show_dry_run_config(df, args, models, output_dir)
        return

    results_df, fitted_models, X_test, y_test = train_and_evaluate(
        df=df,
        models=models,
        n_folds=args.n_folds,
        random_seed=args.random_seed
    )

    save_results(
        results_df=results_df,
        fitted_models=fitted_models,
        X_test=X_test,
        y_test=y_test,
        output_dir=output_dir
    )

    logging.info("Pipeline completed successfully.")


if __name__ == "__main__":
    main()