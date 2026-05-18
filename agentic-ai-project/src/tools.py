"""
tools.py — All callable tools available to the AI agent.

Each tool function is a pure Python function. The agent calls them
based on Claude's tool-use decisions.
"""

import io
import base64
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving files
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

# ── Global state (in-memory store shared across tool calls in one run) ──────
_STATE: dict = {}


# ─────────────────────────────────────────────────────────────────────────────
# Tool 1 – Load dataset
# ─────────────────────────────────────────────────────────────────────────────
def load_dataset(name: str = "iris") -> dict:
    """
    Load a small built-in sklearn dataset into memory.

    Supported names: iris, wine, breast_cancer, digits
    Returns a summary dict so the agent knows what was loaded.
    """
    loaders = {
        "iris":          datasets.load_iris,
        "wine":          datasets.load_wine,
        "breast_cancer": datasets.load_breast_cancer,
        "digits":        datasets.load_digits,
    }
    name = name.lower().strip()
    if name not in loaders:
        return {"error": f"Unknown dataset '{name}'. Choose from: {list(loaders)}"}

    raw = loaders[name]()
    df = pd.DataFrame(raw.data, columns=raw.feature_names)
    df["target"] = raw.target
    df["target_name"] = [raw.target_names[t] for t in raw.target]

    _STATE["df"]          = df
    _STATE["target_names"] = list(raw.target_names)
    _STATE["feature_names"] = list(raw.feature_names)
    _STATE["dataset_name"]  = name

    return {
        "status":       "loaded",
        "dataset":      name,
        "rows":         len(df),
        "columns":      list(df.columns),
        "target_names": list(raw.target_names),
        "feature_names": list(raw.feature_names),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool 2 – Describe dataset
# ─────────────────────────────────────────────────────────────────────────────
def describe_dataset() -> dict:
    """Return descriptive statistics and class distribution."""
    if "df" not in _STATE:
        return {"error": "No dataset loaded. Call load_dataset first."}

    df = _STATE["df"]
    desc = df.describe().round(3).to_dict()
    class_dist = df["target_name"].value_counts().to_dict()
    missing = df.isnull().sum().to_dict()

    return {
        "shape":              list(df.shape),
        "statistics":         desc,
        "class_distribution": class_dist,
        "missing_values":     missing,
        "dtypes":             {c: str(t) for c, t in df.dtypes.items()},
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool 3 – Visualise data
# ─────────────────────────────────────────────────────────────────────────────
def visualize_data(plot_type: str = "pairplot", feature_x: str = "",
                   feature_y: str = "") -> dict:
    """
    Generate a chart and save it to data/plot.png.

    plot_type options: pairplot | histogram | scatter | correlation | boxplot
    """
    if "df" not in _STATE:
        return {"error": "No dataset loaded. Call load_dataset first."}

    df    = _STATE["df"]
    feats = _STATE["feature_names"]
    path  = "data/plot.png"

    fig, ax = plt.subplots(figsize=(10, 7))

    try:
        if plot_type == "pairplot":
            plt.close(fig)
            g = sns.pairplot(df, hue="target_name", diag_kind="kde",
                             plot_kws={"alpha": 0.6})
            g.fig.suptitle(f"{_STATE['dataset_name'].title()} — Pair Plot",
                           y=1.02, fontsize=14)
            g.fig.savefig(path, bbox_inches="tight", dpi=120)
            plt.close("all")

        elif plot_type == "histogram":
            df[feats].hist(bins=20, figsize=(12, 8), color="steelblue",
                           edgecolor="white", ax=None)
            plt.suptitle("Feature Distributions", fontsize=14)
            plt.tight_layout()
            plt.savefig(path, dpi=120)
            plt.close("all")

        elif plot_type == "scatter":
            fx = feature_x or feats[0]
            fy = feature_y or feats[1]
            for cls in df["target_name"].unique():
                sub = df[df["target_name"] == cls]
                ax.scatter(sub[fx], sub[fy], label=cls, alpha=0.7, s=60)
            ax.set_xlabel(fx); ax.set_ylabel(fy)
            ax.set_title(f"Scatter: {fx} vs {fy}")
            ax.legend()
            fig.savefig(path, dpi=120, bbox_inches="tight")
            plt.close("all")

        elif plot_type == "correlation":
            corr = df[feats].corr()
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                        linewidths=0.5, ax=ax)
            ax.set_title("Feature Correlation Matrix")
            fig.savefig(path, dpi=120, bbox_inches="tight")
            plt.close("all")

        elif plot_type == "boxplot":
            feat = feature_x or feats[0]
            sns.boxplot(x="target_name", y=feat, data=df, ax=ax,
                        palette="Set2")
            ax.set_title(f"Box Plot — {feat} by Class")
            fig.savefig(path, dpi=120, bbox_inches="tight")
            plt.close("all")

        else:
            plt.close("all")
            return {"error": f"Unknown plot_type '{plot_type}'."}

        return {"status": "saved", "path": path, "plot_type": plot_type}

    except Exception as exc:
        plt.close("all")
        return {"error": str(exc)}


# ─────────────────────────────────────────────────────────────────────────────
# Tool 4 – Train a classifier
# ─────────────────────────────────────────────────────────────────────────────
def train_model(model_type: str = "random_forest",
                test_size: float = 0.2) -> dict:
    """
    Train a classifier on the loaded dataset.

    model_type: random_forest | logistic_regression
    test_size:  fraction for test split (0.1 – 0.4)
    """
    if "df" not in _STATE:
        return {"error": "No dataset loaded. Call load_dataset first."}

    df    = _STATE["df"]
    feats = _STATE["feature_names"]
    X     = df[feats].values
    y     = df["target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    if model_type == "random_forest":
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    elif model_type == "logistic_regression":
        model = LogisticRegression(max_iter=1000, random_state=42)
    else:
        return {"error": f"Unknown model_type '{model_type}'."}

    model.fit(X_train, y_train)
    preds   = model.predict(X_test)
    acc     = round(accuracy_score(y_test, preds), 4)
    report  = classification_report(y_test, preds,
                                    target_names=_STATE["target_names"],
                                    output_dict=True)
    cm      = confusion_matrix(y_test, preds).tolist()

    # feature importances (RF only)
    importances = {}
    if hasattr(model, "feature_importances_"):
        importances = {
            f: round(float(v), 4)
            for f, v in zip(feats, model.feature_importances_)
        }
        importances = dict(sorted(importances.items(),
                                  key=lambda x: -x[1]))

    # persist for predict tool
    _STATE["model"]   = model
    _STATE["scaler"]  = scaler
    _STATE["feature_names"] = feats

    return {
        "model":              model_type,
        "train_samples":      int(len(X_train)),
        "test_samples":       int(len(X_test)),
        "accuracy":           acc,
        "classification_report": report,
        "confusion_matrix":   cm,
        "feature_importances": importances,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool 5 – Predict
# ─────────────────────────────────────────────────────────────────────────────
def predict(features: list[float]) -> dict:
    """
    Predict the class for a single sample.

    features: list of numeric values (one per feature, in order).
    """
    if "model" not in _STATE:
        return {"error": "No model trained. Call train_model first."}

    feats = _STATE["feature_names"]
    if len(features) != len(feats):
        return {
            "error": (
                f"Expected {len(feats)} features "
                f"({feats}), got {len(features)}."
            )
        }

    X      = np.array(features).reshape(1, -1)
    X_sc   = _STATE["scaler"].transform(X)
    pred   = int(_STATE["model"].predict(X_sc)[0])
    proba  = _STATE["model"].predict_proba(X_sc)[0]
    label  = _STATE["target_names"][pred]

    return {
        "predicted_class": label,
        "class_index":     pred,
        "probabilities":   {
            name: round(float(p), 4)
            for name, p in zip(_STATE["target_names"], proba)
        },
        "input_features": dict(zip(feats, features)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool registry — used by agent.py to build the tools list for Claude
# ─────────────────────────────────────────────────────────────────────────────
TOOL_REGISTRY = {
    "load_dataset":   load_dataset,
    "describe_dataset": describe_dataset,
    "visualize_data": visualize_data,
    "train_model":    train_model,
    "predict":        predict,
}

TOOL_SCHEMAS = [
    {
        "name": "load_dataset",
        "description": (
            "Load a small built-in dataset into memory. "
            "Must be called before any other tool. "
            "Supported: iris, wine, breast_cancer, digits."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Dataset name (iris | wine | breast_cancer | digits)",
                    "enum": ["iris", "wine", "breast_cancer", "digits"],
                }
            },
            "required": ["name"],
        },
    },
    {
        "name": "describe_dataset",
        "description": (
            "Return descriptive statistics, class distribution, "
            "missing values, and dtypes for the loaded dataset."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "visualize_data",
        "description": (
            "Generate and save a chart to data/plot.png. "
            "plot_type: pairplot | histogram | scatter | correlation | boxplot. "
            "feature_x and feature_y are used for scatter/boxplot."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "plot_type": {
                    "type": "string",
                    "enum": ["pairplot", "histogram", "scatter",
                             "correlation", "boxplot"],
                },
                "feature_x": {"type": "string"},
                "feature_y": {"type": "string"},
            },
            "required": ["plot_type"],
        },
    },
    {
        "name": "train_model",
        "description": (
            "Train a classifier (random_forest or logistic_regression) "
            "on the loaded dataset and return accuracy + full report."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "model_type": {
                    "type": "string",
                    "enum": ["random_forest", "logistic_regression"],
                },
                "test_size": {
                    "type": "number",
                    "description": "Fraction for test split, e.g. 0.2",
                },
            },
            "required": ["model_type"],
        },
    },
    {
        "name": "predict",
        "description": (
            "Predict the class for a single sample given its feature values. "
            "train_model must be called first."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "features": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Numeric feature values in the same order as the dataset columns.",
                }
            },
            "required": ["features"],
        },
    },
]
