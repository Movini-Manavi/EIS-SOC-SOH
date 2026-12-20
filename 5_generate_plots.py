import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_squared_error, r2_score


def make_plots_for_target(df: pd.DataFrame, target_col: str, output_dir: str) -> None:
    groups = df["BATTERY_ID"]
    y = df[target_col]
    X = df.drop(columns=["BATTERY_ID", "SOH", "SOC"])

    # 1. Collect out-of-fold predictions across all 8 cells (unseen-cell performance)
    logo = LeaveOneGroupOut()
    oof_preds = np.zeros(len(df))

    for train_idx, test_idx in logo.split(X, y, groups):
        model = ExtraTreesRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=2,
            max_features=0.7,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof_preds[test_idx] = model.predict(X.iloc[test_idx])

    rmse = np.sqrt(mean_squared_error(y, oof_preds))
    r2 = r2_score(y, oof_preds)

    # --------------------------------------------------------------------------
    # PLOT A: Actual vs. Predicted Scatter Plot
    # --------------------------------------------------------------------------
    plt.figure(figsize=(6.5, 5.5))
    plt.scatter(y, oof_preds, alpha=0.65, edgecolors="k", linewidths=0.4, s=35, label="Unseen Cell Sweeps")

    min_val = min(y.min(), oof_preds.min()) - 2
    max_val = max(y.max(), oof_preds.max()) + 2
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.8, label="Ideal Prediction (y = x)")

    plt.title(f"INR18650 {target_col} Prediction (8-Cell LOCO-CV)\nRMSE = {rmse:.2f}% | R² = {r2:.4f}", fontsize=12)
    plt.xlabel(f"Actual {target_col} (%)", fontsize=11)
    plt.ylabel(f"Predicted {target_col} (%)", fontsize=11)
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    scatter_path = os.path.join(output_dir, f"{target_col.lower()}_actual_vs_predicted.png")
    plt.savefig(scatter_path, dpi=300)
    plt.close()
    print(f"Saved -> {scatter_path}")

    # --------------------------------------------------------------------------
    # PLOT B: Top 12 Feature Importances (Trained on Full Dataset)
    # --------------------------------------------------------------------------
    full_model = ExtraTreesRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=2,
        max_features=0.7,
        random_state=42,
        n_jobs=-1,
    )
    full_model.fit(X, y)

    importances = pd.Series(full_model.feature_importances_, index=X.columns)
    top_12 = importances.nlargest(12).sort_values(ascending=True)

    plt.figure(figsize=(7.5, 5.0))
    top_12.plot(kind="barh", color="#2b6cb0", edgecolor="black", linewidth=0.5)
    plt.title(f"Top 12 Most Important Features for {target_col} (ExtraTrees)", fontsize=12)
    plt.xlabel("Relative Importance Score", fontsize=11)
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()

    fi_path = os.path.join(output_dir, f"{target_col.lower()}_feature_importance.png")
    plt.savefig(fi_path, dpi=300)
    plt.close()
    print(f"Saved -> {fi_path}")


if __name__ == "__main__":
    data = pd.read_csv("processed_data/inr_ready.csv")
    out_folder = "plots"
    os.makedirs(out_folder, exist_ok=True)

    make_plots_for_target(data, "SOH", out_folder)
    make_plots_for_target(data, "SOC", out_folder)