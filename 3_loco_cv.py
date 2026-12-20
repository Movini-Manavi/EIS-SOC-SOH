import os
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor


def run_loco_cv(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """
    Leave-One-Cell-Out Cross-Validation (LOCO-CV):
    Trains on 7 cells and tests on the remaining 1 unseen cell, repeating
    8 times so every physical cell gets evaluated fairly.
    """
    groups = df["BATTERY_ID"]
    y = df[target_col]
    X = df.drop(columns=["BATTERY_ID", "SOH", "SOC"])

    logo = LeaveOneGroupOut()

    models = {
        "ExtraTrees": lambda: ExtraTreesRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=2,
            max_features=0.7,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": lambda: XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
        ),
    }

    print("=" * 65)
    print(f"8-CELL LEAVE-ONE-CELL-OUT CV | TARGET: {target_col}")
    print("=" * 65)

    summary_rows = []

    for model_name, build_model in models.items():
        fold_rmses, fold_maes = [], []
        all_true, all_preds = [], []

        print(f"\n--- {model_name} ---")
        for train_idx, test_idx in logo.split(X, y, groups):
            test_cell = groups.iloc[test_idx].iloc[0]

            model = build_model()
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            preds = model.predict(X.iloc[test_idx])

            y_true = y.iloc[test_idx].values
            rmse = np.sqrt(mean_squared_error(y_true, preds))
            mae = mean_absolute_error(y_true, preds)

            fold_rmses.append(rmse)
            fold_maes.append(mae)
            all_true.extend(y_true)
            all_preds.extend(preds)

            print(f"  Test {test_cell}: RMSE = {rmse:.2f}% | MAE = {mae:.2f}%")

        # Overall metrics pooled across all 500 out-of-fold predictions
        overall_rmse = np.sqrt(mean_squared_error(all_true, all_preds))
        overall_mae = mean_absolute_error(all_true, all_preds)
        overall_r2 = r2_score(all_true, all_preds)

        print(
            f"  >> MEAN FOLD RMSE: {np.mean(fold_rmses):.2f}% ± {np.std(fold_rmses):.2f}% | "
            f"POOLED RMSE: {overall_rmse:.2f}% | R2: {overall_r2:.4f}"
        )

        summary_rows.append({
            "Target": target_col,
            "Model": model_name,
            "Mean_Fold_RMSE(%)": round(np.mean(fold_rmses), 2),
            "Std_Fold_RMSE(%)": round(np.std(fold_rmses), 2),
            "Pooled_RMSE(%)": round(overall_rmse, 2),
            "Pooled_MAE(%)": round(overall_mae, 2),
            "Pooled_R2": round(overall_r2, 4),
        })

    return pd.DataFrame(summary_rows)


if __name__ == "__main__":
    data = pd.read_csv("processed_data/inr_ready.csv")

    soh_summary = run_loco_cv(data, "SOH")
    soc_summary = run_loco_cv(data, "SOC")

    full_summary = pd.concat([soh_summary, soc_summary], ignore_index=True)
    os.makedirs("results", exist_ok=True)
    full_summary.to_csv("results/loco_cv_summary.csv", index=False)

    print("\nSaved summary table -> results/loco_cv_summary.csv")
    print(full_summary.to_string(index=False))