import os
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_feature_set(df: pd.DataFrame, target_col: str, feature_cols: list) -> dict:
    """Runs 8-cell LOCO-CV using only the specified subset of input columns."""
    groups = df["BATTERY_ID"]
    y = df[target_col]
    X = df[feature_cols]

    logo = LeaveOneGroupOut()
    all_true, all_preds = [], []

    for train_idx, test_idx in logo.split(X, y, groups):
        model = ExtraTreesRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=2,
            max_features=0.7 if len(feature_cols) > 1 else 1.0,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = model.predict(X.iloc[test_idx])

        all_true.extend(y.iloc[test_idx].values)
        all_preds.extend(preds)

    return {
        "RMSE(%)": round(float(np.sqrt(mean_squared_error(all_true, all_preds))), 2),
        "MAE(%)": round(float(mean_absolute_error(all_true, all_preds)), 2),
        "R2": round(float(r2_score(all_true, all_preds)), 4),
    }


if __name__ == "__main__":
    data = pd.read_csv("processed_data/inr_ready.csv")

    all_features = [c for c in data.columns if c not in ["BATTERY_ID", "SOH", "SOC"]]
    eis_only_features = [c for c in all_features if c != "OCV"]
    ocv_only_features = ["OCV"]

    feature_sets = {
        "OCV Only": ocv_only_features,
        "EIS Only": eis_only_features,
        "EIS + OCV": all_features,
    }

    rows = []
    for target in ["SOH", "SOC"]:
        for set_name, cols in feature_sets.items():
            metrics = evaluate_feature_set(data, target, cols)
            rows.append({
                "Target": target,
                "Feature_Set": set_name,
                "Num_Features": len(cols),
                **metrics,
            })

    results_df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    results_df.to_csv("results/ablation_eis_vs_ocv.csv", index=False)

    print("=" * 65)
    print("ABLATION STUDY: OCV ONLY vs. EIS ONLY vs. EIS + OCV (8-CELL CV)")
    print("=" * 65)
    print(results_df.to_string(index=False))
    print("\nSaved -> results/ablation_eis_vs_ocv.csv")