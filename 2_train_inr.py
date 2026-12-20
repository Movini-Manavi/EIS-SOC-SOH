import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor


def train_target(df: pd.DataFrame, target_col: str, model_save_path: str) -> None:
    # 'groups' holds the battery ID (e.g., EISexpCell01) for every row
    groups = df["BATTERY_ID"]

    # 'y' is the true value we want to predict (either "SOH" or "SOC")
    y = df[target_col]

    # 'X' is the input feature table (OCV, R0, peak, slope, and all 15 frequencies).
    # We drop BATTERY_ID (not a physical feature) and both SOH & SOC so the SOH
    # model cannot cheat by looking at SOC, and vice versa.
    X = df.drop(columns=["BATTERY_ID", "SOH", "SOC"])

    # ==========================================================================
    # LEAKAGE-FREE TRAIN / TEST SPLIT (By Physical Battery)
    # ==========================================================================
    # Standard random train_test_split would put sweeps from the SAME battery into
    # both train and test sets, giving fake ~99.9% accuracy.
    # GroupShuffleSplit holds out 25% of ENTIRE BATTERIES (2 out of 8 cells) for
    # testing so we measure real-world accuracy on brand-new unseen cells.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    print("=" * 55)
    print(f"TARGET: {target_col} | Train sweeps: {len(X_train)} | Test sweeps: {len(X_test)}")
    print(f"Held-out test cells: {groups.iloc[test_idx].unique().tolist()}")
    print("=" * 55)

    # ==========================================================================
    # DEFINE MODELS TO COMPARE
    # ==========================================================================
    models = {
        # Extra Trees (Extremely Randomized Trees):
        # Builds 200 independent decision trees in parallel using random split
        # thresholds, then averages their predictions. Very robust to noisy EIS data.
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=200,      # Number of trees in the forest
            max_depth=15,          # Max if-else depth per tree (prevents memorization)
            min_samples_leaf=2,    # Minimum sweeps required in each final leaf
            max_features=0.7,      # Each split checks 70% of features randomly
            random_state=42,       # Fixes randomness so results are reproducible
            n_jobs=-1,             # Use all CPU cores for faster training
        ),

        # XGBoost (Extreme Gradient Boosting):
        # Builds 300 shallow trees sequentially, where each new tree learns to
        # correct the remaining errors (residuals) of the previous trees.
        "XGBoost": XGBRegressor(
            n_estimators=300,      # Number of sequential boosting rounds
            learning_rate=0.05,    # Step size (eta): small steps prevent overfitting
            max_depth=4,           # Shallow trees capture general physical patterns
            subsample=0.8,         # Each tree trains on 80% of rows randomly
            colsample_bytree=0.7,  # Each tree uses 70% of features randomly
            reg_lambda=1.0,        # L2 regularization penalty to keep leaf values smooth
            random_state=42,
            n_jobs=-1,
        ),
    }

    best_rmse = float("inf")
    best_name = ""
    best_model = None
    best_preds = None

    # Train and evaluate each model on the exact same held-out test batteries
    for name, model in models.items():
        # Learn patterns from the training batteries
        model.fit(X_train, y_train)

        # Predict SOH or SOC on the unseen test batteries
        preds = model.predict(X_test)

        # Evaluation metrics:
        # - RMSE: Root Mean Squared Error (penalizes large errors more heavily; lower is better)
        # - MAE:  Mean Absolute Error (average % error; lower is better)
        # - R2:   Coefficient of Determination (1.0 = perfect fit; closer to 1 is better)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)

        print(f"  {name:12s} -> RMSE: {rmse:.2f}% | MAE: {mae:.2f}% | R2: {r2:.4f}")

        # Keep track of whichever model achieves the lowest test RMSE
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_model = model
            best_preds = preds

    # Display a quick table comparing actual vs predicted values for 8 test sweeps
    print(f"\nBest {target_col} Model: {best_name} (RMSE: {best_rmse:.2f}%)")
    preview = pd.DataFrame({
        f"Actual_{target_col}": np.round(y_test.values[:8], 2),
        f"Predicted_{target_col}": np.round(best_preds[:8], 2),
        "Error": np.round(best_preds[:8] - y_test.values[:8], 2),
    })
    print(preview.to_string(index=False))

    # ==========================================================================
    # SAVE THE WINNING MODEL FOR LIVE PC INFERENCE
    # ==========================================================================
    # We save the trained model AND the exact list of 'feature_columns' together.
    # When your STM32/ESP32 sends live data to the PC dashboard, the dashboard
    # will arrange incoming features in this exact column order before predicting.
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    joblib.dump(
        {
            "model_name": best_name,
            "target": target_col,
            "model": best_model,
            "feature_columns": list(X.columns),
        },
        model_save_path,
    )
    print(f"Saved -> {model_save_path}\n")


if __name__ == "__main__":
    # Load the cleaned INR dataset produced by 1_prepare_inr.py
    data = pd.read_csv("processed_data/inr_ready.csv")

    # Train and save the two independent models one after another
    train_target(data, "SOH", "saved_models/inr_soh_model.joblib")
    train_target(data, "SOC", "saved_models/inr_soc_model.joblib")