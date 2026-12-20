"""
EIS Battery SOH & SOC Inference Module
--------------------------------------
Loads the trained ExtraTrees models (inr_soh_model.joblib, inr_soc_model.joblib)
and predicts State of Health (SOH %) and State of Charge (SOC %) from a single
EIS frequency sweep + Open Circuit Voltage (OCV).
"""

from __future__ import annotations

import os
from typing import Dict, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

# Exact 15-frequency grid (Hz) expected by the models
TARGET_FREQS = np.array([
    0.12, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0,
    20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0,
], dtype=float)

LOG_F_TARGET = np.log10(TARGET_FREQS)


def extract_features(
    freqs_hz: Sequence[float],
    z_real_ohm: Sequence[float],
    z_img_ohm: Sequence[float],
    ocv_v: float,
) -> Dict[str, float]:
    """
    Convert a raw EIS sweep + OCV into the 79-feature dictionary required by
    the SOH and SOC models.

    Parameters
    ----------
    freqs_hz : Sequence[float]
        Measured frequencies in Hz. Must span at least [0.12, 5000.0] Hz
        (or match TARGET_FREQS directly).
    z_real_ohm : Sequence[float]
        Real impedance Z' in Ohms, aligned with freqs_hz.
    z_img_ohm : Sequence[float]
        Imaginary impedance Z'' in Ohms, aligned with freqs_hz.
        Standard capacitive sign (negative in 1-100 Hz) is enforced automatically.
    ocv_v : float
        Open Circuit Voltage in Volts.

    Returns
    -------
    dict[str, float]
        Dictionary of 79 features matching model `feature_columns`.
    """
    freqs = np.asarray(freqs_hz, dtype=float)
    z_real = np.asarray(z_real_ohm, dtype=float)
    z_img = np.asarray(z_img_ohm, dtype=float)

    if not (len(freqs) == len(z_real) == len(z_img)):
        raise ValueError("freqs_hz, z_real_ohm, and z_img_ohm must have the same length.")

    # Remove NaNs, sort ascending by frequency, drop duplicate frequencies
    valid = np.isfinite(freqs) & np.isfinite(z_real) & np.isfinite(z_img) & (freqs > 0)
    freqs, z_real, z_img = freqs[valid], z_real[valid], z_img[valid]
    order = np.argsort(freqs)
    freqs, z_real, z_img = freqs[order], z_real[order], z_img[order]
    freqs, unique_idx = np.unique(freqs, return_index=True)
    z_real, z_img = z_real[unique_idx], z_img[unique_idx]

    if len(freqs) < 10:
        raise ValueError(f"At least 10 valid frequency points are required (got {len(freqs)}).")

    # Enforce standard EIS sign convention: Zimg negative in 1-100 Hz capacitive band
    mid_mask = (freqs >= 1.0) & (freqs <= 100.0)
    if np.any(mid_mask) and np.mean(z_img[mid_mask]) > 0:
        z_img = -z_img

    # If the sweep already matches TARGET_FREQS exactly, skip interpolation
    if len(freqs) == len(TARGET_FREQS) and np.allclose(freqs, TARGET_FREQS, rtol=1e-4, atol=1e-6):
        zr_int = z_real
        zi_int = z_img
    else:
        if freqs.min() > TARGET_FREQS.min() or freqs.max() < TARGET_FREQS.max():
            raise ValueError(
                f"Frequency sweep [{freqs.min():.4g}, {freqs.max():.4g}] Hz does not cover "
                f"required range [{TARGET_FREQS.min()}, {TARGET_FREQS.max()}] Hz."
            )
        log_f_raw = np.log10(freqs)
        zr_int = interp1d(log_f_raw, z_real, kind="cubic")(LOG_F_TARGET)
        zi_int = interp1d(log_f_raw, z_img, kind="cubic")(LOG_F_TARGET)

    # Phase angle in degrees
    zp_int = np.degrees(np.arctan2(zi_int, zr_int))

    # Electrochemical shape features
    r0 = float(zr_int[np.argmin(np.abs(zi_int))])
    if r0 <= 0:
        raise ValueError(f"Invalid ohmic resistance R0={r0:.6g} Ohm (must be > 0).")

    arc_mask = (TARGET_FREQS >= 1.0) & (TARGET_FREQS <= 500.0)
    z_img_min = float(np.min(zi_int[arc_mask]))

    lf_mask = TARGET_FREQS <= 0.5
    warburg_slope = float(np.polyfit(zr_int[lf_mask], -zi_int[lf_mask], 1)[0])

    features: Dict[str, float] = {
        "OCV": float(ocv_v),
        "feat_r0": r0,
        "feat_z_img_min": z_img_min,
        "feat_warburg_slope": warburg_slope,
    }

    for f, zr, zi, zp in zip(TARGET_FREQS, zr_int, zi_int, zp_int):
        lbl = f"{f:g}Hz"
        features[f"zreal_{lbl}"] = float(zr)
        features[f"zimg_{lbl}"] = float(zi)
        features[f"zphz_{lbl}"] = float(zp)
        features[f"zreal_norm_{lbl}"] = float(zr / r0)
        features[f"zimg_norm_{lbl}"] = float(zi / r0)

    return features


class EISPredictor:
    """Loads both SOH and SOC models once and runs predictions on EIS sweeps."""

    def __init__(
        self,
        soh_model_path: str = "saved_models/inr_soh_model.joblib",
        soc_model_path: str = "saved_models/inr_soc_model.joblib",
    ) -> None:
        if not os.path.exists(soh_model_path):
            raise FileNotFoundError(f"SOH model not found: {soh_model_path}")
        if not os.path.exists(soc_model_path):
            raise FileNotFoundError(f"SOC model not found: {soc_model_path}")

        self._soh_bundle = joblib.load(soh_model_path)
        self._soc_bundle = joblib.load(soc_model_path)

        self.soh_model = self._soh_bundle["model"]
        self.soc_model = self._soc_bundle["model"]
        self.soh_features = self._soh_bundle["feature_columns"]
        self.soc_features = self._soc_bundle["feature_columns"]

    def predict_from_sweep(
        self,
        freqs_hz: Sequence[float],
        z_real_ohm: Sequence[float],
        z_img_ohm: Sequence[float],
        ocv_v: float,
    ) -> Dict[str, float]:
        """Predict SOH (%) and SOC (%) from a raw EIS sweep and OCV (V)."""
        feat_dict = extract_features(freqs_hz, z_real_ohm, z_img_ohm, ocv_v)
        return self.predict_from_features(feat_dict)

    def predict_from_features(self, feat_dict: Dict[str, float]) -> Dict[str, float]:
        """Predict SOH (%) and SOC (%) from a precomputed 79-feature dictionary."""
        X_soh = pd.DataFrame([[feat_dict[c] for c in self.soh_features]], columns=self.soh_features)
        X_soc = pd.DataFrame([[feat_dict[c] for c in self.soc_features]], columns=self.soc_features)

        soh_pred = float(self.soh_model.predict(X_soh)[0])
        soc_pred = float(self.soc_model.predict(X_soc)[0])

        return {
            "soh_percent": round(soh_pred, 2),
            "soc_percent": round(soc_pred, 2),
        }


if __name__ == "__main__":
    # Quick smoke test using synthetic values on TARGET_FREQS
    predictor = EISPredictor()
    dummy_z_real = np.linspace(0.055, 0.032, len(TARGET_FREQS))
    dummy_z_img = np.array([
        -0.018, -0.014, -0.010, -0.008, -0.009, -0.011, -0.010,
        -0.008, -0.005, -0.003, -0.002, -0.001, 0.000, 0.002, 0.006,
    ])
    result = predictor.predict_from_sweep(
        freqs_hz=TARGET_FREQS,
        z_real_ohm=dummy_z_real,
        z_img_ohm=dummy_z_img,
        ocv_v=3.85,
    )
    print("Smoke test prediction:", result)
