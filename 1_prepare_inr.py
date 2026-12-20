import os
import glob
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

# ==============================================================================
# FIXED FREQUENCY GRID
# ==============================================================================
# Lab EIS instruments sweep 40-60 frequencies that may vary slightly between runs.
# We resample every sweep onto 15 fixed frequencies (in Hz) so every row has the
# exact same columns and matches what our STM32 hardware will sweep later.
# Chosen safely inside the raw dataset's range (~0.10 Hz to ~9946 Hz) to avoid
# inaccurate extrapolation outside the measured range.
TARGET_FREQS = np.array([
    0.12, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0,
    20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0
])


def prepare_inr_dataset(input_folder: str, output_csv: str) -> None:
    # Find all .xlsx files (EISexpCell01.xlsx .. EISexpCell08.xlsx) in the folder
    excel_files = sorted(glob.glob(os.path.join(input_folder, "*.xlsx")))
    if not excel_files:
        raise FileNotFoundError(f"No .xlsx files found in: {input_folder}")

    all_rows = []

    # Frequencies span 4 orders of magnitude (0.12 Hz to 5000 Hz).
    # Converting to log10(f) spaces them evenly so interpolation is smooth.
    log_f_target = np.log10(TARGET_FREQS)

    for file_path in excel_files:
        # Extract cell name (e.g., "EISexpCell01") from the filename.
        # Used later to keep entire batteries separate during Train/Test splitting.
        cell_id = os.path.splitext(os.path.basename(file_path))[0]
        print(f"Reading: {cell_id}...")
        xls = pd.ExcelFile(file_path)

        # Loop through every worksheet inside the Excel workbook
        for sheet in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet)

            # Remove any accidental leading/trailing spaces in column headers
            df.columns = [str(c).strip() for c in df.columns]

            # Verify this sheet actually contains EIS measurement columns
            required_cols = [
                "Aging cycle", "SOH(%)", "SOC(%)",
                "Frequency(Hz)", "Zreal(Ohm)", "Zimg(Ohm)", "OCV(V)"
            ]
            if not all(col in df.columns for col in required_cols):
                continue

            # Group rows by (Aging cycle, SOC) so each group = ONE complete EIS sweep.
            # Note: "Aging cycle" and "R_int(%)" are NOT saved as ML inputs because
            # a real user testing an unknown battery will not know them beforehand.
            for (cycle, soc), sweep in df.groupby(["Aging cycle", "SOC(%)"]):
                # Clean the sweep: remove missing values, sort by ascending frequency,
                # and drop duplicate frequencies (required by cubic interpolation).
                sweep = (
                    sweep.dropna(subset=["Frequency(Hz)", "Zreal(Ohm)", "Zimg(Ohm)"])
                    .sort_values("Frequency(Hz)")
                    .drop_duplicates(subset=["Frequency(Hz)"])
                )

                freqs = sweep["Frequency(Hz)"].values.astype(float)
                z_real = sweep["Zreal(Ohm)"].values.astype(float)
                z_img = sweep["Zimg(Ohm)"].values.astype(float)

                # Skip incomplete/corrupted sweeps that don't cover our full target grid
                if len(freqs) < 10 or freqs.min() > TARGET_FREQS.min() or freqs.max() < TARGET_FREQS.max():
                    continue

                # Standardize sign convention:
                # In standard EIS physics, capacitive reactance (Zimg) is negative in
                # the 1 Hz - 100 Hz mid-frequency band. If a file stored -Zimg as
                # positive, flip the sign so all files match.
                mid_mask = (freqs >= 1.0) & (freqs <= 100.0)
                if np.any(mid_mask) and np.mean(z_img[mid_mask]) > 0:
                    z_img = -z_img

                # Cubic spline interpolation:
                # Fits a smooth curve through the raw lab points and evaluates
                # Zreal and Zimg at our exact 15 TARGET_FREQS.
                log_f_raw = np.log10(freqs)
                zr_int = interp1d(log_f_raw, z_real, kind="cubic")(log_f_target)
                zi_int = interp1d(log_f_raw, z_img, kind="cubic")(log_f_target)

                # Compute phase angle in degrees: atan2(Zimg, Zreal)
                # Phase is naturally independent of cell resistance scale.
                zp_int = np.degrees(np.arctan2(zi_int, zr_int))

                # --------------------------------------------------------------
                # ELECTROCHEMICAL SHAPE FEATURES (Domain Knowledge Features)
                # --------------------------------------------------------------
                # 1. Ohmic Resistance (R0):
                #    The real resistance where Zimg crosses closest to 0 (X-axis
                #    intercept on a Nyquist plot). Strongly tracks battery aging (SOH).
                r0 = float(zr_int[np.argmin(np.abs(zi_int))])
                if r0 <= 0:
                    continue

                # 2. Charge-Transfer Arc Peak (Z_img_min):
                #    The most negative imaginary point in the 1-500 Hz semicircle.
                #    Reflects electrode reaction kinetics and interfacial aging.
                arc_mask = (TARGET_FREQS >= 1.0) & (TARGET_FREQS <= 500.0)
                z_img_min = float(np.min(zi_int[arc_mask]))

                # 3. Warburg Diffusion Slope:
                #    Fits a straight line (degree=1 polynomial) to the low-frequency
                #    tail (<= 0.5 Hz) on the Nyquist plot (-Zimg vs Zreal) and grabs
                #    its slope [0]. Captures lithium-ion diffusion behavior.
                lf_mask = TARGET_FREQS <= 0.5
                warburg_slope = float(np.polyfit(zr_int[lf_mask], -zi_int[lf_mask], 1)[0])

                # --------------------------------------------------------------
                # PIVOT INTO A SINGLE ROW (1 Row = 1 Complete Battery Sweep)
                # --------------------------------------------------------------
                # Start the row dictionary with metadata, targets, and summary features
                row = {
                    "BATTERY_ID": cell_id,
                    "SOH": float(sweep["SOH(%)"].iloc[0]),
                    "SOC": float(soc),
                    "OCV": float(sweep["OCV(V)"].iloc[0]),
                    "feat_r0": r0,
                    "feat_z_img_min": z_img_min,
                    "feat_warburg_slope": warburg_slope,
                }

                # Add all 15 frequency points horizontally as separate columns.
                # Also add R0-normalized ratios (zr/r0, zi/r0) so the model learns
                # the relative curve shape even if baseline resistance shifts.
                for f, zr, zi, zp in zip(TARGET_FREQS, zr_int, zi_int, zp_int):
                    lbl = f"{f:g}Hz"  # Formats 1.0 -> "1Hz", 0.12 -> "0.12Hz"
                    row[f"zreal_{lbl}"] = float(zr)
                    row[f"zimg_{lbl}"] = float(zi)
                    row[f"zphz_{lbl}"] = float(zp)
                    row[f"zreal_norm_{lbl}"] = float(zr / r0)
                    row[f"zimg_norm_{lbl}"] = float(zi / r0)

                all_rows.append(row)

    # Convert the list of sweep dictionaries into a single DataFrame and drop any NaNs
    final_df = pd.DataFrame(all_rows).dropna()

    # Create the output folder if it doesn't exist yet, then save the clean CSV
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    final_df.to_csv(output_csv, index=False)

    # Print a quick sanity-check summary
    print(f"\nTotal clean INR sweeps: {len(final_df)}")
    print(f"Batteries processed: {final_df['BATTERY_ID'].unique().tolist()}")
    print(f"SOC levels found: {sorted(final_df['SOC'].unique().tolist())}")
    print(f"SOH range: {final_df['SOH'].min():.2f}% to {final_df['SOH'].max():.2f}%")
    print(f"Saved -> {output_csv}")


if __name__ == "__main__":
    prepare_inr_dataset(
        input_folder="raw_data/mendeley_inr",
        output_csv="processed_data/inr_ready.csv",
    )