import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

CLEAN_OMNI_PATH = os.path.join(RESULTS_DIR, "clean_solar_wind_2014_2024.csv")
PRED_OUT_PATH = os.path.join(RESULTS_DIR, "anomaly_predictions.csv")


def run_eda(df):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    params = ["Vsw", "Np", "Tp", "B_mag", "Bz_gsm", "Dst"]
    summary = df[params].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    summary.to_csv(os.path.join(RESULTS_DIR, "eda_summary_stats.csv"))
    print("\n--- EDA Summary Statistics ---")
    print(summary[["mean", "50%", "std", "min", "max"]])

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.flat, params):
        ax.hist(df[col].dropna(), bins=60, color="#2b5c8f", edgecolor="black", alpha=0.8)
        ax.set_title(f"Distribution of {col}")
        ax.set_ylabel("Hourly Count")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "chart1_distributions.png"), dpi=200)
    plt.close()


def statistical_detection(df):
    window = 648  # 27-day solar rotation in hours
    core_cols = ["Vsw", "Np", "Tp", "B_mag", "Bz_gsm"]
    z_scores = pd.DataFrame(index=df.index)

    for col in core_cols:
        med = df[col].rolling(window, min_periods=168, center=True).median()
        mad = (df[col] - med).abs().rolling(window, min_periods=168, center=True).median()
        mad = mad.replace(0, np.nan).bfill().ffill()
        z_scores[f"z_{col}"] = 0.6745 * (df[col] - med) / mad

    df["stat_max_z"] = z_scores[["z_Vsw", "z_Np", "z_Tp", "z_B_mag"]].max(axis=1)
    df["stat_min_bz_z"] = z_scores["z_Bz_gsm"]

    df["stat_anomaly"] = (
        (z_scores["z_Vsw"] > 3.5)
        | (z_scores["z_Np"] > 3.5)
        | (z_scores["z_Tp"] > 3.5)
        | (z_scores["z_B_mag"] > 3.5)
        | (z_scores["z_Bz_gsm"] < -3.5)
    ).astype(int)
    return df


def ml_detection(df):
    ml_features = [
        "Vsw", "Np", "Tp", "B_mag", "Bz_gsm",
        "dV_dt", "dB_dt", "dNp_dt", "P_dyn"
    ]
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(df[ml_features])

    iso = IsolationForest(
        n_estimators=200,
        contamination=0.04,
        random_state=42,
        n_jobs=-1,
    )
    preds = iso.fit_predict(X_scaled)
    df["ml_anomaly"] = (preds == -1).astype(int)
    df["ml_anomaly_score"] = -iso.score_samples(X_scaled)
    return df


def compare_methods(df):
    stat_set = set(df.index[df["stat_anomaly"] == 1])
    ml_set = set(df.index[df["ml_anomaly"] == 1])
    both = stat_set & ml_set

    print("\n--- Statistical vs. ML Detection Comparison ---")
    print(f"Total hourly observations : {len(df)}")
    print(f"Statistical anomalies     : {len(stat_set)} ({len(stat_set)/len(df)*100:.2f}%)")
    print(f"Isolation Forest anomalies: {len(ml_set)} ({len(ml_set)/len(df)*100:.2f}%)")
    print(f"Overlap (Both detected)   : {len(both)} hrs")
    print(f"Jaccard Similarity        : {len(both)/len(stat_set | ml_set):.3f}")

    # Plot March 2015 Geomagnetic Storm case study
    sub = df.loc["2015-03-15":"2015-03-22"]
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)

    axes[0].plot(sub.index, sub["Vsw"], color="black", lw=1.2)
    axes[0].set_ylabel("Vsw (km/s)")
    axes[0].set_title("March 2015 Storm: Statistical (Blue) vs. Isolation Forest (Orange)")

    axes[1].plot(sub.index, sub["B_mag"], label="|B| (nT)", color="navy")
    axes[1].plot(sub.index, sub["Bz_gsm"], label="Bz GSM (nT)", color="crimson", alpha=0.8)
    axes[1].legend(loc="upper right")
    axes[1].set_ylabel("Magnetic Field (nT)")

    axes[2].plot(sub.index, sub["Np"], color="teal")
    axes[2].set_ylabel("Np (cm^-3)")

    axes[3].plot(sub.index, sub["Dst"], color="purple")
    axes[3].axhline(-50, color="gray", ls="--", label="Moderate Storm (-50 nT)")
    axes[3].set_ylabel("Dst (nT)")
    axes[3].legend(loc="lower right")

    for ax in axes:
        for t in sub.index[sub["ml_anomaly"] == 1]:
            ax.axvspan(t, t + pd.Timedelta(hours=1), color="orange", alpha=0.25)
        for t in sub.index[sub["stat_anomaly"] == 1]:
            ax.axvspan(t, t + pd.Timedelta(hours=1), color="blue", alpha=0.12)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "chart2_march_2015_storm.png"), dpi=200)
    plt.close()


if __name__ == "__main__":
    if not os.path.exists(CLEAN_OMNI_PATH):
        raise FileNotFoundError(f"Run clean_data.py first! Missing: {CLEAN_OMNI_PATH}")
    df = pd.read_csv(CLEAN_OMNI_PATH, index_col="timestamp", parse_dates=True)
    run_eda(df)
    df = statistical_detection(df)
    df = ml_detection(df)
    compare_methods(df)
    df.to_csv(PRED_OUT_PATH)
    print(f"Done! Saved {PRED_OUT_PATH}")