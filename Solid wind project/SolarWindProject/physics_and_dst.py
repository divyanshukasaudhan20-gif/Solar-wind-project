
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

PRED_PATH = os.path.join(RESULTS_DIR, "anomaly_predictions.csv")
ICME_PATH = os.path.join(RESULTS_DIR, "icme_catalog_2014_2024.csv")
CATALOG_OUT = os.path.join(RESULTS_DIR, "final_anomalous_intervals.csv")


def classify_storm(min_dst):
    if min_dst <= -200:
        return "Severe Storm (<= -200 nT)"
    elif min_dst <= -100:
        return "Intense Storm (-200 to -100 nT)"
    elif min_dst <= -50:
        return "Moderate Storm (-100 to -50 nT)"
    elif min_dst <= -30:
        return "Weak Storm (-50 to -30 nT)"
    return "Non-Geoeffective (> -30 nT)"


def classify_physical_driver(seg, matched_icme):
    """
    Rule-based physical classification.
    ICME catalogue matches take priority over heuristic classifications.
    """

    if matched_icme:
        return "ICME (Catalog Confirmed)"

    max_v = seg["Vsw"].max()
    max_b = seg["B_mag"].max()
    max_np = seg["Np"].max()
    max_dv = seg["dV_dt"].max()
    mean_tp = seg["Tp"].mean()

    t_exp = (0.031 * seg["Vsw"].mean() - 5.1) ** 2 * 1e3

    if max_dv > 60 and seg["dB_dt"].max() > 4:
        return "Interplanetary Shock"

    elif max_b > 12 and mean_tp < 0.6 * t_exp:
        return "ICME / Magnetic Cloud (Unlisted)"

    elif max_np > 15 and max_b > 10 and max_dv > 20:
        return "Stream Interaction Region (SIR / CIR)"

    elif max_v > 550 and max_np < 8:
        return "High-Speed Stream (HSS)"

    return "Unclassified Solar Wind Transient"


def calculate_icme_event_coverage(df, icme_df):
    """
    Calculate the fraction of catalogue ICMEs that overlap
    with at least one combined statistical/ML anomaly.

    Only catalogue events overlapping the available dataset
    period are included in the denominator.
    """

    data_start = df.index.min()
    data_end = df.index.max()

    valid_icmes = icme_df[
        (icme_df["icme_end"] >= data_start) &
        (icme_df["icme_start"] <= data_end)
    ].copy()

    detected_icmes = 0

    for _, row in valid_icmes.iterrows():

        event_start = row["icme_start"]
        event_end = row["icme_end"]

        # Allow a 12-hour tolerance around catalogue event boundaries.
        search_start = event_start - pd.Timedelta(hours=12)
        search_end = event_end + pd.Timedelta(hours=12)

        sub = df.loc[search_start:search_end]

        if len(sub) > 0 and sub["combined_anom"].sum() > 0:
            detected_icmes += 1

    total_icmes = len(valid_icmes)

    coverage = (
        detected_icmes / total_icmes * 100
        if total_icmes > 0
        else 0.0
    )

    return detected_icmes, total_icmes, coverage


def build_interval_catalogue():

    if not os.path.exists(PRED_PATH):
        raise FileNotFoundError(
            f"Run detect_anomalies.py first! Missing: {PRED_PATH}"
        )

    if not os.path.exists(ICME_PATH):
        raise FileNotFoundError(
            f"Run clean_data.py first! Missing: {ICME_PATH}"
        )

    df = pd.read_csv(
        PRED_PATH,
        index_col="timestamp",
        parse_dates=True
    )

    icme_df = pd.read_csv(
        ICME_PATH,
        parse_dates=["disturbance_time", "icme_start", "icme_end"]
    )

    # Combined anomaly: statistical OR machine-learning detection.
    df["combined_anom"] = (
        (df["stat_anomaly"] == 1) |
        (df["ml_anomaly"] == 1)
    ).astype(int)

    anom_times = df.index[df["combined_anom"] == 1]

    # --------------------------------------------------
    # 1. Group nearby anomalous timestamps into intervals
    # --------------------------------------------------

    intervals = []

    if len(anom_times) > 0:

        start = anom_times[0]
        prev = anom_times[0]

        for t in anom_times[1:]:

            # Merge anomalies separated by at most 3 hours.
            if (t - prev) <= pd.Timedelta(hours=3):
                prev = t

            else:
                intervals.append((start, prev))
                start = t
                prev = t

        intervals.append((start, prev))

    # --------------------------------------------------
    # 2. Physical classification and geoeffectiveness
    # --------------------------------------------------

    rows = []

    for idx, (s, e) in enumerate(intervals, 1):

        duration_hrs = (
            int((e - s).total_seconds() / 3600) + 1
        )

        # Ignore intervals shorter than 2 hours.
        if duration_hrs < 2:
            continue

        seg = df.loc[s:e]

        # Check Dst response during the interval and
        # the following 24 hours.
        dst_window = df.loc[
            s:e + pd.Timedelta(hours=24)
        ]

        min_dst = dst_window["Dst"].min()

        # Match interval against ICME catalogue with
        # a 12-hour tolerance around interval boundaries.
        overlap = icme_df[
            (icme_df["icme_start"] <= e + pd.Timedelta(hours=12)) &
            (icme_df["icme_end"] >= s - pd.Timedelta(hours=12))
        ]

        matched_icme = len(overlap) > 0

        rows.append({

            "event_id": idx,

            "start_time": s,
            "end_time": e,

            "duration_hrs": duration_hrs,

            "stat_hours": int(seg["stat_anomaly"].sum()),
            "ml_hours": int(seg["ml_anomaly"].sum()),

            "max_Vsw_kms": round(seg["Vsw"].max(), 1),
            "max_Np_cm3": round(seg["Np"].max(), 1),
            "max_Tp_K": round(seg["Tp"].max(), 0),

            "max_B_nT": round(seg["B_mag"].max(), 1),
            "min_Bz_nT": round(seg["Bz_gsm"].min(), 1),

            "min_Dst_nT": round(min_dst, 0),

            "geoeffective": min_dst <= -50,

            "storm_category": classify_storm(min_dst),

            "physical_classification": classify_physical_driver(
                seg,
                matched_icme
            )
        })

    # --------------------------------------------------
    # 3. Save final interval catalogue
    # --------------------------------------------------

    cat_df = pd.DataFrame(rows)

    cat_df.to_csv(CATALOG_OUT, index=False)

    # --------------------------------------------------
    # 4. Calculate ICME event coverage
    # --------------------------------------------------

    detected_icmes, total_icmes, coverage = (
        calculate_icme_event_coverage(df, icme_df)
    )

    # --------------------------------------------------
    # 5. Print final project results
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("             FINAL PROJECT RESULTS")
    print("=" * 55)

    print(
        f"\nTotal anomalous intervals (>=2 hrs): {len(cat_df)}"
    )

    if len(cat_df) > 0:

        print(
            f"Geoeffective intervals (Dst <= -50 nT): "
            f"{cat_df['geoeffective'].sum()}"
        )

        print("\nBreakdown by Physical Origin:")

        print(
            cat_df["physical_classification"].value_counts()
        )

    else:
        print("No anomalous intervals found.")

    print("\nICME Catalogue Evaluation:")

    print(
        f"ICME events within dataset coverage: {total_icmes}"
    )

    print(
        f"ICME events overlapping detected anomalies: "
        f"{detected_icmes}/{total_icmes}"
    )

    print(
        f"Richardson-Cane ICME event coverage "
        f"(combined statistical + ML): {coverage:.1f}%"
    )

    # --------------------------------------------------
    # 6. Geoeffectiveness visualization
    # --------------------------------------------------

    if len(cat_df) > 0:

        plt.figure(figsize=(9, 6))

        colors = cat_df["geoeffective"].map({
            True: "crimson",
            False: "steelblue"
        })

        plt.scatter(
            cat_df["min_Bz_nT"],
            cat_df["min_Dst_nT"],
            c=colors,
            alpha=0.75,
            edgecolors="k"
        )

        plt.axhline(
            -50,
            color="gray",
            ls="--",
            label="Moderate Storm Threshold (Dst = -50 nT)"
        )

        plt.axvline(
            -10,
            color="orange",
            ls=":",
            label="Strong Southward IMF (Bz = -10 nT)"
        )

        plt.xlabel("Minimum Bz GSM during Event (nT)")
        plt.ylabel("Minimum Dst Index within +24h (nT)")

        plt.title(
            "Geoeffectiveness of Detected Solar Wind Anomalies (2014-2024)"
        )

        plt.legend()
        plt.tight_layout()

        plt.savefig(
            os.path.join(
                RESULTS_DIR,
                "chart3_geoeffectiveness.png"
            ),
            dpi=200
        )

        plt.close()

    print("\nSaved:", CATALOG_OUT)
    print("Done!")
    print("=" * 55)


if __name__ == "__main__":
    build_interval_catalogue()
