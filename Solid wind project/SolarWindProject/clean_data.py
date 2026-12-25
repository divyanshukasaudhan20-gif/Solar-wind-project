import os
import re
import glob
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

# Anchor all paths directly to the SolarWindProject folder where clean_data.py lives
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "raw_data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

CLEAN_OMNI_OUT = os.path.join(RESULTS_DIR, "clean_solar_wind_2014_2024.csv")
CLEAN_ICME_OUT = os.path.join(RESULTS_DIR, "icme_catalog_2014_2024.csv")


def find_raw_files():
    if not os.path.exists(RAW_DIR):
        raise FileNotFoundError(f"Folder not found: {RAW_DIR}")

    files = os.listdir(RAW_DIR)
    print(f"Files found inside raw_data/: {files}")

    omni_file = None
    icme_file = None

    for fname in files:
        lower = fname.lower()
        full_path = os.path.join(RAW_DIR, fname)
        if lower.endswith((".html", ".htm")) or "icme" in lower or "richardson" in lower:
            icme_file = full_path
        elif lower.endswith((".txt", ".lst", ".csv")) and "fmt" not in lower:
            omni_file = full_path

    if not omni_file:
        raise FileNotFoundError(f"Could not find OMNI data file in {RAW_DIR}. Found: {files}")
    if not icme_file:
        raise FileNotFoundError(f"Could not find ICME HTML file in {RAW_DIR}. Found: {files}")

    return omni_file, icme_file


def process_omni_data(raw_omni_path):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"Reading OMNI data from: {raw_omni_path}")

    with open(raw_omni_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    start_idx = 0
    for i, line in enumerate(lines):
        if re.match(r"^\s*2014\s+1\s+0", line):
            start_idx = i
            break

    col_names = ["YEAR", "DOY", "Hour", "B_mag", "Bz_gsm", "Tp", "Np", "Vsw", "Dst"]
    df = pd.read_csv(
        raw_omni_path,
        skiprows=start_idx,
        sep=r"\s+",
        names=col_names,
        engine="python",
    )

    df["timestamp"] = (
        pd.to_datetime(df["YEAR"].astype(str), format="%Y")
        + pd.to_timedelta(df["DOY"] - 1, unit="D")
        + pd.to_timedelta(df["Hour"], unit="h")
    )
    df = df.set_index("timestamp").sort_index()

    # Replace OMNI missing-data fill values with NaN
    df.loc[df["B_mag"] >= 999.0, "B_mag"] = np.nan
    df.loc[df["Bz_gsm"].abs() >= 999.0, "Bz_gsm"] = np.nan
    df.loc[df["Tp"] >= 9999990.0, "Tp"] = np.nan
    df.loc[df["Np"] >= 999.0, "Np"] = np.nan
    df.loc[df["Vsw"] >= 9990.0, "Vsw"] = np.nan
    df.loc[df["Dst"].abs() >= 99990, "Dst"] = np.nan

    features = ["B_mag", "Bz_gsm", "Tp", "Np", "Vsw", "Dst"]
    df[features] = df[features].interpolate(method="time", limit=6)
    df = df.dropna(subset=["B_mag", "Bz_gsm", "Tp", "Np", "Vsw"]).copy()

    # Derived physical features
    df["dV_dt"] = df["Vsw"].diff().fillna(0)
    df["dB_dt"] = df["B_mag"].diff().fillna(0)
    df["dNp_dt"] = df["Np"].diff().fillna(0)
    df["P_dyn"] = 1.6726e-6 * df["Np"] * (df["Vsw"] ** 2)

    df.to_csv(CLEAN_OMNI_OUT)
    print(f"Done! Saved {CLEAN_OMNI_OUT} ({len(df)} hourly records)")


def parse_icme_catalog(raw_icme_path):
    print(f"Reading ICME catalog from: {raw_icme_path}")
    with open(raw_icme_path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "lxml")

    records = []
    for tr in soup.find_all("tr"):
        tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if len(tds) >= 16 and re.match(r"^\d{4}/\d{2}/\d{2}", tds[0]):
            dist_str = re.sub(r"\(.*?\)", "", tds[0]).strip()
            start_str = re.sub(r"\(.*?\)", "", tds[1]).strip()
            end_str = re.sub(r"\(.*?\)", "", tds[2]).strip()

            dist_dt = pd.to_datetime(dist_str, format="%Y/%m/%d %H%M", errors="coerce")
            start_dt = pd.to_datetime(start_str, format="%Y/%m/%d %H%M", errors="coerce")
            end_dt = pd.to_datetime(end_str, format="%Y/%m/%d %H%M", errors="coerce")

            if pd.notna(start_dt) and pd.notna(end_dt) and 2014 <= start_dt.year <= 2024:
                records.append({
                    "disturbance_time": dist_dt,
                    "icme_start": start_dt,
                    "icme_end": end_dt,
                    "V_ICME": pd.to_numeric(tds[11], errors="coerce"),
                    "V_max": pd.to_numeric(tds[12], errors="coerce"),
                    "B_mean": pd.to_numeric(tds[13], errors="coerce"),
                    "MC_flag": tds[14],
                    "Catalog_Dst": pd.to_numeric(tds[15], errors="coerce"),
                })

    icme_df = pd.DataFrame(records)
    icme_df.to_csv(CLEAN_ICME_OUT, index=False)
    print(f"Done! Saved {CLEAN_ICME_OUT} ({len(icme_df)} ICME events)")


if __name__ == "__main__":
    omni_path, icme_path = find_raw_files()
    process_omni_data(omni_path)
    parse_icme_catalog(icme_path)