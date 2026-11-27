import numpy as np
import pandas as pd

UNKNOWN_CODES = {
    "admission_type_id": ["5", "6", "8"],
    "admission_source_id": ["9", "15", "17", "20", "21"],
    "discharge_disposition_id": ["18", "25", "26"],
}
# value the notebook collapsed unknowns into: CONFIRM with Cell 1 output
UNKNOWN_FILL = {
    "admission_type_id": 6,
    "admission_source_id": 9,
    "discharge_disposition_id": 18,
}
ID_COLS = list(UNKNOWN_CODES)
FILL_MISSING = ["payer_code", "medical_specialty", "race", "diag_1", "diag_2", "diag_3"]
MED_COLS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
            "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
            "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "insulin",
            "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
            "metformin-rosiglitazone", "metformin-pioglitazone"]
DROP_AFTER = (["age", "diag_1", "diag_2", "diag_3"]
              + [c for c in MED_COLS if c not in ["insulin", "metformin"]])


def icd9_group(code):
    if code == "Missing":
        return "Missing"
    c = str(code)
    if c.startswith(("V", "E")):
        return "Supplementary"
    try:
        v = float(c)
    except ValueError:
        return "Other"
    if 250 <= v < 251: return "Diabetes"
    if 390 <= v <= 459 or v == 785: return "Circulatory"
    if 460 <= v <= 519 or v == 786: return "Respiratory"
    if 520 <= v <= 579 or v == 787: return "Digestive"
    if 580 <= v <= 629 or v == 788: return "Genitourinary"
    if 710 <= v <= 739: return "Musculoskeletal"
    if 800 <= v <= 999: return "Injury"
    if 140 <= v <= 239: return "Neoplasms"
    return "Other"


def build_features(raw: pd.DataFrame, feature_columns: list) -> pd.DataFrame:
    """Raw patient rows in, model-ready features out."""
    df = raw.copy()
    df = df.replace("?", np.nan)

    # --- cleaning ---
    for c in ID_COLS:
        s = df[c].astype(str).str.replace(r"\.0$", "", regex=True)
        is_unknown = s.isin(UNKNOWN_CODES[c] + ["nan"])
        s = s.where(~is_unknown, str(UNKNOWN_FILL[c]))
        df[c] = s
    for c in FILL_MISSING:
        df[c] = df[c].fillna("Missing")

    # --- features ---
    bounds = df["age"].str.extract(r"\[(\d+)-(\d+)\)").astype(float)
    df["age_mid"] = (bounds[0] + bounds[1]) / 2
    for c in ["diag_1", "diag_2", "diag_3"]:
        df[c + "_group"] = df[c].map(icd9_group)
    df["total_prior_visits"] = (df["number_outpatient"] + df["number_emergency"]
                                + df["number_inpatient"])
    df["n_meds_active"] = (df[MED_COLS] != "No").sum(axis=1)
    df["n_meds_changed"] = df[MED_COLS].isin(["Up", "Down"]).sum(axis=1)
    df["a1c_tested"] = (df["A1Cresult"] != "None").astype(int)
    df["meds_per_day"] = df["num_medications"] / df["time_in_hospital"]
    df["labs_per_day"] = df["num_lab_procedures"] / df["time_in_hospital"]

    df = df.drop(columns=DROP_AFTER)
    return df[feature_columns]