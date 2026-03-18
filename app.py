# app.py
import io
import re
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Foreclosure Lead Finder",
    page_icon="🏠",
    layout="wide",
)

TODAY = pd.Timestamp.today().normalize()


# -----------------------------
# Helpers
# -----------------------------
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def find_col(df: pd.DataFrame, candidates):
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


def money_to_float(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(dtype="float64")
    s = series.astype(str).str.replace(r"[\$,]", "", regex=True).str.strip()
    s = s.replace(
        {
            "nan": np.nan,
            "None": np.nan,
            "": np.nan,
            "N/A": np.nan,
            "NULL": np.nan,
        }
    )
    return pd.to_numeric(s, errors="coerce")


def percent_to_float(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(dtype="float64")
    s = series.astype(str).str.replace("%", "", regex=False).str.strip()
    s = s.replace({"nan": np.nan, "None": np.nan, "": np.nan})
    vals = pd.to_numeric(s, errors="coerce")
    # If values look like basis points or percent x100 (e.g. 840 for 8.40)
    vals = np.where(vals > 100, vals / 100.0, vals)
    return pd.Series(vals, index=series.index)


def yes_no_to_bool(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(dtype="boolean")
    s = series.astype(str).str.strip().str.lower()
    mapping = {
        "yes": True,
        "y": True,
        "true": True,
        "1": True,
        "no": False,
        "n": False,
        "false": False,
        "0": False,
        "nan": pd.NA,
        "none": pd.NA,
        "": pd.NA,
    }
    return s.map(mapping).astype("boolean")


def parse_mixed_date(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(dtype="datetime64[ns]")
    s = series.copy()

    # First pass: ordinary parsing
    dt = pd.to_datetime(s, errors="coerce", infer_datetime_format=True)

    # Second pass: Excel serial dates for cells that failed but are numeric-ish
    mask = dt.isna()
    s2 = pd.to_numeric(s[mask], errors="coerce")

    # Excel serial date origin
    dt2 = pd.to_datetime(s2, unit="D", origin="1899-12-30", errors="coerce")
    dt.loc[mask] = dt2
    return dt


def clean_phone(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(dtype="object")
    s = series.astype(str).str.replace(r"\D", "", regex=True)
    s = s.replace({"": np.nan, "nan": np.nan})
    return s


def safe_str(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(dtype="object")
    s = series.astype("string").str.strip()
    s = s.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    return s


def contains_any_case_insensitive(series: pd.Series, values):
    if series is None or len(values) == 0:
        return pd.Series(True, index=range(0))
    pattern = "|".join(re.escape(v) for v in values if v)
    return series.astype(str).str.contains(pattern, case=False, na=False)


def make_download(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# -----------------------------
# Canonicalization / feature engineering
# -----------------------------
def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df).copy()

    colmap = {
        "ris_input_date": find_col(df, ["RIS Input Date"]),
        "case_number": find_col(df, ["Case Number"]),
        "pin": find_col(df, ["Property Identification Number"]),
        "foreclosure_status": find_col(df, ["Foreclosure Status"]),
        "recording_date": find_col(df, ["Foreclosure Recording Date"]),
        "county": find_col(df, ["County"]),
        "property_type": find_col(df, ["Property Type"]),
        "date_of_sale": find_col(df, ["Date of Sale"]),
        "time_of_sale": find_col(df, ["Time of Sale"]),
        "plaintiff": find_col(df, ["Plaintiff"]),
        "law_firm": find_col(df, ["Plaintiff Law Firm"]),
        "bankruptcy_filed": find_col(df, ["Bankruptcy Filed"]),
        "def_first_1": find_col(df, ["Defendant First Name 1"]),
        "def_last_1": find_col(df, ["Defendant Last Name 1"]),
        "def_first_2": find_col(df, ["Defendant First Name 2"]),
        "def_last_2": find_col(df, ["Defendant Last Name 2"]),
        "def_address": find_col(df, ["Defendant Address"]),
        "def_city": find_col(df, ["Defendant City"]),
        "def_state": find_col(df, ["Defendant State"]),
        "def_zip": find_col(df, ["Defendant Zip Code"]),
        "def_phone": find_col(df, ["Defendant Telephone"]),
        "dnc": find_col(df, ["Do Not Call"]),
        "judgment_amount": find_col(df, ["Judgment Amount"]),
        "orig_mortgage_amount": find_col(df, ["Original Mortgage Amount"]),
        "orig_mortgage_date": find_col(df, ["Original Mortgage Date"]),
        "mortgage_type": find_col(df, ["Mortgage Type"]),
        "term_mortgage": find_col(df, ["Term of Mortgage"]),
        "interest_rate": find_col(df, ["Interest Rate"]),
        "sold_amount": find_col(df, ["Sold Amount"]),
        "sold_to": find_col(df, ["Sold To"]),
        "sale_results": find_col(df, ["Sale Results"]),
        "avg_income": find_col(df, ["Census Average Income"]),
        "zip_short": find_col(df, ["Zip Code Short"]),
        "latitude": find_col(df, ["Latitude"]),
        "longitude": find_col(df, ["Longitude"]),
        "opening_bid": find_col(df, ["Opening Bid"]),
        "mls": find_col(df, ["Multiple Listing Service"]),
        "ltv": find_col(df, ["Loan To Value"]),
        "purchase_price": find_col(df, ["Real Estate Purchase Price"]),
        "tax_bill_address": find_col(df, ["Tax Bill Address"]),
        "tax_bill_city": find_col(df, ["Tax Bill City"]),
        "tax_bill_state": find_col(df, ["Tax Bill State"]),
        "tax_bill_zip": find_col(df, ["Tax Bill Zip Code"]),
        "community": find_col(df, ["Community"]),
        "neighborhood": find_col(df, ["Neighborhood"]),
        "non_owner_occupy": find_col(df, ["Non Owner Occupy"]),
    }

    # Standardized columns
    out = df.copy()
    out["_sale_date"] = parse_mixed_date(df[colmap["date_of_sale"]]) if colmap["date_of_sale"] else pd.NaT
    out["_ris_input_date"] = parse_mixed_date(df[colmap["ris_input_date"]]) if colmap["ris_input_date"] else pd.NaT
    out["_recording_date"] = parse_mixed_date(df[colmap["recording_date"]]) if colmap["recording_date"] else pd.NaT
    out["_orig_mortgage_date"] = parse_mixed_date(df[colmap["orig_mortgage_date"]]) if colmap["orig_mortgage_date"] else pd.NaT

    out["_judgment_amount"] = money_to_float(df[colmap["judgment_amount"]]) if colmap["judgment_amount"] else np.nan
    out["_sold_amount"] = money_to_float(df[colmap["sold_amount"]]) if colmap["sold_amount"] else np.nan
    out["_opening_bid"] = money_to_float(df[colmap["opening_bid"]]) if colmap["opening_bid"] else np.nan
    out["_orig_mortgage_amount"] = money_to_float(df[colmap["orig_mortgage_amount"]]) if colmap["orig_mortgage_amount"] else np.nan
    out["_purchase_price"] = money_to_float(df[colmap["purchase_price"]]) if colmap["purchase_price"] else np.nan
    out["_avg_income"] = money_to_float(df[colmap["avg_income"]]) if colmap["avg_income"] else np.nan

    out["_ltv"] = percent_to_float(df[colmap["ltv"]]) if colmap["ltv"] else np.nan
    out["_interest_rate"] = percent_to_float(df[colmap["interest_rate"]]) if colmap["interest_rate"] else np.nan

    out["_non_owner_occupy"] = (
        yes_no_to_bool(df[colmap["non_owner_occupy"]]) if colmap["non_owner_occupy"] else pd.Series(pd.NA, index=df.index, dtype="boolean")
    )
    out["_dnc"] = yes_no_to_bool(df[colmap["dnc"]]) if colmap["dnc"] else pd.Series(pd.NA, index=df.index, dtype="boolean")

    out["_sale_results"] = safe_str(df[colmap["sale_results"]]) if colmap["sale_results"] else pd.NA
    out["_property_type"] = safe_str(df[colmap["property_type"]]) if colmap["property_type"] else pd.NA
    out["_foreclosure_status"] = safe_str(df[colmap["foreclosure_status"]]) if colmap["foreclosure_status"] else pd.NA
    out["_bankruptcy_filed"] = safe_str(df[colmap["bankruptcy_filed"]]) if colmap["bankruptcy_filed"] else pd.NA
    out["_def_phone"] = clean_phone(df[colmap["def_phone"]]) if colmap["def_phone"] else pd.NA
    out["_zip_short"] = safe_str(df[colmap["zip_short"]]) if colmap["zip_short"] else pd.NA
    out["_community"] = safe_str(df[colmap["community"]]) if colmap["community"] else pd.NA
    out["_neighborhood"] = safe_str(df[colmap["neighborhood"]]) if colmap["neighborhood"] else pd.NA
    out["_law_firm"] = safe_str(df[colmap["law_firm"]]) if colmap["law_firm"] else pd.NA
    out["_tax_bill_address"] = safe_str(df[colmap["tax_bill_address"]]) if colmap["tax_bill_address"] else pd.NA
    out["_def_address"] = safe_str(df[colmap["def_address"]]) if colmap["def_address"] else pd.NA
    out["_mls"] = safe_str(df[colmap["mls"]]) if colmap["mls"] else pd.NA

    # Derived
    out["_surplus"] = out["_sold_amount"] - out["_judgment_amount"]
    out["_days_to_sale"] = (out["_sale_date"] - TODAY).dt.days
    out["_days_since_ris"] = (TODAY - out["_ris_input_date"]).dt.days
    out["_has_phone"] = out["_def_phone"].notna()
    out["_has_bankruptcy"] = out["_bankruptcy_filed"].notna()
    out["_owner_occupied_guess"] = np.where(out["_non_owner_occupy"].isna(), pd.NA, ~out["_non_owner_occupy"])
    out["_tax_mail_mismatch"] = (
        out["_tax_bill_address"].notna() & out["_def_address"].notna() &
        (out["_tax_bill_address"].str.upper() != out["_def_address"].str.upper())
    )
    out["_is_residential"] = out["_property_type"].astype(str).str.contains(
        "SINGLE|CONDO|TOWN|2 FLAT|3 FLAT|4 FLAT|MULTI|RESIDENCE|APARTMENT",
        case=False,
        na=False,
    )
    out["_is_multifamily_or_investor"] = out["_property_type"].astype(str).str.contains(
        "2 FLAT|3 FLAT|4 FLAT|MULTI|APARTMENT",
        case=False,
        na=False,
    )

    # Value estimate fallback
    out["_estimated_value"] = out["_purchase_price"].copy()

    # If LTV and original mortgage exist, infer rough value
    infer_mask = out["_estimated_value"].isna() & out["_orig_mortgage_amount"].notna() & out["_ltv"].notna() & (out["_ltv"] > 0)
    out.loc[infer_mask, "_estimated_value"] = out.loc[infer_mask, "_orig_mortgage_amount"] / (out.loc[infer_mask, "_ltv"] / 100.0)

    # Equity proxies
    out["_equity_proxy_vs_judgment"] = out["_estimated_value"] - out["_judgment_amount"]
    out["_equity_proxy_vs_opening"] = out["_estimated_value"] - out["_opening_bid"]

    # Basic score
    score = pd.Series(0, index=out.index, dtype="int64")
    score += np.where(out["_surplus"].fillna(-1) >= 30000, 4, 0)
    score += np.where(out["_equity_proxy_vs_judgment"].fillna(-1) >= 50000, 4, 0)
    score += np.where(out["_equity_proxy_vs_opening"].fillna(-1) >= 50000, 3, 0)
    score += np.where(out["_ltv"].fillna(999) <= 80, 3, 0)
    score += np.where(out["_ltv"].fillna(999) <= 90, 1, 0)
    score += np.where(out["_owner_occupied_guess"].fillna(False), 2, 0)
    score += np.where(out["_has_phone"], 2, 0)
    score += np.where(out["_days_to_sale"].between(0, 60, inclusive="both"), 2, 0)
    score += np.where(out["_days_since_ris"].between(0, 45, inclusive="both"), 2, 0)
    score += np.where(out["_is_residential"], 1, 0)
    score += np.where(~out["_has_bankruptcy"], 1, 0)
    out["_lead_score"] = score

    return out


# -----------------------------
# Strategy filters
# -----------------------------
def strategy_overage(df, min_surplus=20000, exclude_bankruptcy=True, residential_only=True):
    mask = pd.Series(True, index=df.index)
    mask &= df["_sold_amount"].notna()
    mask &= df["_judgment_amount"].notna()
    mask &= df["_surplus"].notna()
    mask &= df["_surplus"] >= min_surplus

    # sold / confirmed sale heuristics
    if "_sale_results" in df.columns:
        sale_res = df["_sale_results"].astype(str).str.upper()
        sold_like = (
            sale_res.str.contains("SOLD|3RD PARTY|THIRD PARTY|REO|CONFIRMED|SUCCESS", na=False)
            & ~sale_res.str.contains("CANCEL|WITHDRAW|VACATED|POSTPON", na=False)
        )
        mask &= sold_like | df["_sold_amount"].notna()

    if exclude_bankruptcy:
        mask &= ~df["_has_bankruptcy"]

    if residential_only:
        mask &= df["_is_residential"]

    return df[mask].copy()


def strategy_pre_foreclosure_wholesale(
    df,
    min_days=0,
    max_days=90,
    max_ltv=90,
    min_equity=25000,
    owner_occupied_only=False,
    residential_only=True,
    exclude_bankruptcy=True,
):
    mask = pd.Series(True, index=df.index)
    mask &= df["_sale_date"].notna()
    mask &= df["_days_to_sale"].between(min_days, max_days, inclusive="both")
    mask &= ~df["_sale_results"].astype(str).str.contains("REO|SOLD|THIRD PARTY|3RD PARTY", case=False, na=False)
    mask &= df["_opening_bid"].notna() | df["_judgment_amount"].notna()

    if max_ltv is not None:
        mask &= df["_ltv"].fillna(999) <= max_ltv

    if min_equity is not None:
        eq = df["_equity_proxy_vs_judgment"].fillna(df["_equity_proxy_vs_opening"])
        mask &= eq.fillna(-1) >= min_equity

    if owner_occupied_only:
        mask &= df["_owner_occupied_guess"].fillna(False)

    if residential_only:
        mask &= df["_is_residential"]

    if exclude_bankruptcy:
        mask &= ~df["_has_bankruptcy"]

    return df[mask].copy()


def strategy_subject_to(
    df,
    min_days=45,
    max_ltv=85,
    max_interest_rate=4.5,
    min_equity=30000,
    owner_occupied_preferred=False,
):
    mask = pd.Series(True, index=df.index)
    mask &= df["_sale_date"].notna()
    mask &= df["_days_to_sale"] >= min_days
    mask &= df["_ltv"].fillna(999) <= max_ltv
    mask &= df["_interest_rate"].fillna(999) <= max_interest_rate
    mask &= df["_is_residential"]

    eq = df["_equity_proxy_vs_judgment"].fillna(df["_equity_proxy_vs_opening"])
    mask &= eq.fillna(-1) >= min_equity

    mask &= ~df["_has_bankruptcy"]

    if owner_occupied_preferred:
        mask &= df["_owner_occupied_guess"].fillna(False)

    return df[mask].copy()


def strategy_novation(
    df,
    max_ltv=80,
    min_days=0,
    max_days=60,
    min_equity=40000,
    owner_occupied_only=True,
):
    mask = pd.Series(True, index=df.index)
    mask &= df["_sale_date"].notna()
    mask &= df["_days_to_sale"].between(min_days, max_days, inclusive="both")
    mask &= df["_ltv"].fillna(999) <= max_ltv
    mask &= df["_is_residential"]

    eq = df["_equity_proxy_vs_judgment"].fillna(df["_equity_proxy_vs_opening"])
    mask &= eq.fillna(-1) >= min_equity

    if owner_occupied_only:
        mask &= df["_owner_occupied_guess"].fillna(False)

    mask &= ~df["_has_bankruptcy"]
    return df[mask].copy()


def strategy_loan_reinstatement(
    df,
    max_days_since_ris=45,
    max_judgment=50000,
    min_orig_mortgage=200000,
    min_equity=25000,
):
    mask = pd.Series(True, index=df.index)
    mask &= df["_days_since_ris"].between(0, max_days_since_ris, inclusive="both")
    mask &= df["_judgment_amount"].fillna(np.inf) <= max_judgment
    mask &= df["_orig_mortgage_amount"].fillna(-1) >= min_orig_mortgage

    eq = df["_equity_proxy_vs_judgment"].fillna(df["_equity_proxy_vs_opening"])
    mask &= eq.fillna(-1) >= min_equity

    mask &= df["_is_residential"]
    return df[mask].copy()


def strategy_investor_non_owner_occupied(
    df,
    min_equity=30000,
    min_days=0,
    max_days=120,
):
    mask = pd.Series(True, index=df.index)
    mask &= df["_non_owner_occupy"].fillna(False) | df["_tax_mail_mismatch"].fillna(False)
    mask &= df["_sale_date"].notna()
    mask &= df["_days_to_sale"].between(min_days, max_days, inclusive="both")
    eq = df["_equity_proxy_vs_judgment"].fillna(df["_equity_proxy_vs_opening"])
    mask &= eq.fillna(-1) >= min_equity
    return df[mask].copy()


STRATEGIES = {
    "Custom / no preset": None,
    "Overage / surplus recovery": strategy_overage,
    "Pre-foreclosure wholesale": strategy_pre_foreclosure_wholesale,
    "Subject-To / mortgage takeover": strategy_subject_to,
    "Novation candidates": strategy_novation,
    "Loan reinstatement + equity split": strategy_loan_reinstatement,
    "Non-owner occupied / investor distress": strategy_investor_non_owner_occupied,
}


# -----------------------------
# UI
# -----------------------------
st.title("🏠 Foreclosure Lead Finder")
st.caption("Upload a foreclosure CSV, apply strategy presets, refine with filters, score leads, and export the result.")

with st.expander("What this app does", expanded=False):
    st.markdown(
        """
- Cleans messy foreclosure CSV fields
- Standardizes dates, money, percentages, phone numbers
- Creates derived columns such as:
  - surplus
  - days to sale
  - days since intake
  - equity proxies
  - owner-occupancy guess
  - lead score
- Offers strategy presets:
  - Overage / surplus recovery
  - Pre-foreclosure wholesale
  - Subject-To
  - Novation
  - Loan reinstatement
  - Non-owner occupied investor distress
- Lets you export the filtered leads
        """
    )

uploaded = st.file_uploader("Upload foreclosure CSV", type=["csv"])

if not uploaded:
    st.info("Upload a CSV to begin.")
    st.stop()

try:
    raw_df = pd.read_csv(uploaded)
except Exception:
    uploaded.seek(0)
    raw_df = pd.read_csv(uploaded, encoding="latin-1")

df = prepare_dataframe(raw_df)

with st.sidebar:
    st.header("Preset strategy")
    strategy_name = st.selectbox("Choose a lead strategy", list(STRATEGIES.keys()))

    st.header("Global filters")

    property_types = sorted([x for x in df["_property_type"].dropna().unique().tolist() if str(x) != "<NA>"])
    selected_property_types = st.multiselect("Property type", property_types, default=[])

    zip_codes = sorted([str(x) for x in df["_zip_short"].dropna().unique().tolist()])
    selected_zips = st.multiselect("ZIP code", zip_codes, default=[])

    neighborhoods = sorted([x for x in df["_neighborhood"].dropna().unique().tolist() if str(x) != "<NA>"])
    selected_neighborhoods = st.multiselect("Neighborhood", neighborhoods, default=[])

    law_firms = sorted([x for x in df["_law_firm"].dropna().unique().tolist() if str(x) != "<NA>"])
    selected_law_firms = st.multiselect("Plaintiff law firm", law_firms, default=[])

    residential_only_global = st.checkbox("Residential only", value=False)
    owner_occupied_only_global = st.checkbox("Owner-occupied only", value=False)
    exclude_dnc = st.checkbox("Exclude Do Not Call", value=True)
    require_phone = st.checkbox("Require phone number", value=False)
    exclude_bankruptcy_global = st.checkbox("Exclude bankruptcy", value=False)

    st.header("Numeric filters")
    days_to_sale_range = st.slider("Days to sale", min_value=-365, max_value=730, value=(-30, 120), step=1)
    surplus_min = st.number_input("Minimum surplus", min_value=0.0, value=0.0, step=5000.0)
    equity_min = st.number_input("Minimum equity proxy", min_value=0.0, value=0.0, step=5000.0)
    judgment_max = st.number_input("Maximum judgment amount", min_value=0.0, value=1_000_000.0, step=10000.0)
    ltv_max = st.number_input("Maximum LTV", min_value=0.0, value=999.0, step=1.0)
    interest_max = st.number_input("Maximum interest rate", min_value=0.0, value=99.0, step=0.25)
    min_score = st.number_input("Minimum lead score", min_value=0, value=0, step=1)

    st.header("Preset tuning")
    preset_note = st.empty()

# Apply preset
if strategy_name == "Custom / no preset":
    filtered = df.copy()
    preset_note.info("No preset applied.")
elif strategy_name == "Overage / surplus recovery":
    filtered = strategy_overage(
        df,
        min_surplus=max(surplus_min, 20000),
        exclude_bankruptcy=exclude_bankruptcy_global,
        residential_only=residential_only_global or True,
    )
    preset_note.info("Post-sale overage filter: sold records with positive surplus.")
elif strategy_name == "Pre-foreclosure wholesale":
    filtered = strategy_pre_foreclosure_wholesale(
        df,
        min_days=max(0, days_to_sale_range[0]),
        max_days=min(180, days_to_sale_range[1]),
        max_ltv=min(ltv_max, 90),
        min_equity=max(equity_min, 25000),
        owner_occupied_only=owner_occupied_only_global,
        residential_only=residential_only_global or True,
        exclude_bankruptcy=exclude_bankruptcy_global,
    )
    preset_note.info("Pre-auction leads with runway and equity proxy.")
elif strategy_name == "Subject-To / mortgage takeover":
    filtered = strategy_subject_to(
        df,
        min_days=max(45, days_to_sale_range[0]),
        max_ltv=min(ltv_max, 85),
        max_interest_rate=min(interest_max, 4.5),
        min_equity=max(equity_min, 30000),
        owner_occupied_preferred=owner_occupied_only_global,
    )
    preset_note.info("Seeks low-rate debt, lower LTV, and sufficient runway.")
elif strategy_name == "Novation candidates":
    filtered = strategy_novation(
        df,
        max_ltv=min(ltv_max, 80),
        min_days=max(0, days_to_sale_range[0]),
        max_days=min(90, days_to_sale_range[1]),
        min_equity=max(equity_min, 40000),
        owner_occupied_only=owner_occupied_only_global or True,
    )
    preset_note.info("Owner-occupant friendly listings with equity and near-term urgency.")
elif strategy_name == "Loan reinstatement + equity split":
    filtered = strategy_loan_reinstatement(
        df,
        max_days_since_ris=45,
        max_judgment=min(judgment_max, 50000),
        min_orig_mortgage=200000,
        min_equity=max(equity_min, 25000),
    )
    preset_note.info("Recent cases where arrears may be small relative to deal size.")
elif strategy_name == "Non-owner occupied / investor distress":
    filtered = strategy_investor_non_owner_occupied(
        df,
        min_equity=max(equity_min, 30000),
        min_days=max(0, days_to_sale_range[0]),
        max_days=min(180, days_to_sale_range[1]),
    )
    preset_note.info("Investor / absentee-owner distress, often good for direct outreach.")
else:
    filtered = df.copy()

# Apply global filters
mask = pd.Series(True, index=filtered.index)

if selected_property_types:
    mask &= filtered["_property_type"].isin(selected_property_types)

if selected_zips:
    mask &= filtered["_zip_short"].astype(str).isin(selected_zips)

if selected_neighborhoods:
    mask &= filtered["_neighborhood"].isin(selected_neighborhoods)

if selected_law_firms:
    mask &= filtered["_law_firm"].isin(selected_law_firms)

if residential_only_global:
    mask &= filtered["_is_residential"]

if owner_occupied_only_global:
    mask &= filtered["_owner_occupied_guess"].fillna(False)

if exclude_dnc:
    mask &= ~filtered["_dnc"].fillna(False)

if require_phone:
    mask &= filtered["_has_phone"]

if exclude_bankruptcy_global:
    mask &= ~filtered["_has_bankruptcy"]

mask &= filtered["_days_to_sale"].fillna(999999).between(days_to_sale_range[0], days_to_sale_range[1], inclusive="both")
mask &= filtered["_surplus"].fillna(-1) >= surplus_min

eq_proxy = filtered["_equity_proxy_vs_judgment"].fillna(filtered["_equity_proxy_vs_opening"])
mask &= eq_proxy.fillna(-1) >= equity_min

mask &= filtered["_judgment_amount"].fillna(np.inf) <= judgment_max
mask &= filtered["_ltv"].fillna(999999) <= ltv_max
mask &= filtered["_interest_rate"].fillna(999999) <= interest_max
mask &= filtered["_lead_score"].fillna(0) >= min_score

results = filtered[mask].copy()

# Sorting
sort_options = {
    "Lead score (desc)": ("_lead_score", False),
    "Surplus (desc)": ("_surplus", False),
    "Equity proxy (desc)": ("_equity_proxy_vs_judgment", False),
    "Days to sale (asc)": ("_days_to_sale", True),
    "Judgment amount (asc)": ("_judgment_amount", True),
}
sort_label = st.selectbox("Sort results by", list(sort_options.keys()), index=0)
sort_col, sort_asc = sort_options[sort_label]
results = results.sort_values(by=sort_col, ascending=sort_asc, na_position="last")

# KPIs
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Uploaded rows", len(df))
c2.metric("Matching leads", len(results))
c3.metric("Avg lead score", f"{results['_lead_score'].mean():.1f}" if len(results) else "0.0")
c4.metric("Avg surplus", f"${results['_surplus'].mean():,.0f}" if results["_surplus"].notna().any() else "$0")
c5.metric("Avg equity proxy", f"${eq_proxy.loc[results.index].mean():,.0f}" if len(results) else "$0")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["Leads", "Analytics", "Map", "Data dictionary"])

with tab1:
    st.subheader("Filtered leads")

    display_cols = [
        c for c in [
            "Case Number",
            "Property Identification Number",
            "Property Type",
            "Defendant First Name 1",
            "Defendant Last Name 1",
            "Defendant Address",
            "Defendant City",
            "Defendant State",
            "Defendant Zip Code",
            "Defendant Telephone",
            "Foreclosure Status",
            "Date of Sale",
            "Sale Results",
            "Judgment Amount",
            "Sold Amount",
            "Opening Bid",
            "Original Mortgage Amount",
            "Interest Rate",
            "Loan To Value",
            "Plaintiff",
            "Plaintiff Law Firm",
            "Neighborhood",
            "Zip Code Short",
            "Non Owner Occupy",
            "Bankruptcy Filed",
            "Multiple Listing Service",
        ] if c in results.columns
    ]

    engineered_cols = [
        "_lead_score",
        "_days_to_sale",
        "_days_since_ris",
        "_surplus",
        "_estimated_value",
        "_equity_proxy_vs_judgment",
        "_equity_proxy_vs_opening",
        "_owner_occupied_guess",
        "_has_phone",
        "_tax_mail_mismatch",
    ]

    final_view = results[display_cols + engineered_cols].copy()

    st.dataframe(final_view, use_container_width=True, height=550)

    st.download_button(
        "Download filtered leads as CSV",
        data=make_download(results),
        file_name="filtered_foreclosure_leads.csv",
        mime="text/csv",
    )

with tab2:
    st.subheader("Quick analytics")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Top ZIP codes**")
        if "_zip_short" in results.columns and results["_zip_short"].notna().any():
            st.dataframe(
                results.groupby("_zip_short", dropna=False)
                .agg(
                    leads=("_zip_short", "size"),
                    avg_score=("_lead_score", "mean"),
                    avg_surplus=("_surplus", "mean"),
                )
                .sort_values(["leads", "avg_score"], ascending=[False, False])
                .head(20)
                .reset_index(),
                use_container_width=True,
            )
        else:
            st.write("No ZIP data available.")

    with col_b:
        st.markdown("**Top law firms**")
        if "_law_firm" in results.columns and results["_law_firm"].notna().any():
            st.dataframe(
                results.groupby("_law_firm", dropna=False)
                .agg(
                    leads=("_law_firm", "size"),
                    avg_days_to_sale=("_days_to_sale", "mean"),
                    avg_score=("_lead_score", "mean"),
                )
                .sort_values(["leads", "avg_score"], ascending=[False, False])
                .head(20)
                .reset_index(),
                use_container_width=True,
            )
        else:
            st.write("No law firm data available.")

    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown("**Property types**")
        st.dataframe(
            results.groupby("_property_type", dropna=False)
            .agg(leads=("_property_type", "size"), avg_score=("_lead_score", "mean"))
            .sort_values("leads", ascending=False)
            .head(20)
            .reset_index(),
            use_container_width=True,
        )

    with col_d:
        st.markdown("**Top leads by score**")
        top_cols = [c for c in ["Case Number", "Defendant Address", "_lead_score", "_surplus", "_days_to_sale"] if c in results.columns]
        st.dataframe(results[top_cols].head(25), use_container_width=True)

with tab3:
    st.subheader("Map")
    if "Latitude" in results.columns and "Longitude" in results.columns:
        map_df = results[["Latitude", "Longitude"]].copy()
    elif "_latitude" in results.columns and "_longitude" in results.columns:
        map_df = results[["_latitude", "_longitude"]].copy().rename(columns={"_latitude": "Latitude", "_longitude": "Longitude"})
    else:
        lat_col = find_col(results, ["Latitude"])
        lon_col = find_col(results, ["Longitude"])
        if lat_col and lon_col:
            map_df = results[[lat_col, lon_col]].copy().rename(columns={lat_col: "Latitude", lon_col: "Longitude"})
        else:
            map_df = pd.DataFrame()

    if not map_df.empty:
        map_df["Latitude"] = pd.to_numeric(map_df["Latitude"], errors="coerce")
        map_df["Longitude"] = pd.to_numeric(map_df["Longitude"], errors="coerce")
        map_df = map_df.dropna()
        if len(map_df):
            st.map(map_df)
        else:
            st.write("No valid coordinates available.")
    else:
        st.write("No coordinate columns available.")

with tab4:
    st.subheader("Engineered fields")
    dictionary = pd.DataFrame(
        [
            ["_sale_date", "Parsed sale date"],
            ["_days_to_sale", "Days from today until sale date; negative means past sale date"],
            ["_ris_input_date", "Parsed intake/input date"],
            ["_days_since_ris", "Days since intake date"],
            ["_judgment_amount", "Parsed judgment amount"],
            ["_sold_amount", "Parsed sold amount"],
            ["_opening_bid", "Parsed opening bid"],
            ["_orig_mortgage_amount", "Parsed original mortgage amount"],
            ["_interest_rate", "Parsed interest rate, normalized to percent where possible"],
            ["_ltv", "Parsed loan-to-value percentage"],
            ["_surplus", "Sold amount minus judgment amount"],
            ["_estimated_value", "Rough value estimate from purchase price, or inferred from original mortgage and LTV"],
            ["_equity_proxy_vs_judgment", "Estimated value minus judgment amount"],
            ["_equity_proxy_vs_opening", "Estimated value minus opening bid"],
            ["_owner_occupied_guess", "Inverse of Non Owner Occupy when present"],
            ["_tax_mail_mismatch", "True if tax mailing address differs from defendant property address"],
            ["_has_phone", "Whether a defendant phone is present"],
            ["_has_bankruptcy", "Whether bankruptcy text is present"],
            ["_lead_score", "Rule-based score for prioritizing leads"],
        ],
        columns=["Field", "Meaning"],
    )
    st.dataframe(dictionary, use_container_width=True)

st.divider()
st.markdown(
    """
### Notes
- This app uses **equity proxies**, not a true current market value.
- For better lead quality, join this with:
  - assessor value
  - AVM / Zestimate / Redfin estimate
  - skip tracing
  - lien and title data
- The `lead_score` is intentionally simple and meant to be edited.
    """
)
