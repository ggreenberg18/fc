import io
from typing import List, Dict

import pandas as pd
import streamlit as st

st.set_page_config(page_title='Foreclosure Lead Finder', layout='wide')

# -----------------------------
# Configuration
# -----------------------------
IMPORTANT_COLUMNS_ORDER = [
    'Defendant Address',
    'Defendant City',
    'Defendant State',
    'Defendant Zip Code',
    'County',
    'Community',
    'Neighborhood',
    'Property Type',
    'Foreclosure Status',
    'Foreclosure Recording Date',
    'Date of Sale',
    'Time of Sale',
    'Opening Bid',
    'Judgment Amount',
    'Estimated Equity',
    'Discount Ratio',
    'Original Mortgage Amount',
    'Original Mortgage Date',
    'Sale Results',
    'Sold Amount',
    'Estimated Surplus',
    'Sold To',
    'Days to Sale',
    'Loan To Value',
    'Percent Down',
    'Real Estate Purchase Price',
    'Original Sale Date',
    'Non Owner Occupy',
    'Bankruptcy Filed',
    'Do Not Call',
    'Additional Lienholder 1',
    'Additional Lienholder 2',
    'Additional Lienholder 3',
    'Additional Lienholder 4',
    'Plaintiff',
    'Plaintiff Law Firm',
    'Case Number',
    'Property Identification Number',
    'Latitude',
    'Longitude',
    'Notes on Foreclosed Property',
]

COMPACT_COLUMNS_ORDER = [
    'Defendant Address',
    'Defendant City',
    'Defendant Zip Code',
    'Neighborhood',
    'Property Type',
    'Date of Sale',
    'Opening Bid',
    'Judgment Amount',
    'Original Mortgage Amount',
    'Sale Results',
    'Sold Amount',
    'Non Owner Occupy',
    'Bankruptcy Filed',
    'Do Not Call',
]

DATE_COLUMNS = [
    'RIS Input Date',
    'Foreclosure Recording Date',
    'Date of Sale',
    'Original Mortgage Date',
    'Original Sale Date',
    'Deed Recording Date',
    'Do Not Call Date',
]

MONEY_COLUMNS = [
    'Opening Bid',
    'Judgment Amount',
    'Original Mortgage Amount',
    'Sold Amount',
    'Real Estate Purchase Price',
    'Amount of Down Payment',
    'Census Average Income',
]

NUMERIC_COLUMNS = MONEY_COLUMNS + [
    'Loan To Value',
    'Percent Down',
    'Interest Rate',
    'Term of Mortgage',
    'Per Diem Rate',
    'Latitude',
    'Longitude',
]

FILTER_DESCRIPTIONS: Dict[str, str] = {
    'Property Type': 'Most investors start by narrowing to the asset class they actually buy.',
    'Date of Sale': 'Upcoming sales are the most actionable pipeline.',
    'Opening Bid': 'A quick screen for deal size and capital requirement.',
    'Judgment Amount': 'Useful proxy for debt load and potential pricing pressure.',
    'Estimated Equity': 'Simple debt-minus-opening-bid screen to surface wider pricing gaps.',
    'Estimated Surplus': 'Useful when looking for auctions that may produce excess proceeds.',
    'Days to Sale': 'Helps prioritize near-term auctions versus longer-dated pipeline.',
    'Original Mortgage Amount': 'Helps size the loan against likely value.',
    'Sale Results': 'Lets you isolate unsold/REO/third-party outcomes depending on strategy.',
    'Non Owner Occupy': 'Often useful when targeting distressed non-owner-held properties.',
    'Bankruptcy Filed': 'Bankruptcy can materially affect timing and collectability.',
    'Do Not Call': 'Important compliance filter if the list may be used for outreach.',
    'Neighborhood': 'Micromarket filtering often matters more than county-level filtering.',
}


# -----------------------------
# Helpers
# -----------------------------
def load_data(uploaded_file) -> pd.DataFrame:
    suffix = uploaded_file.name.lower().split('.')[-1]
    if suffix == 'csv':
        df = pd.read_csv(uploaded_file)
    elif suffix in {'xlsx', 'xls'}:
        df = pd.read_excel(uploaded_file)
    else:
        raise ValueError('Unsupported file type. Please upload a CSV or Excel file.')

    df.columns = [str(c).strip() for c in df.columns]
    return df


def parse_dates_and_numbers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')

    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            series = df[col].astype(str).str.replace(r'[$,]', '', regex=True).str.strip()
            series = series.replace({'nan': None, 'None': None, '': None})
            df[col] = pd.to_numeric(series, errors='coerce')

    return df


def present_columns(df: pd.DataFrame, preferred: List[str]) -> List[str]:
    return [c for c in preferred if c in df.columns]


@st.cache_data(show_spinner=False)
def profile_columns(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for col in df.columns:
        s = df[col]
        records.append(
            {
                'Column': col,
                'Non-Null %': round((1 - s.isna().mean()) * 100, 1),
                'Unique Values': int(s.nunique(dropna=True)),
                'Example': next((str(v) for v in s.dropna().head(1).tolist()), ''),
            }
        )
    return pd.DataFrame(records)


def add_display_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if 'Defendant Address' in out.columns:
        out['Address'] = out['Defendant Address'].fillna('')
    if 'Defendant City' in out.columns:
        if 'Address' not in out.columns:
            out['Address'] = ''
        out['Address'] = (out['Address'].fillna('') + ', ' + out['Defendant City'].fillna('')).str.strip(', ')
    if 'Defendant Zip Code' in out.columns:
        if 'Address' not in out.columns:
            out['Address'] = ''
        out['Address'] = (out['Address'].fillna('') + ' ' + out['Defendant Zip Code'].fillna('').astype(str)).str.strip()

    if {'Judgment Amount', 'Opening Bid'}.issubset(out.columns):
        out['Estimated Equity'] = out['Judgment Amount'] - out['Opening Bid']
        out['Discount Ratio'] = out['Opening Bid'] / out['Judgment Amount']
        out['Discount Ratio'] = out['Discount Ratio'].replace([float('inf'), float('-inf')], pd.NA)

    if {'Sold Amount', 'Judgment Amount'}.issubset(out.columns):
        out['Estimated Surplus'] = out['Sold Amount'] - out['Judgment Amount']

    if 'Date of Sale' in out.columns:
        today = pd.Timestamp.now().normalize()
        out['Days to Sale'] = (out['Date of Sale'] - today).dt.days

    return out


def sort_columns_by_importance(columns: List[str]) -> List[str]:
    rank = {c: i for i, c in enumerate(IMPORTANT_COLUMNS_ORDER)}
    return sorted(columns, key=lambda c: (rank.get(c, 10_000), c.lower()))


def currency_format(value):
    if pd.isna(value):
        return ''
    return f'${value:,.0f}'


# -----------------------------
# App UI
# -----------------------------
st.title('Foreclosure Lead Finder')
st.caption('Upload a foreclosure list, apply a few practical filters, review likely leads, and expand selected records below.')

uploaded = st.file_uploader('Upload CSV or Excel', type=['csv', 'xlsx', 'xls'])

with st.expander('What columns matter most for foreclosure investors?', expanded=False):
    st.markdown(
        """
        The most decision-useful fields in the uploaded sample are:

        **Location / property identity** — Defendant Address, City, Zip, County, Neighborhood, Community, Property Type, PIN.

        **Auction / foreclosure timing** — Foreclosure Status, Foreclosure Recording Date, Date of Sale, Time of Sale.

        **Pricing / debt stack** — Opening Bid, Judgment Amount, Original Mortgage Amount, Original Mortgage Date, Sale Results, Sold Amount.

        **Lead quality / execution risk** — Non Owner Occupy, Bankruptcy Filed, Do Not Call, Additional Lienholders, Plaintiff, Plaintiff Law Firm, Notes on Foreclosed Property.

        **Deal context** — Original Sale Date, Real Estate Purchase Price, Loan To Value, Percent Down, Latitude, Longitude.
        """
    )

if not uploaded:
    st.info('Upload a foreclosure CSV or Excel file to begin.')
    st.stop()

try:
    raw_df = load_data(uploaded)
except Exception as e:
    st.error(f'Could not read file: {e}')
    st.stop()

if raw_df.empty:
    st.warning('The uploaded file has no rows.')
    st.stop()

parsed_df = parse_dates_and_numbers(raw_df)
working_df = add_display_columns(parsed_df)

with st.expander('Parsed column names', expanded=False):
    st.write(list(raw_df.columns))
    st.dataframe(profile_columns(raw_df), use_container_width=True, hide_index=True)

st.subheader('Filters')
filter_cols = st.columns(3)
filtered_df = working_df.copy()

# Property type filter
if 'Property Type' in filtered_df.columns:
    prop_types = sorted([x for x in filtered_df['Property Type'].dropna().astype(str).unique().tolist() if x.strip()])
    selected_types = filter_cols[0].multiselect('Property Type', prop_types)
    if selected_types:
        filtered_df = filtered_df[filtered_df['Property Type'].astype(str).isin(selected_types)]
    filter_cols[0].caption(FILTER_DESCRIPTIONS['Property Type'])

# Neighborhood filter
if 'Neighborhood' in filtered_df.columns:
    neighborhoods = sorted([x for x in filtered_df['Neighborhood'].dropna().astype(str).unique().tolist() if x.strip()])
    selected_neighborhoods = filter_cols[1].multiselect('Neighborhood', neighborhoods)
    if selected_neighborhoods:
        filtered_df = filtered_df[filtered_df['Neighborhood'].astype(str).isin(selected_neighborhoods)]
    filter_cols[1].caption(FILTER_DESCRIPTIONS['Neighborhood'])

# Sale result filter
if 'Sale Results' in filtered_df.columns:
    results = sorted([x for x in filtered_df['Sale Results'].dropna().astype(str).unique().tolist() if x.strip()])
    selected_results = filter_cols[2].multiselect('Sale Results', results)
    if selected_results:
        filtered_df = filtered_df[filtered_df['Sale Results'].astype(str).isin(selected_results)]
    filter_cols[2].caption(FILTER_DESCRIPTIONS['Sale Results'])

range_cols = st.columns(4)

# Date range
if 'Date of Sale' in filtered_df.columns and filtered_df['Date of Sale'].notna().any():
    min_date = filtered_df['Date of Sale'].min().date()
    max_date = filtered_df['Date of Sale'].max().date()
    selected_dates = range_cols[0].date_input('Sale date range', value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
        filtered_df = filtered_df[
            filtered_df['Date of Sale'].between(pd.to_datetime(start_date), pd.to_datetime(end_date))
        ]
    range_cols[0].caption(FILTER_DESCRIPTIONS['Date of Sale'])

# Opening bid range
if 'Opening Bid' in filtered_df.columns and filtered_df['Opening Bid'].notna().any():
    ob_min = float(filtered_df['Opening Bid'].min())
    ob_max = float(filtered_df['Opening Bid'].max())
    selected_ob = range_cols[1].slider('Opening bid range', min_value=ob_min, max_value=ob_max, value=(ob_min, ob_max), step=max((ob_max - ob_min) / 200, 1000.0))
    filtered_df = filtered_df[filtered_df['Opening Bid'].between(selected_ob[0], selected_ob[1])]
    range_cols[1].caption(FILTER_DESCRIPTIONS['Opening Bid'])

# Judgment amount range
if 'Judgment Amount' in filtered_df.columns and filtered_df['Judgment Amount'].notna().any():
    j_min = float(filtered_df['Judgment Amount'].min())
    j_max = float(filtered_df['Judgment Amount'].max())
    selected_j = range_cols[2].slider('Judgment amount range', min_value=j_min, max_value=j_max, value=(j_min, j_max), step=max((j_max - j_min) / 200, 1000.0))
    filtered_df = filtered_df[filtered_df['Judgment Amount'].between(selected_j[0], selected_j[1])]
    range_cols[2].caption(FILTER_DESCRIPTIONS['Judgment Amount'])

# Estimated equity range
if 'Estimated Equity' in filtered_df.columns and filtered_df['Estimated Equity'].notna().any():
    eq_min = float(filtered_df['Estimated Equity'].min())
    eq_max = float(filtered_df['Estimated Equity'].max())
    selected_eq = range_cols[3].slider('Estimated equity range', min_value=eq_min, max_value=eq_max, value=(eq_min, eq_max), step=max((eq_max - eq_min) / 200, 1000.0) if eq_max != eq_min else 1.0)
    filtered_df = filtered_df[filtered_df['Estimated Equity'].between(selected_eq[0], selected_eq[1])]
    range_cols[3].caption(FILTER_DESCRIPTIONS['Estimated Equity'])

derived_range_cols = st.columns(2)

# Estimated surplus range
if 'Estimated Surplus' in filtered_df.columns and filtered_df['Estimated Surplus'].notna().any():
    surplus_min = float(filtered_df['Estimated Surplus'].min())
    surplus_max = float(filtered_df['Estimated Surplus'].max())
    selected_surplus = derived_range_cols[0].slider('Estimated surplus range', min_value=surplus_min, max_value=surplus_max, value=(surplus_min, surplus_max), step=max((surplus_max - surplus_min) / 200, 1000.0) if surplus_max != surplus_min else 1.0)
    filtered_df = filtered_df[filtered_df['Estimated Surplus'].between(selected_surplus[0], selected_surplus[1])]
    derived_range_cols[0].caption(FILTER_DESCRIPTIONS['Estimated Surplus'])

# Days to sale range
if 'Days to Sale' in filtered_df.columns and filtered_df['Days to Sale'].notna().any():
    days_min = int(filtered_df['Days to Sale'].min())
    days_max = int(filtered_df['Days to Sale'].max())
    selected_days = derived_range_cols[1].slider('Days to sale range', min_value=days_min, max_value=days_max, value=(days_min, days_max), step=1)
    filtered_df = filtered_df[filtered_df['Days to Sale'].between(selected_days[0], selected_days[1])]
    derived_range_cols[1].caption(FILTER_DESCRIPTIONS['Days to Sale'])

flag_cols = st.columns(4)

# Practical lead-quality toggles
if 'Non Owner Occupy' in filtered_df.columns:
    non_owner_only = flag_cols[0].checkbox('Only non-owner occupied')
    if non_owner_only:
        filtered_df = filtered_df[filtered_df['Non Owner Occupy'].astype(str).str.strip().str.lower().isin(['yes', 'y', 'true', '1'])]
    flag_cols[0].caption(FILTER_DESCRIPTIONS['Non Owner Occupy'])

if 'Bankruptcy Filed' in filtered_df.columns:
    exclude_bankruptcy = flag_cols[1].checkbox('Exclude bankruptcy')
    if exclude_bankruptcy:
        filtered_df = filtered_df[
            filtered_df['Bankruptcy Filed'].isna() |
            (filtered_df['Bankruptcy Filed'].astype(str).str.strip() == '')
        ]
    flag_cols[1].caption(FILTER_DESCRIPTIONS['Bankruptcy Filed'])

if 'Do Not Call' in filtered_df.columns:
    exclude_dnc = flag_cols[2].checkbox('Exclude do-not-call')
    if exclude_dnc:
        filtered_df = filtered_df[
            filtered_df['Do Not Call'].isna() |
            (filtered_df['Do Not Call'].astype(str).str.strip() == '')
        ]
    flag_cols[2].caption(FILTER_DESCRIPTIONS['Do Not Call'])

show_only_unsold = flag_cols[3].checkbox('Only unsold / not REO yet')
if show_only_unsold and 'Sale Results' in filtered_df.columns:
    filtered_df = filtered_df[
        ~filtered_df['Sale Results'].astype(str).str.upper().isin(['REO', 'SOLD'])
    ]

# Ranking signal: simple sortable lead score
filtered_df = filtered_df.copy()
filtered_df['Lead Score'] = 0
if 'Opening Bid' in filtered_df.columns:
    filtered_df['Lead Score'] += pd.qcut(filtered_df['Opening Bid'].rank(method='first'), 5, labels=False, duplicates='drop').fillna(0)
if 'Judgment Amount' in filtered_df.columns:
    filtered_df['Lead Score'] += pd.qcut(filtered_df['Judgment Amount'].rank(method='first'), 5, labels=False, duplicates='drop').fillna(0)
if 'Non Owner Occupy' in filtered_df.columns:
    filtered_df['Lead Score'] += filtered_df['Non Owner Occupy'].astype(str).str.lower().isin(['yes', 'y', 'true', '1']).astype(int) * 2
if 'Bankruptcy Filed' in filtered_df.columns:
    filtered_df['Lead Score'] -= (~(filtered_df['Bankruptcy Filed'].isna() | (filtered_df['Bankruptcy Filed'].astype(str).str.strip() == ''))).astype(int) * 2
if 'Do Not Call' in filtered_df.columns:
    filtered_df['Lead Score'] -= (~(filtered_df['Do Not Call'].isna() | (filtered_df['Do Not Call'].astype(str).str.strip() == ''))).astype(int) * 3

filtered_df = filtered_df.sort_values(['Lead Score', 'Date of Sale'] if 'Date of Sale' in filtered_df.columns else ['Lead Score'], ascending=[False, True] if 'Date of Sale' in filtered_df.columns else [False])
filtered_df = filtered_df.reset_index(drop=True)
filtered_df.insert(0, 'Select', False)
filtered_df.insert(1, 'Listing ID', filtered_df.index + 1)

st.subheader(f'Filtered listings ({len(filtered_df):,})')
compact_cols = ['Select', 'Lead Score'] + present_columns(filtered_df, COMPACT_COLUMNS_ORDER)
compact_cols += present_columns(filtered_df, ['Estimated Equity', 'Discount Ratio', 'Estimated Surplus', 'Days to Sale'])
compact_cols += present_columns(filtered_df, ['Case Number'])
main_view = filtered_df[compact_cols].copy()

for col in ['Defendant Zip Code']:
    if col in main_view.columns:
        main_view = main_view.drop(columns=[col])

for col in ['Opening Bid', 'Judgment Amount', 'Original Mortgage Amount', 'Sold Amount', 'Estimated Equity', 'Estimated Surplus']:
    if col in main_view.columns:
        main_view[col] = main_view[col].apply(currency_format)
if 'Discount Ratio' in main_view.columns:
    main_view['Discount Ratio'] = main_view['Discount Ratio'].apply(lambda v: '' if pd.isna(v) else f'{v:.2%}')
if 'Date of Sale' in main_view.columns:
    main_view['Date of Sale'] = pd.to_datetime(main_view['Date of Sale'], errors='coerce').dt.strftime('%Y-%m-%d')

edited = st.data_editor(
    main_view,
    use_container_width=True,
    hide_index=True,
    disabled=[c for c in main_view.columns if c != 'Select'],
    column_config={
        'Select': st.column_config.CheckboxColumn(help='Choose listings to inspect below'),
        'Lead Score': st.column_config.NumberColumn(help='Simple internal ranking signal'),
    },
    key='main_table',
)

selected_rows = edited.index[edited['Select'] == True].tolist()

st.subheader('Selected listings (full detail)')
if not selected_rows:
    st.info('Select one or more rows above to see the full records here.')
else:
    selected_full = filtered_df.loc[selected_rows].copy()
    full_cols = ['Listing ID', 'Lead Score'] + sort_columns_by_importance([c for c in selected_full.columns if c not in {'Select', 'Listing ID', 'Lead Score'}])
    selected_full = selected_full[full_cols]

    for col in ['Opening Bid', 'Judgment Amount', 'Original Mortgage Amount', 'Sold Amount', 'Real Estate Purchase Price', 'Amount of Down Payment', 'Census Average Income', 'Estimated Equity', 'Estimated Surplus']:
        if col in selected_full.columns:
            selected_full[col] = selected_full[col].apply(currency_format)
    if 'Discount Ratio' in selected_full.columns:
        selected_full['Discount Ratio'] = selected_full['Discount Ratio'].apply(lambda v: '' if pd.isna(v) else f'{v:.2%}')
    for col in DATE_COLUMNS:
        if col in selected_full.columns:
            selected_full[col] = pd.to_datetime(selected_full[col], errors='coerce').dt.strftime('%Y-%m-%d')

    st.dataframe(selected_full, use_container_width=True, hide_index=True)

with st.expander('Notes about the current scoring and filtering logic', expanded=False):
    st.markdown(
        """
        This version stays intentionally simple:
        - It treats address, location, sale timing, debt, result status, bankruptcy, and DNC status as the most decision-relevant fields.
        - The lead score is only a rough sort helper, not a valuation model.
        - Filters appear only when the uploaded file contains the corresponding columns.
        - The selected listings table reorders columns by practical importance instead of mirroring the raw file layout.
        """
    )
