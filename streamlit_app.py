import streamlit as st
import pandas as pd
import joblib
import json
import hashlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
from datetime import date

BASE_DIR = Path(__file__).resolve().parent
PROFILE_PATH = BASE_DIR / 'data' / 'user_profiles.json'

DEMO_USERNAME = 'demo'
DEMO_PROFILE = {
    'display_name': 'Demo Traveler',
    'password_hash': 'd3ad9315b7be5dd53b31a273b3b3aba5defe700808305aa16a3062b76658a791',
    'age': 34,
    'gender': 'female',
    'company': 'Acme Factory',
    'preference': 'Beach vacation',
    'saved_results': []
}

CURRENCY_RATES = {
    'USD': {'symbol': '$', 'rate': 1.00},
    'INR': {'symbol': 'Rs ', 'rate': 83.00},
    'EUR': {'symbol': 'EUR ', 'rate': 0.92},
    'GBP': {'symbol': 'GBP ', 'rate': 0.79},
    'BRL': {'symbol': 'R$', 'rate': 5.15},
}

PREFERENCE_DESTINATIONS = {
    'Beach vacation': ['Rio de Janeiro (RJ)', 'Natal (RN)', 'Recife (PE)', 'Florianopolis (SC)', 'Salvador (BH)'],
    'City break': ['Sao Paulo (SP)', 'Brasilia (DF)', 'Rio de Janeiro (RJ)'],
    'Culture trip': ['Salvador (BH)', 'Brasilia (DF)', 'Recife (PE)', 'Aracaju (SE)'],
    'Quiet escape': ['Florianopolis (SC)', 'Campo Grande (MS)', 'Natal (RN)'],
}

# ── Page Config ──
st.set_page_config(
    page_title="Voyager",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ──
st.markdown("""
<style>
    .stApp {
        background:
            radial-gradient(circle at 78% 8%, rgba(0, 176, 185, 0.24) 0%, rgba(0, 176, 185, 0.04) 28%, transparent 48%),
            linear-gradient(140deg, #061114 0%, #0b1218 44%, #11151b 100%);
        color: #f4f7f6;
    }
    .main { background-color: transparent; }
    [data-testid="stSidebar"] { background-color: #071014; border-right: 1px solid #18323a; }
    .top-shell {
        min-height: 182px;
        background:
            linear-gradient(90deg, rgba(5, 17, 22, 0.84), rgba(5, 17, 22, 0.38)),
            radial-gradient(circle at 82% 30%, rgba(0, 199, 211, 0.34), transparent 36%),
            linear-gradient(135deg, #071216, #10222a);
        border: 1px solid #23424c;
        border-radius: 12px;
        padding: 28px 30px;
        margin-bottom: 18px;
        overflow: hidden;
    }
    .brand-kicker { color: #7df2ef; font-size: 12px; font-weight: 800; letter-spacing: 1.8px; text-transform: uppercase; }
    .brand-title { font-size: 62px; line-height: 0.95; font-weight: 900; color: #ffffff; letter-spacing: 0; margin-top: 10px; }
    .brand-subtitle { color: #b9c8c8; font-size: 14px; margin-top: 14px; max-width: 620px; }
    .metric-card {
        background: rgba(9, 21, 27, 0.92);
        border: 1px solid #244751;
        border-radius: 8px;
        padding: 20px;
        text-align: center;
    }
    .metric-val { font-size: 28px; font-weight: 900; color: #7df2ef; }
    .metric-lbl { font-size: 12px; color: #a9b6b8; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.8px; }
    .section-header {
        font-size: 18px;
        font-weight: 800;
        color: #f4f7f6;
        padding: 12px 0 8px;
        border-bottom: 1px solid #24505a;
        margin-bottom: 20px;
    }
    .result-box {
        background: #0a1c1c;
        border: 1px solid #286266;
        border-radius: 8px;
        padding: 24px;
        text-align: center;
    }
    .deal-card {
        background: #111a18;
        border: 1px solid #2c5a55;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .deal-val { font-size: 24px; font-weight: 900; color: #7df2ef; }
    .profile-box {
        background: #0b171b;
        border: 1px solid #244751;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .result-price { font-size: 48px; font-weight: 900; color: #8ef0c1; }
    div[data-testid="stSelectbox"] label,
    div[data-testid="stNumberInput"] label,
    div[data-testid="stSlider"] label,
    div[data-testid="stDateInput"] label,
    div[data-testid="stTimeInput"] label,
    div[data-testid="stTextInput"] label { color: #8b949e !important; font-size: 13px !important; }
    .stButton > button, div[data-testid="stPopover"] button {
        background: #7df2ef !important;
        color: #041014 !important;
        border: 1px solid #c9fffd55 !important;
        border-radius: 8px !important;
        padding: 12px 24px !important;
        font-weight: 800 !important;
        width: 100% !important;
    }
</style>
""", unsafe_allow_html=True)

# ── Load Data ──
@st.cache_data
def load_data():
    flights = pd.read_csv(BASE_DIR / 'flights.csv')
    hotels  = pd.read_csv(BASE_DIR / 'hotels.csv')
    users   = pd.read_csv(BASE_DIR / 'users.csv')
    flights['date_parsed'] = pd.to_datetime(flights['date'], errors='coerce')
    return flights, hotels, users

# ── Load Models ──
@st.cache_resource
def load_models():
    model_dir = BASE_DIR / 'models'
    flight_model  = joblib.load(model_dir / 'flight_price_model.pkl')
    hotel_model   = joblib.load(model_dir / 'hotel_model.pkl')
    return flight_model, hotel_model

flights, hotels, users = load_data()
flight_model, hotel_model = load_models()

# ── Encoders ──
le_from     = LabelEncoder().fit(flights['from'])
le_to       = LabelEncoder().fit(flights['to'])
le_ftype    = LabelEncoder().fit(flights['flightType'])
le_agency   = LabelEncoder().fit(flights['agency'])

merged      = hotels.merge(users, left_on='userCode', right_on='code', how='left').dropna()
le_place    = LabelEncoder().fit(merged['place'])
le_hotel    = LabelEncoder().fit(merged['name_x'])
le_gender_h = LabelEncoder().fit(merged['gender'])
le_comp_h   = LabelEncoder().fit(merged['company'])

AGE_BINS = [17, 25, 35, 45, 55, 70]
AGE_LABELS = ['18-25', '26-35', '36-45', '46-55', '56-70']
BEACH_PLACES = set(PREFERENCE_DESTINATIONS['Beach vacation'])
BUSINESS_PLACES = {'Sao Paulo (SP)', 'Brasilia (DF)'}

flight_bookings = flights.merge(users, left_on='userCode', right_on='code', how='left')
flight_bookings['age_group'] = pd.cut(flight_bookings['age'], AGE_BINS, labels=AGE_LABELS)
flight_bookings['gender_clean'] = flight_bookings['gender'].str.title()
flight_gender_bookings = flight_bookings[flight_bookings['gender'].isin(['female', 'male'])].copy()
flight_bookings['cabin_label'] = flight_bookings['flightType'].replace({
    'economic': 'Economy',
    'premium': 'Premium',
    'firstClass': 'First Class'
})

hotel_bookings = hotels.merge(users, left_on='userCode', right_on='code', how='left')
hotel_bookings['age_group'] = pd.cut(hotel_bookings['age'], AGE_BINS, labels=AGE_LABELS)
hotel_bookings['gender_clean'] = hotel_bookings['gender'].str.title()
hotel_gender_bookings = hotel_bookings[hotel_bookings['gender'].isin(['female', 'male'])].copy()
hotel_bookings['trip_style'] = hotel_bookings['place'].apply(
    lambda place: 'Beach' if place in BEACH_PLACES else ('Business' if place in BUSINESS_PLACES else 'Leisure')
)
hotel_bookings['hotel_tier'] = pd.qcut(
    hotel_bookings['price'],
    q=3,
    labels=['2-3 Star', '4 Star', '5 Star'],
    duplicates='drop'
)

known_gender_users = users[users['gender'].isin(['female', 'male'])].copy()
known_gender_users['gender_clean'] = known_gender_users['gender'].str.title()


def load_profiles():
    profiles = {}
    if not PROFILE_PATH.exists():
        profiles = {}
    else:
        try:
            profiles = json.loads(PROFILE_PATH.read_text(encoding='utf-8'))
        except json.JSONDecodeError:
            profiles = {}

    if DEMO_USERNAME not in profiles:
        profiles[DEMO_USERNAME] = DEMO_PROFILE.copy()
        save_profiles(profiles)
    return profiles


def save_profiles(profiles):
    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROFILE_PATH.write_text(json.dumps(profiles, indent=2), encoding='utf-8')


def password_hash(password):
    return hashlib.sha256(password.encode('utf-8')).hexdigest()


def active_username():
    return st.session_state.get('username')


def active_profile():
    username = active_username()
    if not username:
        return None
    return st.session_state.get('profiles', {}).get(username)


def currency_amount(amount, currency_code):
    meta = CURRENCY_RATES[currency_code]
    return amount * meta['rate']


def format_money(amount, currency_code):
    meta = CURRENCY_RATES[currency_code]
    converted = currency_amount(amount, currency_code)
    return f"{meta['symbol']}{converted:,.2f}"


def flight_deal_percent(travel_ts, departure_time, agency):
    discount = 6
    if travel_ts.dayofweek in [1, 2, 3]:
        discount += 4
    if departure_time.hour < 8 or departure_time.hour >= 20:
        discount += 5
    if agency in ['FlyingDrops', 'CloudFy']:
        discount += 3
    return min(discount, 18)


def hotel_deal_percent(days, preference, place):
    discount = 8
    if days >= 5:
        discount += 7
    if place in PREFERENCE_DESTINATIONS.get(preference, []):
        discount += 5
    return min(discount, 22)


def save_user_result(result):
    username = active_username()
    if not username:
        return
    profiles = st.session_state['profiles']
    profiles[username].setdefault('saved_results', []).insert(0, result)
    profiles[username]['saved_results'] = profiles[username]['saved_results'][:12]
    save_profiles(profiles)


if 'profiles' not in st.session_state:
    st.session_state['profiles'] = load_profiles()

# ════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════
st.sidebar.markdown("## Voyager")
st.sidebar.markdown("<small style='color:#a9b6b8'>Travel intelligence workspace</small>", unsafe_allow_html=True)
st.sidebar.markdown("---")

currency = st.sidebar.selectbox("Show prices in", list(CURRENCY_RATES.keys()))

st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "Executive Overview",
    "Flight Atelier",
    "Hotel Concierge",
    "Private Vault"
])

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='font-size:12px; color:#a9b6b8'>
Models live<br>
271K flight records<br>
Preference insights
</div>
""", unsafe_allow_html=True)

header_left, header_right = st.columns([4, 1.25])
with header_left:
    st.markdown("""
    <div class="top-shell">
        <div class="brand-kicker">Let us plan the smarter journey</div>
        <div class="brand-title">Voyager</div>
        <div class="brand-subtitle">Travel recommendations, demand signals, and guest preference insights for premium route and stay planning.</div>
    </div>
    """, unsafe_allow_html=True)
with header_right:
    profile = active_profile()
    account_label = f"{profile['display_name']}" if profile else "Sign in"
    with st.popover(account_label, use_container_width=True):
        profile = active_profile()
        if profile:
            st.markdown(f"**{profile['display_name']}**")
            st.caption(f"{profile['company']} · {profile['preference']}")
            if st.button("Log out", key="top_logout"):
                st.session_state.pop('username', None)
                st.rerun()
        else:
            auth_mode = st.radio("Account", ["Sign in", "Create profile"], horizontal=True)
            if auth_mode == "Sign in":
                with st.form("top_login_form"):
                    login_user = st.text_input("Username")
                    login_password = st.text_input("Password", type="password")
                    login_submit = st.form_submit_button("Sign in")
                    if login_submit:
                        profiles = st.session_state['profiles']
                        clean_login = login_user.strip().lower()
                        if clean_login in profiles and profiles[clean_login]['password_hash'] == password_hash(login_password):
                            st.session_state['username'] = clean_login
                            st.rerun()
                        else:
                            st.error("Invalid username or password.")
            else:
                with st.form("top_create_profile_form"):
                    new_user = st.text_input("Username")
                    display_name = st.text_input("Display name")
                    new_password = st.text_input("Password", type="password")
                    profile_age = st.slider("Age", min_value=18, max_value=70, value=30)
                    profile_gender = st.selectbox("Gender", ["male", "female"])
                    profile_company = st.selectbox("Company or account", sorted(users['company'].unique()))
                    preference = st.selectbox("Travel style", list(PREFERENCE_DESTINATIONS.keys()))
                    create_submit = st.form_submit_button("Create profile")
                    if create_submit:
                        clean_user = new_user.strip().lower()
                        if not clean_user or not display_name.strip() or not new_password:
                            st.error("Username, display name, and password are required.")
                        elif clean_user in st.session_state['profiles']:
                            st.error("That username already exists.")
                        else:
                            st.session_state['profiles'][clean_user] = {
                                'display_name': display_name.strip(),
                                'password_hash': password_hash(new_password),
                                'age': profile_age,
                                'gender': profile_gender,
                                'company': profile_company,
                                'preference': preference,
                                'saved_results': []
                            }
                            save_profiles(st.session_state['profiles'])
                            st.session_state['username'] = clean_user
                            st.rerun()

# ════════════════════════════════════════
# PAGE 1: DASHBOARD
# ════════════════════════════════════════
if page == "Executive Overview":
    st.markdown("# Executive Overview")
    st.markdown("<p style='color:#a9a49a'>At-a-glance travel demand, guest segments, and booking preferences</p>", unsafe_allow_html=True)
    st.markdown("---")

    first_share = (flight_bookings['cabin_label'].eq('First Class').mean() * 100)
    premium_share = (flight_bookings['cabin_label'].isin(['Premium', 'First Class']).mean() * 100)
    beach_share = (hotel_bookings['trip_style'].eq('Beach').mean() * 100)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{len(flights)/1000:.0f}K</div><div class="metric-lbl">Flight Bookings</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{len(hotels)/1000:.0f}K</div><div class="metric-lbl">Hotel Bookings</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{premium_share:.0f}%</div><div class="metric-lbl">Premium Cabin Mix</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{beach_share:.0f}%</div><div class="metric-lbl">Beach Hotel Demand</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    chart_bg = '#071216'
    accent = '#7df2ef'
    muted = '#a9b6b8'
    blue = '#3aa0ff'
    rose = '#ff8a9a'
    green = '#8ef0c1'
    taupe = '#8ea1a6'
    sand = '#f5d37a'

    def style_ax(ax):
        ax.set_facecolor(chart_bg)
        ax.tick_params(colors=muted, labelsize=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(False)
        ax.title.set_color('#f4f7f6')
        ax.xaxis.label.set_color(muted)
        ax.yaxis.label.set_color(muted)

    def vertical_bar(ax, labels, values, colors, percent=False, rotate=0):
        bars = ax.bar(labels, values, color=colors, width=0.54, alpha=0.94)
        max_val = max(values) if len(values) else 1
        ax.set_ylim(0, max_val * 1.18)
        for bar, value in zip(bars, values):
            label = f"{value:.1f}%" if percent else f"{value/1000:.0f}K" if value >= 1000 else f"{value:.0f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max_val * 0.035,
                label,
                ha='center',
                va='bottom',
                color='#f4f7f6',
                fontsize=8,
                fontweight='bold',
                clip_on=True
            )
        ax.tick_params(axis='x', rotation=rotate)

    row1_col1, row1_col2 = st.columns([1.2, 1])
    with row1_col1:
        st.markdown('<div class="section-header">Flight & Hotel Demand by Age</div>', unsafe_allow_html=True)
        flight_age = flight_bookings['age_group'].value_counts().reindex(AGE_LABELS).fillna(0)
        hotel_age = hotel_bookings['age_group'].value_counts().reindex(AGE_LABELS).fillna(0)
        fig, ax = plt.subplots(figsize=(7, 3), facecolor=chart_bg)
        ax.plot(AGE_LABELS, flight_age.values, color=accent, linewidth=3, marker='o', markersize=5, label='Flights')
        ax.plot(AGE_LABELS, hotel_age.values, color=green, linewidth=3, marker='o', markersize=5, label='Hotels')
        for x_label, y_val in zip(AGE_LABELS, flight_age.values):
            ax.text(x_label, y_val * 1.025, f"{y_val/1000:.0f}K", ha='center', color=accent, fontsize=8, clip_on=True)
        for x_label, y_val in zip(AGE_LABELS, hotel_age.values):
            ax.text(x_label, y_val * 1.045, f"{y_val/1000:.0f}K", ha='center', color=green, fontsize=8, clip_on=True)
        ax.set_ylim(0, max(flight_age.max(), hotel_age.max()) * 1.18)
        ax.set_ylabel('Bookings')
        ax.legend(loc='upper right', frameon=False, labelcolor=muted, fontsize=8)
        style_ax(ax)
        plt.tight_layout()
        st.pyplot(fig)

    with row1_col2:
        st.markdown('<div class="section-header">Known User Gender Mix</div>', unsafe_allow_html=True)
        gender_counts = known_gender_users['gender_clean'].value_counts().reindex(['Female', 'Male']).fillna(0)
        gender_pct = gender_counts / gender_counts.sum() * 100
        major_gender = gender_counts.idxmax()
        major_count = int(gender_counts[major_gender])
        major_pct = gender_pct[major_gender]
        major_color = rose if major_gender == 'Female' else blue
        fig2, ax2 = plt.subplots(figsize=(5, 3), facecolor=chart_bg)
        wedges, texts, autotexts = ax2.pie(
            gender_pct.values,
            labels=None,
            autopct='%1.1f%%',
            colors=[rose, blue],
            startangle=90,
            pctdistance=0.72,
            wedgeprops={'width': 0.38, 'edgecolor': chart_bg, 'linewidth': 2}
        )
        for text in [*texts, *autotexts]:
            text.set_color('#f4f7f6')
            text.set_fontsize(8)
        ax2.text(0, 0, f"{major_gender}\n{major_count} users\n{major_pct:.1f}%", ha='center', va='center', color=major_color, fontsize=10, fontweight='bold')
        ax2.set_facecolor(chart_bg)
        plt.tight_layout()
        st.pyplot(fig2)

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        st.markdown('<div class="section-header">Company Wise Flight Market Share</div>', unsafe_allow_html=True)
        company_counts = flight_bookings['company'].value_counts().head(6)
        fig3, ax3 = plt.subplots(figsize=(6, 3.2), facecolor=chart_bg)
        wedges, texts, autotexts = ax3.pie(
            company_counts.values,
            labels=[label[:12] for label in company_counts.index],
            autopct='%1.0f%%',
            colors=[accent, blue, green, sand, rose, taupe],
            startangle=90,
            pctdistance=0.78,
            wedgeprops={'edgecolor': chart_bg, 'linewidth': 2}
        )
        for text in [*texts, *autotexts]:
            text.set_color('#f4f7f6')
            text.set_fontsize(8)
        ax3.set_facecolor(chart_bg)
        plt.tight_layout()
        st.pyplot(fig3)

    with row2_col2:
        st.markdown('<div class="section-header">Cabin Preference by Age</div>', unsafe_allow_html=True)
        cabin_age = pd.crosstab(flight_bookings['age_group'], flight_bookings['cabin_label']).reindex(AGE_LABELS)
        cabin_age = cabin_age.reindex(columns=['Economy', 'Premium', 'First Class']).fillna(0)
        cabin_age_pct = cabin_age.div(cabin_age.sum(axis=1), axis=0).fillna(0) * 100
        fig4, ax4 = plt.subplots(figsize=(6, 3.2), facecolor=chart_bg)
        x = range(len(cabin_age_pct.index))
        width = 0.24
        for offset, col, color in zip([-width, 0, width], ['Economy', 'Premium', 'First Class'], [blue, green, accent]):
            values = cabin_age_pct[col].values
            bars = ax4.bar([i + offset for i in x], values, width=width, color=color, alpha=0.95, label=col)
            for bar, value in zip(bars, values):
                if value >= 24:
                    ax4.text(bar.get_x() + bar.get_width()/2, value + 1.2, f"{value:.0f}", ha='center', color='#f4f7f6', fontsize=7, clip_on=True)
        ax4.set_xticks(list(x))
        ax4.set_xticklabels(cabin_age_pct.index.astype(str))
        ax4.set_ylim(0, max(60, cabin_age_pct.max().max() * 1.18))
        ax4.set_ylabel('Share')
        ax4.legend(loc='upper right', frameon=False, labelcolor=muted, fontsize=8)
        style_ax(ax4)
        plt.tight_layout()
        st.pyplot(fig4)

    row3_col1, row3_col2 = st.columns(2)
    with row3_col1:
        st.markdown('<div class="section-header">Flight Demand by Age & Gender</div>', unsafe_allow_html=True)
        flight_heat = pd.crosstab(flight_gender_bookings['age_group'], flight_gender_bookings['gender_clean']).reindex(AGE_LABELS)
        flight_heat = flight_heat.reindex(columns=['Female', 'Male']).fillna(0)
        flight_pct = flight_heat.div(flight_heat.sum(axis=1), axis=0).fillna(0) * 100
        fig5, ax5 = plt.subplots(figsize=(6, 3.2), facecolor=chart_bg)
        x = range(len(flight_pct.index))
        width = 0.32
        for offset, col, color in zip([-width / 2, width / 2], ['Female', 'Male'], [rose, blue]):
            values = flight_pct[col].values
            bars = ax5.bar([i + offset for i in x], values, width=width, color=color, alpha=0.92, label=col)
            for bar, value in zip(bars, values):
                if value >= 24:
                    ax5.text(bar.get_x() + bar.get_width()/2, value + 1.2, f"{value:.0f}", ha='center', color='#f4f7f6', fontsize=7, clip_on=True)
        ax5.set_xticks(list(x))
        ax5.set_xticklabels(flight_pct.index.astype(str))
        ax5.set_ylim(0, max(60, flight_pct.max().max() * 1.18))
        ax5.set_ylabel('Share')
        ax5.legend(loc='upper right', frameon=False, labelcolor=muted, fontsize=8)
        style_ax(ax5)
        plt.tight_layout()
        st.pyplot(fig5)

    with row3_col2:
        st.markdown('<div class="section-header">Hotel Demand by Age & Gender</div>', unsafe_allow_html=True)
        hotel_heat = pd.crosstab(hotel_gender_bookings['age_group'], hotel_gender_bookings['gender_clean']).reindex(AGE_LABELS)
        hotel_heat = hotel_heat.reindex(columns=['Female', 'Male']).fillna(0)
        hotel_pct = hotel_heat.div(hotel_heat.sum(axis=1), axis=0).fillna(0) * 100
        fig6, ax6 = plt.subplots(figsize=(6, 3.2), facecolor=chart_bg)
        x = range(len(hotel_pct.index))
        width = 0.32
        for offset, col, color in zip([-width / 2, width / 2], ['Female', 'Male'], [rose, blue]):
            values = hotel_pct[col].values
            bars = ax6.bar([i + offset for i in x], values, width=width, color=color, alpha=0.92, label=col)
            for bar, value in zip(bars, values):
                if value >= 24:
                    ax6.text(bar.get_x() + bar.get_width()/2, value + 1.2, f"{value:.0f}", ha='center', color='#f4f7f6', fontsize=7, clip_on=True)
        ax6.set_xticks(list(x))
        ax6.set_xticklabels(hotel_pct.index.astype(str))
        ax6.set_ylim(0, max(60, hotel_pct.max().max() * 1.18))
        ax6.set_ylabel('Share')
        ax6.legend(loc='upper right', frameon=False, labelcolor=muted, fontsize=8)
        style_ax(ax6)
        plt.tight_layout()
        st.pyplot(fig6)

    row4_col1, row4_col2 = st.columns(2)
    with row4_col1:
        st.markdown('<div class="section-header">Hotel Star Mix (Price Inferred)</div>', unsafe_allow_html=True)
        tier_counts = hotel_bookings['hotel_tier'].value_counts().reindex(['2-3 Star', '4 Star', '5 Star']).fillna(0)
        fig7, ax7 = plt.subplots(figsize=(6, 3), facecolor=chart_bg)
        tier_pct = tier_counts / tier_counts.sum() * 100
        vertical_bar(ax7, tier_pct.index, tier_pct.values, [blue, green, accent], percent=True)
        ax7.set_ylabel('Share')
        style_ax(ax7)
        plt.tight_layout()
        st.pyplot(fig7)

    with row4_col2:
        st.markdown('<div class="section-header">Hotel Trip Style Mix</div>', unsafe_allow_html=True)
        style_counts = hotel_bookings['trip_style'].value_counts().reindex(['Beach', 'Business', 'Leisure']).fillna(0)
        fig8, ax8 = plt.subplots(figsize=(6, 3), facecolor=chart_bg)
        style_pct = style_counts / style_counts.sum() * 100
        style_pct = style_pct.sort_values(ascending=False)
        vertical_bar(ax8, style_pct.index, style_pct.values, [green, sand, blue], percent=True)
        ax8.set_xlabel('Trip style')
        ax8.set_ylabel('Share')
        style_ax(ax8)
        plt.tight_layout()
        st.pyplot(fig8)

# ════════════════════════════════════════
# PAGE 2: FLIGHT PRICE PREDICTOR
# ════════════════════════════════════════
elif page == "Flight Atelier":
    st.markdown("# Flight Atelier")
    st.markdown("<p style='color:#a9a49a'>Curated fare estimates with route distance, timing, and private deal logic</p>", unsafe_allow_html=True)
    st.markdown("---")

    today = date.today()
    default_date = today
    min_date = today
    max_date = date(2028, 12, 31)

    col1, col2 = st.columns(2)
    with col1:
        from_city   = st.selectbox("Leaving from", sorted(flights['from'].unique()))
        flight_type = st.selectbox("Cabin", flights['flightType'].unique())
        travel_date = st.date_input("Travel date", value=default_date, min_value=min_date, max_value=max_date)

    with col2:
        destination_options = sorted(flights.loc[flights['from'] == from_city, 'to'].unique())
        to_city     = st.selectbox("Going to", destination_options)
        agency      = st.selectbox("Travel partner", flights['agency'].unique())
        departure_time = st.time_input("Departure time", value=pd.Timestamp("09:00").time())

    route_data = flights[(flights['from'] == from_city) & (flights['to'] == to_city)]
    route_distance = float(route_data['distance'].median()) if not route_data.empty else 0.0
    route_duration = float(route_data['time'].median()) if not route_data.empty else 0.0

    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{route_distance:,.0f}</div><div class="metric-lbl">Route Distance (km)</div></div>', unsafe_allow_html=True)
    with r2:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{route_duration:.2f}</div><div class="metric-lbl">Typical Flight Time (hrs)</div></div>', unsafe_allow_html=True)
    with r3:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{departure_time.strftime("%H:%M")}</div><div class="metric-lbl">Selected Timing</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔍 Predict Flight Price"):
        if route_data.empty:
            st.error("No historical route data found for the selected origin and destination.")
            st.stop()

        travel_ts = pd.Timestamp(travel_date)
        features = pd.DataFrame([{
            'from': le_from.transform([from_city])[0],
            'to': le_to.transform([to_city])[0],
            'flightType': le_ftype.transform([flight_type])[0],
            'time': route_duration,
            'distance': route_distance,
            'agency': le_agency.transform([agency])[0],
            'month': travel_ts.month,
            'dayofweek': travel_ts.dayofweek
        }])
        price = flight_model.predict(features)[0]
        discount = flight_deal_percent(travel_ts, departure_time, agency)
        deal_price = price * (1 - discount / 100)
        saved_flight = {
            'type': 'Flight',
            'title': f"{from_city} to {to_city}",
            'details': f"{flight_type} · {agency} · {travel_ts:%b %d, %Y} · {departure_time.strftime('%H:%M')}",
            'base_price': round(float(price), 2),
            'deal_price': round(float(deal_price), 2),
            'discount': discount,
            'distance': round(route_distance, 2)
        }
        st.markdown(f"""
        <div class="result-box">
            <div style='font-size:13px; color:#8b949e; text-transform:uppercase; letter-spacing:1px'>Predicted Price</div>
            <div class="result-price">{format_money(deal_price, currency)}</div>
            <div style='color:#ffa657; margin-top:6px; font-weight:700'>{discount}% deal applied · original {format_money(price, currency)}</div>
            <div style='color:#8b949e; margin-top:8px'>{from_city} → {to_city} · {route_distance:,.0f} km · {route_duration:.2f} hrs · {travel_ts:%b %d, %Y} · {departure_time.strftime("%H:%M")}</div>
        </div>
        """, unsafe_allow_html=True)
        if active_profile():
            if st.button("Save Flight Result"):
                save_user_result(saved_flight)
                st.success("Saved to your account.")
        else:
            st.info("Log in or create a profile to save this flight result.")

# ════════════════════════════════════════
# PAGE 3: HOTEL RECOMMENDER
# ════════════════════════════════════════
elif page == "Hotel Concierge":
    st.markdown("# Hotel Concierge")
    st.markdown("<p style='color:#a9a49a'>Personalized stays shaped by member profile, budget, and holiday preference</p>", unsafe_allow_html=True)
    st.markdown("---")

    profile = active_profile()
    if not profile:
        st.warning("Create a profile or log in to unlock personalized hotel recommendations.")
        st.stop()

    preferred_places = [
        place for place in PREFERENCE_DESTINATIONS.get(profile['preference'], [])
        if place in set(merged['place'].unique())
    ]
    other_places = [
        place for place in sorted(merged['place'].unique())
        if place not in preferred_places
    ]
    place_options = preferred_places + other_places

    col1, col2 = st.columns(2)
    with col1:
        place   = st.selectbox("Where are you staying?", place_options)
        days    = st.number_input("Nights", min_value=1, max_value=30, value=3)
    with col2:
        budget_display = st.number_input(
            f"Nightly budget ({currency})",
            min_value=float(currency_amount(50, currency)),
            max_value=float(currency_amount(1000, currency)),
            value=float(currency_amount(300, currency)),
            step=float(max(1, round(currency_amount(10, currency), 2)))
        )
        price = budget_display / CURRENCY_RATES[currency]['rate']
        st.markdown(f"""
        <div class="profile-box">
            <div style='font-size:12px; color:#8b949e'>Using Profile</div>
            <div style='font-weight:800; color:#e6edf3'>{profile['display_name']} · Age {profile['age']}</div>
            <div style='color:#8b949e; font-size:12px'>{profile['company']} · {profile['preference']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🏨 Get Hotel Recommendation"):
        try:
            gender = profile['gender']
            age = profile['age']
            company = profile['company']
            features = pd.DataFrame([{
                'place_enc': le_place.transform([place])[0],
                'days': days,
                'price': price,
                'gender_enc': le_gender_h.transform([gender])[0],
                'age': age,
                'comp_enc': le_comp_h.transform([company])[0]
            }])
            pred = hotel_model.predict(features)[0]
            hotel_name = le_hotel.inverse_transform([pred])[0]

            # Hotel stats
            hotel_data = hotels[hotels['name'] == hotel_name]
            avg_price  = hotel_data['price'].mean()
            avg_days   = hotel_data['days'].mean()
            total_bookings = len(hotel_data)
            discount = hotel_deal_percent(days, profile['preference'], place)
            deal_price = avg_price * (1 - discount / 100)
            saved_hotel = {
                'type': 'Hotel',
                'title': hotel_name,
                'details': f"{place} · {days} nights · {profile['preference']}",
                'base_price': round(float(avg_price), 2),
                'deal_price': round(float(deal_price), 2),
                'discount': discount,
                'distance': None
            }

            st.markdown(f"""
            <div class="result-box">
                <div style='font-size:13px; color:#8b949e; text-transform:uppercase; letter-spacing:1px'>Recommended Hotel</div>
                <div style='font-size:40px; font-weight:800; color:#3fb950; margin:12px 0'>🏨 {hotel_name}</div>
                <div style='color:#ffa657; font-weight:700'>{discount}% member deal · est. {format_money(deal_price, currency)}/night</div>
                <div style='color:#8b949e; margin-top:8px'>{place} · {days} nights · Budget {format_money(price, currency)}/night · {profile['preference']}</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f'<div class="metric-card"><div class="metric-val">{format_money(avg_price, currency)}</div><div class="metric-lbl">Avg Price/Night</div></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-card"><div class="metric-val">{avg_days:.1f}</div><div class="metric-lbl">Avg Stay (days)</div></div>', unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="metric-card"><div class="metric-val">{total_bookings}</div><div class="metric-lbl">Total Bookings</div></div>', unsafe_allow_html=True)
            if st.button("Save Hotel Result"):
                save_user_result(saved_hotel)
                st.success("Saved to your account.")

        except Exception as e:
            st.error(f"Error: {e}")

# ════════════════════════════════════════
# PAGE 4: ACCOUNT & SAVED TRIPS
# ════════════════════════════════════════
elif page == "Private Vault":
    st.markdown("# Private Vault")
    st.markdown("<p style='color:#a9a49a'>Your profile, preferences, and saved recommendations</p>", unsafe_allow_html=True)
    st.markdown("---")

    profile = active_profile()
    if not profile:
        st.warning("Log in or create a profile from the sidebar to see saved results.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{profile["age"]}</div><div class="metric-lbl">Age</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{profile["gender"].title()}</div><div class="metric-lbl">Profile Gender</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{currency}</div><div class="metric-lbl">Currency</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{len(profile.get("saved_results", []))}</div><div class="metric-lbl">Saved Results</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Profile Preference</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="profile-box">
        <div style='font-size:22px; font-weight:800; color:#e6edf3'>{profile['display_name']}</div>
        <div style='color:#8b949e; margin-top:6px'>{profile['company']} · {profile['preference']}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Saved Recommendations</div>', unsafe_allow_html=True)
    saved_results = profile.get('saved_results', [])
    if not saved_results:
        st.info("No saved results yet. Save a flight or hotel recommendation to build your trip shortlist.")
    else:
        for item in saved_results:
            base_price = item.get('base_price', 0)
            deal_price = item.get('deal_price', base_price)
            discount = item.get('discount', 0)
            st.markdown(f"""
            <div class="deal-card">
                <div style='font-size:12px; color:#8b949e; text-transform:uppercase'>{item.get('type', 'Trip')}</div>
                <div class="deal-val">{item.get('title', 'Saved Recommendation')}</div>
                <div style='color:#e6edf3; margin-top:6px'>{format_money(deal_price, currency)} · {discount}% deal</div>
                <div style='color:#8b949e; margin-top:6px'>Original {format_money(base_price, currency)} · {item.get('details', '')}</div>
            </div>
            <br>
            """, unsafe_allow_html=True)
