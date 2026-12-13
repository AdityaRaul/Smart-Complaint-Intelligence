import re
from collections import Counter
from textwrap import dedent

import nltk
import pandas as pd
import plotly.express as px
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ---------------------------------------------------------
# 1. PAGE CONFIG & NLP RESOURCE LOADING
# ---------------------------------------------------------
st.set_page_config(
    page_title="Smart Complaint Intelligence | NLP Triage System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_nlp_resources():
    try:
        base_stops = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        base_stops = set(stopwords.words("english"))

    try:
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("testing")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        lemmatizer = WordNetLemmatizer()

    noise_words = {
        "keep", "keeps", "every", "time", "try", "trying", "tried",
        "please", "kindly", "morning", "evening", "today", "yesterday",
        "line", "three", "two", "one", "also", "still", "get", "got",
        "would", "could", "really", "very", "much", "even", "make"
    }
    return base_stops.union(noise_words), lemmatizer


stop_words, lemmatizer = load_nlp_resources()

# ---------------------------------------------------------
# 2. MODERN SAAS DASHBOARD STYLING (CSS)
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Soft Slate Canvas Background */
    .stApp {
        background-color: #f1f5f9;
    }

    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }

    /* Primary Button Override (Cohesive Royal Blue instead of default Red) */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        border: none;
        color: #ffffff;
        font-weight: 600;
        padding: 0.65rem 1.25rem;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%);
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.35);
        transform: translateY(-1px);
    }

    /* Tab Bar Styling */
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.95rem;
        color: #475569;
        padding: 0.6rem 1.2rem;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #2563eb !important;
        border-bottom-color: #2563eb !important;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1d4ed8 100%);
        padding: 2.1rem 2.4rem;
        border-radius: 18px;
        color: #ffffff;
        margin-bottom: 1.5rem;
        box-shadow: 0 12px 28px -6px rgba(15, 23, 42, 0.22);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(59, 130, 246, 0.25);
        border: 1px solid rgba(147, 197, 253, 0.45);
        color: #93c5fd;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 0.7rem;
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.025em;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #cbd5e1;
        margin-top: 0.45rem;
        margin-bottom: 0;
    }

    /* Section Headers */
    .section-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #0f172a;
        margin: 1.4rem 0 0.8rem 0;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Elevated White Cards */
    .result-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        height: 100%;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .result-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
    }
    .result-label {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        margin-bottom: 0.45rem;
    }
    .result-value {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0f172a;
    }

    /* Batch KPI Metric Cards with Top Accent Border */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }
    .kpi-blue { border-top: 4px solid #2563eb; }
    .kpi-red { border-top: 4px solid #dc2626; }
    .kpi-amber { border-top: 4px solid #f59e0b; }
    .kpi-green { border-top: 4px solid #16a34a; }

    .kpi-title {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.35rem;
    }
    .kpi-number {
        font-size: 2rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.1;
    }

    /* Priority Pill Badges */
    .badge-high {
        display: inline-block;
        background: #fef2f2;
        color: #dc2626;
        border: 1px solid #fecaca;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.92rem;
        font-weight: 700;
    }
    .badge-medium {
        display: inline-block;
        background: #fffbeb;
        color: #d97706;
        border: 1px solid #fde68a;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.92rem;
        font-weight: 700;
    }
    .badge-low {
        display: inline-block;
        background: #f0fdf4;
        color: #16a34a;
        border: 1px solid #bbf7d0;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.92rem;
        font-weight: 700;
    }

    /* Keyword Pills */
    .keyword-container {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 6px 0 16px 0;
    }
    .keyword-tag {
        display: inline-flex;
        align-items: center;
        background: #ffffff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
        box-shadow: 0 1px 3px rgba(37, 99, 235, 0.08);
        font-weight: 600;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.86rem;
    }

    /* Executive Summary Card */
    .summary-box {
        background: #ffffff;
        border-left: 5px solid #2563eb;
        border-top: 1px solid #e2e8f0;
        border-right: 1px solid #e2e8f0;
        border-bottom: 1px solid #e2e8f0;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        padding: 1.35rem 1.6rem;
        border-radius: 14px;
        line-height: 1.75;
        color: #1e293b;
        font-size: 0.98rem;
    }

    /* File Uploader & Text Area Polish */
    [data-testid="stFileUploader"] {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 14px;
        border: 1px solid #e2e8f0;
    }
    textarea {
        background-color: #ffffff !important;
        border-radius: 12px !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# 3. DOMAIN LEXICONS & ROUTING RULES
# ---------------------------------------------------------
CATEGORY_KEYWORDS = {
    "🚚 Delivery Issue": [
        "delivery", "deliver", "delivered", "shipping", "shipment", "courier",
        "tracking", "parcel", "package", "dispatch", "delay", "delayed", "late"
    ],
    "💳 Payment Issue": [
        "payment", "paid", "pay", "transaction", "debit", "credit", "card",
        "upi", "bank", "charged", "deducted", "billing", "invoice"
    ],
    "💰 Refund Issue": [
        "refund", "refunded", "return", "returned", "money back", "cashback", "reimbursement"
    ],
    "📦 Product Issue": [
        "product", "item", "damaged", "broken", "defective", "wrong product",
        "wrong item", "quality", "missing", "replacement"
    ],
    "🛠 Technical Issue": [
        "error", "bug", "crash", "crashing", "crashed", "website", "application",
        "app", "login", "password", "server", "technical", "software",
        "not working", "doesnt work", "failed", "freeze", "frozen"
    ],
    "👨‍💼 Customer Service": [
        "support", "customer service", "agent", "representative", "staff",
        "response", "respond", "call", "email", "help", "contact", "disconnected"
    ],
    "🔒 Security Issue": [
        "fraud", "scam", "hacked", "hack", "stolen", "security",
        "unauthorized", "account hacked", "suspicious", "breach"
    ]
}

DEPARTMENT_MAP = {
    "🚚 Delivery Issue": "🚚 Logistics Team",
    "💳 Payment Issue": "💳 Finance & Payments",
    "💰 Refund Issue": "💰 Refunds & Finance",
    "📦 Product Issue": "📦 Product & Returns",
    "🛠 Technical Issue": "🛠 Technical Support",
    "👨‍💼 Customer Service": "👨‍💼 Customer Support",
    "🔒 Security Issue": "🔒 Security Team",
    "❓ Other Complaint": "👨‍💼 Customer Support"
}

POSITIVE_WORDS = {
    "good", "great", "excellent", "happy", "satisfied", "helpful",
    "amazing", "awesome", "perfect", "love", "resolved", "quick",
    "fast", "thanks", "thank", "smooth", "wonderful", "clean"
}

NEGATIVE_WORDS = {
    "bad", "worst", "terrible", "poor", "angry", "hate", "disappointed",
    "disappointing", "delay", "delayed", "late", "problem", "issue",
    "failed", "failure", "broken", "wrong", "fraud", "scam", "unhappy",
    "annoyed", "frustrated", "refund", "complaint", "never", "not",
    "unable", "cancel", "crash", "crashing", "crashed", "bug", "error",
    "frozen", "disconnected", "missing", "damaged", "defective", "stolen"
}

HIGH_PRIORITY_WORDS = [
    "fraud", "scam", "hacked", "stolen", "security", "unauthorized",
    "emergency", "urgent", "immediately", "danger", "account hacked",
    "multiple days", "many days", "15 days", "20 days", "30 days",
    "charged twice", "twice charged", "money deducted twice", "disputing",
    "crashing", "crashed", "crash", "data loss", "breach"
]

MEDIUM_PRIORITY_WORDS = [
    "delay", "delayed", "late", "problem", "issue", "broken", "bug",
    "error", "refund", "not working", "doesnt work", "wrong product",
    "damaged", "missing", "failed", "disconnected", "frozen", "slow"
]

# ---------------------------------------------------------
# 4. CORE NLP & CLASSIFICATION PIPELINE
# ---------------------------------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text):
    return re.findall(r"\b[a-zA-Z]+\b", text.lower())

def remove_stopwords(tokens):
    return [word for word in tokens if word not in stop_words and len(word) > 2]

def lemmatize_words(tokens):
    return [lemmatizer.lemmatize(word) for word in tokens]

def extract_keywords(tokens, number=8):
    valid_words = [
        word for word in tokens
        if word.isalpha() and word not in stop_words and len(word) > 2
    ]
    return Counter(valid_words).most_common(number)

def count_sentences(text):
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    return max(1, len(sentences)) if text.strip() else 0

def phrase_in_text(phrase, text):
    pattern = r"\b" + re.escape(phrase) + r"\b"
    return bool(re.search(pattern, text))

def analyze_sentiment(raw_tokens):
    positive_score = sum(1 for w in raw_tokens if w in POSITIVE_WORDS)
    negative_score = sum(
        1 for w in raw_tokens
        if w in NEGATIVE_WORDS or lemmatizer.lemmatize(w) in NEGATIVE_WORDS
    )
    score = positive_score - negative_score
    if score > 0:
        return "Positive", "😊", positive_score, negative_score
    elif score < 0:
        return "Negative", "😡", positive_score, negative_score
    return "Neutral", "😐", positive_score, negative_score

def detect_category(cleaned_text):
    scores = {}
    for category, keywords in CATEGORY_KEYWORDS.items():
        scores[category] = sum(1 for kw in keywords if phrase_in_text(kw, cleaned_text))

    best_category = max(scores, key=scores.get)
    if scores[best_category] == 0:
        return "❓ Other Complaint", scores
    return best_category, scores

def detect_priority(cleaned_text, sentiment, negative_score):
    high_hits = sum(1 for kw in HIGH_PRIORITY_WORDS if phrase_in_text(kw, cleaned_text))
    medium_hits = sum(1 for kw in MEDIUM_PRIORITY_WORDS if phrase_in_text(kw, cleaned_text))

    if high_hits > 0:
        return "HIGH"
    if medium_hits > 0 and (sentiment == "Negative" or negative_score >= 2):
        return "HIGH"
    if medium_hits > 0 or sentiment == "Negative":
        return "MEDIUM"
    return "LOW"

def priority_badge_html(priority):
    if priority == "HIGH":
        return '<span class="badge-high">🔴 HIGH</span>'
    if priority == "MEDIUM":
        return '<span class="badge-medium">🟠 MEDIUM</span>'
    return '<span class="badge-low">🟢 LOW</span>'

def suggested_action(category):
    actions = {
        "🚚 Delivery Issue": "Check shipment tracking ID and escalate delayed parcels to the Logistics Team.",
        "💳 Payment Issue": "Verify gateway transaction logs and duplicate charge status with Finance.",
        "💰 Refund Issue": "Audit return receipt status and expedite refund settlement.",
        "📦 Product Issue": "Initiate product quality inspection and trigger a replacement order.",
        "🛠 Technical Issue": "Escalate crash logs and device OS details to Engineering / Tech Support.",
        "👨‍💼 Customer Service": "Assign to a Senior Support Lead for immediate customer callback.",
        "🔒 Security Issue": "Freeze affected account session and escalate immediately to InfoSec.",
        "❓ Other Complaint": "Perform manual triage and route to the appropriate operations queue."
    }
    return actions.get(category, "Review the complaint manually.")

def analyze_complaint(complaint):
    complaint = str(complaint)
    cleaned = clean_text(complaint)
    tokens = tokenize(cleaned)
    filtered_tokens = remove_stopwords(tokens)
    lemmatized_tokens = lemmatize_words(filtered_tokens)
    keywords = extract_keywords(lemmatized_tokens)
    sentiment, sentiment_emoji, pos_score, neg_score = analyze_sentiment(tokens)
    category, category_scores = detect_category(cleaned)
    priority = detect_priority(cleaned, sentiment, neg_score)
    department = DEPARTMENT_MAP.get(category, "👨‍💼 Customer Support")
    action = suggested_action(category)

    return {
        "Category": category,
        "Sentiment": f"{sentiment_emoji} {sentiment}",
        "Priority": priority,
        "Department": department,
        "Keywords": ", ".join([word for word, _ in keywords]),
        "Positive Words": pos_score,
        "Negative Words": neg_score,
        "Word Count": len(tokens),
        "Sentence Count": count_sentences(complaint),
        "Suggested Action": action,
        "Category Scores": category_scores
    }

def find_complaint_column(df):
    possible_names = [
        "complaint", "complaints", "customer_complaint", "customer complaint",
        "description", "issue", "feedback", "message", "text", "comment"
    ]
    normalized = {str(col).strip().lower(): col for col in df.columns}
    for name in possible_names:
        if name in normalized:
            return normalized[name]
    for col in df.columns:
        if any(k in str(col).lower() for k in ["complaint", "description", "feedback", "message", "comment", "issue"]):
            return col
    return None

def generate_manager_summary(df):
    total = len(df)
    high = int((df["Priority"] == "HIGH").sum())
    medium = int((df["Priority"] == "MEDIUM").sum())
    low = int((df["Priority"] == "LOW").sum())

    top_category = df["Category"].value_counts().index[0]
    top_category_count = int(df["Category"].value_counts().iloc[0])
    top_department = df["Department"].value_counts().index[0]
    top_department_count = int(df["Department"].value_counts().iloc[0])
    high_pct = round((high / total) * 100, 1) if total > 0 else 0

    return dedent(f"""
        <div class="summary-box">
            <div style="font-size: 1.05rem; font-weight: 700; color: #0f172a; margin-bottom: 6px;">
                📋 Executive Triage Summary
            </div>
            Analyzed <strong>{total:,} customer complaints</strong> across active support channels.<br>
            • 🔴 <strong>{high:,} complaints ({high_pct}%)</strong> require immediate SLA escalation.<br>
            • 🟠 <strong>{medium:,} complaints</strong> are queued as medium priority.<br>
            • 🟢 <strong>{low:,} complaints</strong> are low priority.<br>
            • <strong>Primary Issue Driver:</strong> {top_category} ({top_category_count:,} tickets), routing highest volume to <strong>{top_department}</strong> ({top_department_count:,} tickets).
        </div>
    """)

# ---------------------------------------------------------
# 5. SIDEBAR (PORTFOLIO CONTEXT & QUICK PRESETS)
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧠 System Architecture")
    st.caption(
        "Automated NLP triage engine that classifies customer tickets, "
        "scores urgency using severity-aware sentiment heuristics, and routes "
        "issues to operational teams."
    )
    st.markdown("**Pipeline Stages:**")
    st.markdown(
        "1. Regex Normalization & Tokenization\n"
        "2. Stopword Filtering & WordNet Lemmatization\n"
        "3. Domain Lexicon Scoring\n"
        "4. Severity-Weighted Priority Triage"
    )
    st.divider()
    st.markdown("### ⚡ Quick Demo Presets")
    st.caption("Select a sample to populate the Single Complaint tab:")

    sample_options = {
        "Custom Input": "",
        "💳 Duplicate Charge (High)": "I was charged twice for my subscription ($99) this morning and your support line disconnected me three times. Refund the duplicate charge immediately or I am disputing it with my bank.",
        "🛠 App Crash Bug (High)": "The mobile app keeps crashing every time I try to upload a PDF invoice on Android 15. Please fix this bug.",
        "🚚 Delayed Delivery (Medium)": "My parcel has been stuck in transit for 4 days past the expected delivery date.",
        "✨ Feature Suggestion (Low)": "Your new dashboard layout looks clean, though it would be nice to have a dark mode toggle in settings."
    }
    selected_preset = st.selectbox("Choose test case:", list(sample_options.keys()))

# ---------------------------------------------------------
# 6. MAIN HERO HEADER & TABS
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">NLP Decision Intelligence Engine</div>
        <h1 class="hero-title">📩 Smart Complaint Intelligence</h1>
        <p class="hero-subtitle">Automated Ticket Classification, Severity Triage & Department Routing</p>
    </div>
    """,
    unsafe_allow_html=True
)

tab1, tab2 = st.tabs(["📩 Analyze Single Complaint", "📊 Batch File Analytics"])

# ---------------------------------------------------------
# TAB 1: SINGLE COMPLAINT ANALYSIS
# ---------------------------------------------------------
with tab1:
    st.markdown('<div class="section-title">📝 Customer Ticket Input</div>', unsafe_allow_html=True)

    default_text = sample_options[selected_preset]
    complaint = st.text_area(
        "Enter or paste a customer complaint below:",
        value=default_text,
        height=135,
        placeholder="Example: I returned my laptop 15 days ago but still haven't received my refund..."
    )

    analyze_button = st.button("🔍 Run NLP Analysis", type="primary", use_container_width=True)

    if analyze_button:
        if not complaint.strip():
            st.warning("⚠️ Please enter a customer complaint or select a demo preset from the sidebar.")
        else:
            result = analyze_complaint(complaint)
            st.divider()

            st.markdown('<div class="section-title">🎯 Triage & Routing Decision</div>', unsafe_allow_html=True)
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.markdown(
                    f'<div class="result-card"><div class="result-label">Category</div><div class="result-value">{result["Category"]}</div></div>',
                    unsafe_allow_html=True
                )
            with col2:
                st.markdown(
                    f'<div class="result-card"><div class="result-label">Sentiment</div><div class="result-value">{result["Sentiment"]}</div></div>',
                    unsafe_allow_html=True
                )
            with col3:
                st.markdown(
                    f'<div class="result-card"><div class="result-label">Urgency Priority</div><div class="result-value">{priority_badge_html(result["Priority"])}</div></div>',
                    unsafe_allow_html=True
                )
            with col4:
                st.markdown(
                    f'<div class="result-card"><div class="result-label">Assigned Team</div><div class="result-value">{result["Department"]}</div></div>',
                    unsafe_allow_html=True
                )

            st.markdown('<div class="section-title">💡 Recommended Action</div>', unsafe_allow_html=True)
            st.success(result["Suggested Action"])

            left_col, right_col = st.columns([1.15, 1])

            with left_col:
                st.markdown('<div class="section-title">🔑 Extracted Keyphrases</div>', unsafe_allow_html=True)
                keyword_list = [w.strip() for w in result["Keywords"].split(",") if w.strip()]
                if keyword_list:
                    keyword_html = "".join(f'<span class="keyword-tag">{word}</span>' for word in keyword_list)
                    st.markdown(f'<div class="keyword-container">{keyword_html}</div>', unsafe_allow_html=True)
                else:
                    st.caption("No distinct domain keywords extracted.")

                st.markdown('<div class="section-title">📈 Linguistic Metrics</div>', unsafe_allow_html=True)
                s1, s2, s3 = st.columns(3)
                with s1:
                    st.markdown(f'<div class="kpi-card kpi-blue"><div class="kpi-title">Words</div><div class="kpi-number">{result["Word Count"]}</div></div>', unsafe_allow_html=True)
                with s2:
                    st.markdown(f'<div class="kpi-card kpi-amber"><div class="kpi-title">Sentences</div><div class="kpi-number">{result["Sentence Count"]}</div></div>', unsafe_allow_html=True)
                with s3:
                    st.markdown(f'<div class="kpi-card kpi-red"><div class="kpi-title">Neg. Signals</div><div class="kpi-number">{result["Negative Words"]}</div></div>', unsafe_allow_html=True)

            with right_col:
                st.markdown('<div class="section-title">📊 Category Signal Match</div>', unsafe_allow_html=True)
                score_df = pd.DataFrame(
                    list(result["Category Scores"].items()),
                    columns=["Category", "Matched Signals"]
                ).sort_values("Matched Signals", ascending=True)

                fig = px.bar(
                    score_df,
                    x="Matched Signals",
                    y="Category",
                    orientation="h",
                    color="Matched Signals",
                    color_continuous_scale="Blues"
                )
                fig.update_layout(
                    height=265,
                    margin=dict(l=10, r=15, t=15, b=10),
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    coloraxis_showscale=False,
                    xaxis=dict(dtick=1, gridcolor="#f1f5f9"),
                    yaxis=dict(title="")
                )
                st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# TAB 2: BATCH FILE ANALYSIS
# ---------------------------------------------------------
with tab2:
    st.markdown('<div class="section-title">📂 Upload Support Ticket Dataset</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload a CSV or Excel (.xlsx) file containing customer complaints",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:
        try:
            uploaded_df = (
                pd.read_csv(uploaded_file)
                if uploaded_file.name.lower().endswith(".csv")
                else pd.read_excel(uploaded_file)
            )

            with st.expander("👀 Preview Uploaded Dataset", expanded=False):
                st.dataframe(uploaded_df.head(5), use_container_width=True)

            complaint_column = find_complaint_column(uploaded_df)

            if complaint_column is None:
                st.error(
                    "Could not detect a complaint text column. Please rename your text column to "
                    "`Complaint`, `Description`, `Feedback`, `Message`, or `Issue`."
                )
            else:
                valid_complaints = uploaded_df[complaint_column].dropna().astype(str)
                valid_complaints = valid_complaints[valid_complaints.str.strip() != ""]

                if valid_complaints.empty:
                    st.warning("The detected complaint column contains no valid text rows.")
                else:
                    if st.button("🚀 Analyze All Complaints", type="primary", use_container_width=True):
                        with st.spinner(f"Running NLP triage on {len(valid_complaints):,} complaints..."):
                            analysis_results = [analyze_complaint(c) for c in valid_complaints]
                            results_df = pd.DataFrame(analysis_results)
                            results_df.insert(0, "Original Complaint", valid_complaints.reset_index(drop=True))
                            st.session_state["complaint_results_df"] = results_df

                    if "complaint_results_df" in st.session_state:
                        results_df = st.session_state["complaint_results_df"]
                        st.divider()

                        total_complaints = len(results_df)
                        high_count = int((results_df["Priority"] == "HIGH").sum())
                        medium_count = int((results_df["Priority"] == "MEDIUM").sum())
                        low_count = int((results_df["Priority"] == "LOW").sum())

                        # Styled KPI Cards
                        m1, m2, m3, m4 = st.columns(4)
                        with m1:
                            st.markdown(f'<div class="kpi-card kpi-blue"><div class="kpi-title">Total Tickets</div><div class="kpi-number">{total_complaints:,}</div></div>', unsafe_allow_html=True)
                        with m2:
                            st.markdown(f'<div class="kpi-card kpi-red"><div class="kpi-title">🔴 High Priority</div><div class="kpi-number">{high_count:,}</div></div>', unsafe_allow_html=True)
                        with m3:
                            st.markdown(f'<div class="kpi-card kpi-amber"><div class="kpi-title">🟠 Medium Priority</div><div class="kpi-number">{medium_count:,}</div></div>', unsafe_allow_html=True)
                        with m4:
                            st.markdown(f'<div class="kpi-card kpi-green"><div class="kpi-title">🟢 Low Priority</div><div class="kpi-number">{low_count:,}</div></div>', unsafe_allow_html=True)

                        st.markdown('<div class="section-title">📋 Management Intelligence Brief</div>', unsafe_allow_html=True)
                        st.markdown(generate_manager_summary(results_df), unsafe_allow_html=True)

                        st.markdown('<div class="section-title">📊 Distribution Analytics</div>', unsafe_allow_html=True)
                        c1, c2 = st.columns(2)

                        with c1:
                            priority_counts = (
                                results_df["Priority"]
                                .value_counts()
                                .reindex(["HIGH", "MEDIUM", "LOW"], fill_value=0)
                                .reset_index()
                            )
                            priority_counts.columns = ["Priority", "Count"]
                            fig_prio = px.bar(
                                priority_counts,
                                x="Priority",
                                y="Count",
                                title="Tickets by Urgency Level",
                                color="Priority",
                                color_discrete_map={"HIGH": "#dc2626", "MEDIUM": "#f59e0b", "LOW": "#16a34a"}
                            )
                            fig_prio.update_layout(
                                showlegend=False,
                                paper_bgcolor="#ffffff",
                                plot_bgcolor="#ffffff",
                                margin=dict(l=20, r=20, t=45, b=20)
                            )
                            st.plotly_chart(fig_prio, use_container_width=True)

                        with c2:
                            cat_counts = results_df["Category"].value_counts().reset_index()
                            cat_counts.columns = ["Category", "Count"]
                            fig_cat = px.bar(
                                cat_counts,
                                x="Category",
                                y="Count",
                                title="Tickets by Issue Category",
                                color="Count",
                                color_continuous_scale="Blues"
                            )
                            fig_cat.update_layout(
                                coloraxis_showscale=False,
                                paper_bgcolor="#ffffff",
                                plot_bgcolor="#ffffff",
                                margin=dict(l=20, r=20, t=45, b=20)
                            )
                            st.plotly_chart(fig_cat, use_container_width=True)

                        st.markdown('<div class="section-title">🧾 Detailed Triage Table</div>', unsafe_allow_html=True)
                        display_cols = [
                            "Original Complaint", "Category", "Sentiment",
                            "Priority", "Department", "Keywords", "Suggested Action"
                        ]
                        st.dataframe(results_df[display_cols], use_container_width=True)

                        csv_data = results_df[display_cols].to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "⬇️ Download Triaged Report (CSV)",
                            data=csv_data,
                            file_name="smart_complaint_triage_report.csv",
                            mime="text/csv",
                            use_container_width=True
                        )

        except Exception as error:
            st.error(f"Unable to process the uploaded file: {error}")