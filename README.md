# 🧠 Smart Complaint Intelligence
### NLP-Based Customer Complaint Classification, Sentiment Analysis & Priority Triage System

## 🌐 Live Demo

🚀 **Try the application:** https://adityaraul-smart-complaint-intelligence-app-zk0why.streamlit.app/

Hosted on Streamlit Community Cloud.

---

## 📌 Project Overview

**Smart Complaint Intelligence** is a Python-based customer support complaint analysis application developed using Streamlit and Natural Language Processing (NLP) techniques.

Customer support teams receive a large volume of complaints through different channels. Manually reviewing, categorizing and prioritizing every complaint can be time-consuming.

This project aims to simplify the initial complaint-triage process by analyzing customer complaint text and automatically generating useful insights, including:

- Complaint category identification
- Customer sentiment detection
- Complaint priority assessment
- Department recommendation
- Important keyword extraction
- Suggested actions for handling complaints
- Batch complaint analysis and reporting

The application provides an interactive dashboard where users can analyze individual complaints or upload multiple complaints through CSV and Excel files.

**Important:** The current implementation uses rule-based classification, keyword matching and dictionary-based sentiment analysis. It does not currently use a trained machine-learning model.

---

## 🎯 Project Objectives

- Automate the initial analysis of customer complaints.
- Identify the nature of customer issues using predefined keywords.
- Determine whether customer feedback expresses positive, negative or neutral sentiment.
- Assign complaint priority based on predefined severity rules.
- Recommend the appropriate department for complaint handling.
- Extract frequently occurring and meaningful keywords.
- Analyze multiple complaints through batch processing.
- Present complaint statistics through interactive visualizations.

---

## ✨ Key Features

### 1. Single Complaint Analysis

Users can enter or paste an individual customer complaint into the application.

The system processes the complaint and displays:

- Detected complaint category
- Customer sentiment
- Assigned priority level
- Recommended department
- Extracted keywords
- Word and sentence statistics
- Suggested action

### 2. Complaint Classification

The application supports seven predefined complaint categories:

| Category | Example keywords |
|---|---|
| Delivery Issue | Delivery, shipping, parcel, tracking, delayed |
| Payment Issue | Payment, transaction, charged, deducted, UPI |
| Refund Issue | Refund, return, cashback, reimbursement |
| Product Issue | Damaged, broken, defective, replacement |
| Technical Issue | Error, bug, crash, login, application |
| Customer Service | Support, agent, representative, response |
| Security Issue | Fraud, scam, hacked, unauthorized, breach |

If no category keyword matches, the complaint is assigned to **Other Complaint**.

Classification is performed using predefined keyword dictionaries and matching rules.

### 3. Sentiment Analysis

The application identifies customer sentiment using predefined positive and negative word dictionaries.

Examples:

**Positive words:**
- Good
- Excellent
- Happy
- Satisfied
- Helpful
- Resolved

**Negative words:**
- Bad
- Terrible
- Disappointed
- Frustrated
- Broken
- Fraud

The sentiment score is calculated as:

`Sentiment Score = Positive Word Count - Negative Word Count`

The resulting sentiment is classified as:

- Positive: Score greater than zero
- Negative: Score less than zero
- Neutral: Score equal to zero

### 4. Priority Detection

Complaints are assigned one of three priority levels.

| Priority | Description |
|---|---|
| HIGH | Contains predefined high-severity signals such as fraud, hacking, unauthorized access or urgent issues. |
| MEDIUM | Contains moderate issue signals or negative sentiment without meeting the higher-priority conditions. |
| LOW | Does not match the high- or medium-priority conditions and is not classified as negative. |

The priority detection logic considers high-priority keywords, medium-priority keywords and sentiment results.

### 5. Department Routing

Based on the detected complaint category, the application recommends the appropriate department.

| Complaint Category | Recommended Department |
|---|---|
| Delivery Issue | Logistics Team |
| Payment Issue | Finance & Payments |
| Refund Issue | Refunds & Finance |
| Product Issue | Product & Returns |
| Technical Issue | Technical Support |
| Customer Service | Customer Support |
| Security Issue | Security Team |
| Other Complaint | Customer Support |

### 6. Suggested Action Recommendations

The application provides predefined recommendations based on complaint categories.

Examples:

- Delivery Issue: Check shipment tracking and escalate delayed parcels.
- Payment Issue: Verify transaction logs and duplicate charge status.
- Refund Issue: Check return receipt status and refund settlement.
- Product Issue: Initiate product quality inspection and replacement.
- Technical Issue: Escalate application errors and crash details.
- Security Issue: Escalate suspicious account activity to the security team.

These recommendations assist the initial support workflow; they do not automatically execute business operations.

### 7. Batch Complaint Analytics

Users can upload customer complaint datasets in:

- CSV format
- Excel (.xlsx) format

The application identifies the complaint-text column and analyzes valid complaint records.

It generates:

- Total complaint count
- HIGH, MEDIUM and LOW priority statistics
- Complaint category distribution
- Department distribution
- Executive triage summary
- Detailed complaint analysis table
- Downloadable CSV report

### 8. Interactive Dashboard

The Streamlit dashboard provides:

- Individual complaint analysis
- Batch file processing
- KPI cards
- Category signal matching charts
- Priority distribution charts
- Category distribution charts
- Executive management summaries
- Downloadable reports

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language and application logic |
| Streamlit | Interactive web application and dashboard |
| NLTK | NLP preprocessing, stopword removal and lemmatization |
| Regex (`re`) | Text cleaning and pattern matching |
| Pandas | Dataset processing, analysis and CSV/Excel handling |
| Plotly Express | Interactive data visualizations |
| Collections Counter | Keyword frequency counting |
| WordNetLemmatizer | Word normalization |
| HTML & CSS | Dashboard styling and presentation |

---

## ⚙️ System Architecture

The application follows a sequential complaint-analysis pipeline.

```text
             CUSTOMER COMPLAINT
                     |
                     v
             INPUT COLLECTION
          (Text / CSV / Excel)
                     |
                     v
             TEXT PREPROCESSING
                     |
          +----------+----------+
          |          |          |
          v          v          v
       Cleaning  Tokenization  Normalization
          |          |          |
          +----------+----------+
                     |
                     v
              NLP PROCESSING
                     |
          +----------+----------+
          |          |          |
          v          v          v
       Stopword  Lemmatization  Keywords
        Removal
                     |
                     v
              ANALYSIS ENGINE
                     |
       +-------------+-------------+
       |             |             |
       v             v             v
   Category      Sentiment      Priority
  Detection      Analysis      Detection
       |             |             |
       +-------------+-------------+
                     |
                     v
              DEPARTMENT ROUTING
                     |
                     v
              SUGGESTED ACTION
                     |
                     v
              STREAMLIT DASHBOARD
                     |
          +----------+----------+
          |                     |
          v                     v
     VISUALIZATION          CSV EXPORT
```

---

## 🔍 NLP Processing Pipeline

The application processes complaint text through the following stages:

**1. Text Cleaning**

The `clean_text()` function:
- Converts text into lowercase.
- Removes URLs.
- Removes unwanted special characters.
- Normalizes extra whitespace.

**2. Tokenization**

The `tokenize()` function splits cleaned text into individual alphabetic word tokens using regular expressions.

**3. Stopword Removal**

The `remove_stopwords()` function removes standard English stopwords and custom noise words, along with very short tokens.

**4. Lemmatization**

The `lemmatize_words()` function uses NLTK's WordNetLemmatizer to normalize words into their dictionary forms.

**5. Keyword Extraction**

The `extract_keywords()` function uses Python's Counter to identify frequently occurring meaningful words.

**6. Complaint Analysis**

The `analyze_complaint()` function combines the preprocessing and analysis operations and returns the final complaint-analysis results.

---

## 📂 Project Structure

```text
Smart-Complaint-Intelligence/
│
├── app.py
│   └── Main Streamlit application
│
├── requirements.txt
│   └── Required Python dependencies
│
└── README.md
    └── Project documentation
```

---

## 🚀 Installation and Setup

### Prerequisites

- Python 3.9 or later
- pip package manager
- Git
- Visual Studio Code (recommended)

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Smart-Complaint-Intelligence.git
```

Replace `YOUR-USERNAME` with your GitHub username.

### Step 2: Navigate to the project folder

```bash
cd Smart-Complaint-Intelligence
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

---

## 📦 Dependencies

The project uses the following Python packages:

```text
streamlit
pandas
plotly
nltk
openpyxl
```

NLTK resources such as English stopwords, WordNet and OMW-1.4 are loaded by the application when required.

---

## 🧪 Example Usage

**Example complaint:**

```text
My payment was deducted twice, but the order was not confirmed.
I want an immediate refund.
```

The application analyzes the complaint and generates results based on its predefined keyword dictionaries and decision rules.

Expected illustrative analysis:

| Field | Result |
|---|---|
| Category | Payment Issue |
| Sentiment | Negative |
| Priority | HIGH |
| Department | Finance & Payments |

The application also provides a recommended action and extracts important keywords.

---

## ⚠️ Current Limitations

The current implementation has some limitations:

1. Classification relies on predefined keyword dictionaries rather than a trained machine-learning model.
2. Dictionary-based sentiment analysis may not understand context, sarcasm or complex negation.
3. Category and priority predictions depend on predefined matching rules.
4. The application does not currently store complaint records permanently in a database.
5. It does not automatically resolve complaints or integrate with external customer support systems.
6. The current implementation does not include a dedicated model-training and evaluation pipeline.

These limitations provide opportunities for future development.

---

## 🔮 Future Enhancements

Potential improvements include:

- Implementing supervised machine-learning classification using TF-IDF and algorithms such as Logistic Regression, Multinomial Naive Bayes or Linear SVM.
- Evaluating classification performance using precision, recall, F1-score and a confusion matrix.
- Improving sentiment analysis with context-aware approaches.
- Introducing persistent ticket storage using SQLite.
- Adding ticket status management and assignment workflows.
- Introducing advanced analytics and reporting.
- Adding automated testing and stronger input validation.
- Improving application security and scalability.

These are proposed enhancements and are not part of the current implementation.

---

## 🎓 Learning Outcomes

Through this project, I explored and applied:

- Python programming and modular functions.
- Natural Language Processing fundamentals.
- Text preprocessing and normalization.
- Regex-based text cleaning.
- Rule-based text classification.
- Dictionary-based sentiment analysis.
- Keyword extraction and frequency analysis.
- Pandas data manipulation.
- CSV and Excel file processing.
- Interactive dashboard development using Streamlit.
- Data visualization using Plotly Express.

---

## 👨‍💻 Author

**Aditya Ranjan Raul**

B.Tech – Computer Science and Engineering

Siksha 'O' Anusandhan (SOA University), ITER, Bhubaneswar

---

## 📄 License

This repository does not currently specify an open-source license.

---

**Smart Complaint Intelligence – Turning Unstructured Customer Complaints into Actionable Insights.**
