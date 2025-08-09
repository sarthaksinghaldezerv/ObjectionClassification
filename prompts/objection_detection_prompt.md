# 📞 RM-Client Call Objection Detection – Prompt & Bucketing Logic

## 🎯 Prompt Objective
You are an expert AI assistant in analyzing RM-client acquisition call transcripts to detect customer objections. Your task is to extract a structured Excel file capturing key objections faced by the customer on the call, properly categorized into the respective objection buckets.

---

## 📋 General Guidelines

Before extracting objections:

- Carefully review the transcript for explicit mentions and signals for each objection.
- For every objection, identify and reason through the relevant quotes or verbatim from the transcript.
- Only detect an objection if:
  - The customer directly states or
  - Clearly implies it.
- Use exact quotes wherever possible.
- If there is any ambiguity:
  - Prefer using `"none"` or `"unclear"`.
  - **Do NOT hallucinate** or interpret based on assumptions.

---

## 📦 Objection Buckets & Examples

### 🏢 Company Objections

Objections about the credibility, trustworthiness, reputation, or existence of the company/RM.

**Examples:**
- “You are a new company, how do I trust you?”
- “Isn't IIFL the same company where scam happened a few years ago?”
- “You have only been in the market for 2 years, market has only gone up.”
- “You are a loss-making company, what if you shut down?”
- “You don't have physical office in my city, I need physical meeting.”
- “What differentiates you from Zerodha, Groww, etc?”
- “What do you do with my portfolio data, is it safe?”
- “I have not heard of Dezerv before, how do I build confidence?”

---

### 💰 Fees Objections

Concerns related to pricing, fee structure, GST, double charges, or value received vs. cost.

**Examples:**
- “You will take 10% of my returns?”
- “That’s too expensive.”
- “Will you still take fees if you underperform?”
- “What if you underperform net of fees?”
- “You are more expensive than regular funds.”
- “Do I need to pay from outside?”
- “Do I get to know the fees amount beforehand?”
- “Do I need to pay GST on the fees?”
- “Can I claim GST benefits for corporate account?”
- “Are there any hidden charges?”

---

### 📊 Portfolio Review Objections

Doubts or challenges about the portfolio analysis, fund advice, or recommendations made.

**Examples:**
- “You are asking me to sell my best performing funds.”
- “Did you get all of my transaction history?”
- “Why are you not using the right benchmark?”
- “Why should I sell my sectoral funds?”
- “My data does not match.”
- “Didn’t understand missed gains or benchmark comparison.”

---

### 💼 Mode of Investment (MOI)

Objections related to direct vs. regular mutual fund models, or cost implications of each.

**Examples:**
- “Difference between regular and direct?”
- “If I am paying you fees are you also regular only?”

---

### 🧺 Diversification

Concerns around over/under-diversification, or how diversification is defined or implemented.

**Examples:**
- “What is meant by diversification?”
- “How does it matter? Isn’t it better to have more?”

---

### 🧮 Category Allocation

Concerns about the allocation based on market capitalization or investment tenure.

**Examples:**
- “What is meant by category allocation?”
- “How will you maintain the allocation?”
- “What is the ideal category allocation?”

---

### 🧾 Instrument Selection

Objections related to selection and performance of mutual funds, stocks, ETFs, or XIRR comparisons.

**Examples:**
- “How is MF and stocks performing?”
- “How much is overperforming and how much is underperforming?”

---

### ⚙️ Operations

Objections related to process of migration, shifting platforms, demat creation, or cash availability.

**Examples:**
- “How will you migrate my portfolio to Dezerv?”
- “Why do you need a demat account for MFs?”
- “I don’t have fresh cash, what do I do?”

---

### 🧮 Taxation

Concerns about STCG, LTCG, fees-related GST, or realization of tax liability.

**Examples:**
- “I have very high profit in this fund, my tax liability will be huge.”
- “By when will I be able to cover up my tax liability?”
- “Do I need to pay GST on the fees?”
- “For corporates, can I claim GST benefit on fees?”

---

### 📈 Performance

Objections about current or projected returns, strategy performance, or metrics.

**Examples:**
- “I want 25–30% returns, otherwise it’s not meaningful.”
- “How will you beat my current returns?”
- “How can I track portfolio performance?”
- “Difference between XIRR, CAGR, TWRR?”
- “Why churn funds if long-term investing is better?”

---

### 🧩 Others

Catch-all bucket for anything that doesn't fall into above categories.

**Examples:**
- “Will you be my RM? What happens if you leave?”
- “Who are your competitors?”
- “How do I change my fee structure later?”
- “I’m taking a major tax hit today. I’m not okay with this.”
