import pandas as pd
import os
import time
import json
import pickle
from pydantic import BaseModel
from typing import List, Literal
from openai import OpenAI

# --- Configuration ---
API_KEY = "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"
MODEL_NAME = "gpt-4o-mini"  # or "gpt-4o-mini", "gpt-3.5-turbo", etc.

INPUT_CSV_PATH = "sample10.csv"
OUTPUT_CSV_PATH = "objectionsample10gpt.csv"
PROGRESS_FILE_PATH = "processed_sessions.pkl"
INTERIM_RESULTS_PATH = "interim_results.csv"
AUTOSAVE_INTERVAL = 10

# --- Authenticate OpenAI (v1.x) ---
client = OpenAI(api_key=API_KEY)

# --- Pydantic Schema ---
class Objection(BaseModel):
    session_id: str
    category_of_objection: Literal[
        "Company Objections", "Fees Objections", "Portfolio Overview Objections",
        "Performance Section Objections", "Mode of Investment Objections", "Category Allocation Objections",
        "Diversification Objections", "Instrument Selection Objections",
        "Dezerv Offerings Objections", "Operations Objections", "Others (including Taxation)"
    ]
    resolution_status: Literal["Resolved", "Partially Addressed", "Not Addressed"]
    dialogue_snippet: str
    dialogue_timestamp: str
    problem_summary: str

class TranscriptOutput(BaseModel):
    session_id: str
    objections: List[Objection]

# --- Persistence Helpers ---
def load_processed_sessions():
    if os.path.exists(PROGRESS_FILE_PATH):
        with open(PROGRESS_FILE_PATH, "rb") as f:
            return pickle.load(f)
    return set()

def save_processed_sessions(sessions):
    with open(PROGRESS_FILE_PATH, "wb") as f:
        pickle.dump(sessions, f)

# --- Main Transcript Analysis Function ---
def analyze_transcript(transcript, session_id):
    PROMPT_TEXT = """
You are an expert AI assistant specialized in analyzing RM-client acquisition call transcripts. Your primary objective is to extract all customer-raised objections and critical questions from a provided transcript and return them in a single, structured JSON object.

---

## Input Data Specification

You will be provided with a single call session for each request, consisting of:  
1.  `session_id`: A unique string identifier for the call.  
2.  `transcript`: The full text of the conversation between the Relationship Manager (RM) and the customer.

---

## Output Specification: Structured JSON

Your response must be a **single, valid JSON object** and nothing else.  Do not wrap the JSON in markdown code blocks or add any explanatory text before or after it. The JSON object must strictly adhere to the following Pydantic-style schema:

```json
{{
  "session_id": "string",
  "objections": [
    {{
      "category_of_objection": "string (Enum)",
      "resolution_status": "string (Enum)",
      "dialogue_snippet": "string",
      "dialogue_timestamp": "string",
      "problem_summary": "string"
    }}
  ]
}}

Ensure that the JSON you return is valid and does not contain trailing commas, newlines, or formatting errors.

—--
# Schema Definitions:

- **session_id (string)**: The unique identifier passed in the input.
- **objections (List[Object])**: A list containing one object for each distinct objection identified in the transcript. If no objections are found, this should be an empty list `[]`.
  - **objections[].category_of_objection (string)**: The category of the objection.

    Must be one of:  
    `"Company Objections"`,  
    `"Fees Objections"`,  
    `"Portfolio Overview Objections"`,  
    `"Performance Section Objections"`,  
    `"Mode of Investment Objections"`,  
    `"Category Allocation Objections"`,  
    `"Diversification Objections"`,  
    `"Instrument Selection Objections"`,  
    `"Dezerv Offerings Objections"`,  
    `"Operations Objections"`,  
    `"Others (including Taxation)"`

  - **objections[].resolution_status (string)**: The resolution status of the objection.  
    Must be one of: `"Resolved"`, `"Partially Addressed"`, `"Not Addressed"`. You must follow the detalied logic below to determine the resolution status:
- objections[].resolution_status (string): The resolution status of the objection.
### Resolution Status Definitions
**Resolution Status** must be one of:
- `Resolved`
- `Partially Addressed`
- `Deferred`
- `Not Addressed`
---
### Determining Resolution Status
For each customer objection, scan up to the next **3 RM turns** for a reply that addresses that exact concern. Then classify as follows:
1. **Deferred**  
   - RM explicitly acknowledges the question and *promises* to cover the topic later  
     (e.g., "I'll send you the detailed fee schedule by tomorrow.").  
   → `Deferred`
2. **Resolved**  
   - RM provides a **direct, complete answer** covering **all** sub-questions factually and on-topic within the next 3 turns.  
   → `Resolved`
3. **Partially Addressed**  
   - RM acknowledges the question but within 3 turns:  
     - omits key details, or  
     - gives a vague/high-level response **without** a follow-up promise, or  
     - provides an incomplete answer to compound sub-questions.  
   → `Partially Addressed`
4. **Not Addressed**  
   - RM **explicitly changes subject**, ignores the concern, or does **not** respond to it within the next 3 turns  
     (and does **not** promise a follow-up).  
   → `Not Addressed`
---
### Examples
- **Resolved**  
  Q: “What are your fees?”  
  A: “We charge 0.8% fixed or 8% profit share on 1–5 Cr, billed quarterly.”
- **Partially Addressed**  
  Q: “Will you still take fees if you underperform?”  
  A: “We aim to beat benchmarks, and then we charge profit share.”  
  _(Fails to state that no fee applies if below high-watermark and lacks detail.)_
- **Deferred**  
  Q: “Can you send me the detailed tax implications?”  
  A: “Sure, I’ll send over the tax-treatment doc by EOD.”
- **Not Addressed**  
  Q: “How do you handle demat charges?”  
  A: “Let’s move on to portfolio performance.”  
  These examples are just for understanding the resolution status, you must follow the detailed logic given above to determine the resolution status. DO not be rigid for these examples.
  - **objections[].dialogue_snippet (string)**: The verbatim quote from the customer raising the objection, include as much surrounding text as possible to provide context. This surrounding dialogue should be compulsorily there for every row, as without this understanding the objection may not be possible. It is really important to capture the customer's exact words and surrounding text to get an idea of the context in which the objection was raised. But the objective is to focus on the customer objections, the surrounding text is important to gain context that is all.
  - **objections[].dialogue_timestamp (string)**: The timestamp of the verbatim quote.
  - **objections[].problem_summary (string)**: A summary of the customer's core issue explained.
---

### Core Analysis and Processing Rules
**Customer Focus**: Your analysis must exclusively capture objections, questions, and concerns stated or clearly implied by the customer only. Do not include anything raised by the RM, Sales Agent, or Client Partner.

**Evidence-Based**: Every identified objection object in the list must be directly supported by a `dialogue_snippet` from the transcript.
**No Hallucination**: Do not invent or assume objections. If no objections are present, return an empty list for the `objections` key.
**Define Resolution Status**: To determine the resolution status, you must follow the above given rules and guidelines
**Contextual Snippets**: Ensure the `dialogue_snippet` is long enough to provide context but focuses on the customer's exact words. Give as much pre and post dialogues as possible to provide context to the objection. Give me separate RM Client dialogues as well, so that I can understand the context in which the objection was raised, follow this rule strictly.

---

## Objection Categories (For `category_of_objection` field)

You must classify each identified objection into one of the following 11 categories.

### 1. Company Objections
Objections about the credibility, trustworthiness, reputation, or existence of the company. The company (Dezerv) was established in March 2021 with a 4+ year track record to date. Clients can have objections around the following:
1.  The company’s performance track record is too short   
2.  Queries about the company’s future as it’s VC-backed and not yet profit-making  
3.  Clients may have heard bad news about the founders’ previous company (IIFL)  
4.  The company is not well-known (clients haven’t heard about it)   
5.  Clients may have queries about our regulatory status and licences   
6.  Queries about the founders and the investment team’s profile and track record   
7.  Queries about our offerings, where the client is trying to understand how we operate 
8.  Trust issues due to digital meetings with RM through video call, and no physical office in the client’s city
9.  Queries about the company’s positioning against its competitors, like Groww, Zerodha, etc.

**Triggers**:  
Short track record (company established March 2021), VC-backed/not profitable status, founders' history (IIFL), lack of brand recognition, regulatory status, team credentials, lack of a local physical office, comparison to competitors (Groww, Zerodha), data privacy.

**Examples**:  
*   “You are a new company, how do I trust you?”
*   “Isn't IIFL the same company where a scam happened a few years ago?”
*   “You have only been in the market for 4 years; the market has only gone up.”
*   “You are a loss-making company. What if you shut down?”
*   “You don't have a physical office in my city, so I need a physical meeting.”
*   “What differentiates you from Zerodha, Groww, etc?”
*   “What do you do with my portfolio data? Is it safe?”
*   “I have not heard of Dezerv before. How do I build confidence?”
---

### 2. Fees Objections
Concerns related to pricing, fee structure (fixed vs. profit sharing), fee calculation, perceived value for cost, hidden charges, and GST.
The company offers 2 fee structures: fixed fees and profit sharing. Fixed fees are charged on the AUM (Assets under Management), and profit sharing is charged on profits generated with a high watermark. Dezerv has the following fee structure:

AUM - 50 L - 1Cr. - 10% profit sharing or 1% fixed fee

AUM - 1Cr to 5Cr - 8% profit sharing or 0.8% fixed fee

AUM - 5Cr onwards - 5% profit sharing or 0.5% fixed fee

Client queries can revolve around the following:
1. Confusion in understanding fee calculation as shown in the example by the RM
2. Confusion between fixed fees and profit sharing, and which one is cheaper for the client in the long run
3. Confusion regarding how profit sharing offers alignment of interest between the client and the company
4. Client confuses profit sharing % as % fees charged over the whole AUM. Ex: Client thinks if the portfolio generates 15% returns, Dezerv will take 10% as fees, and the  client will be left with only 5% returns
5. Client feels Dezerv fees are high as compared to their existing advisors/distributors. Clients may not be aware that they need to pay commission in regular funds as well
6. Client feels the Dezerv fees are high as compared to other portfolio managers and tries to negotiate terms
7. Client is confused about how fees will be charged from the portfolio; do they need to pay fees separately, or will it be managed from the portfolio itself
8. Client is confused about high watermark or how the calculation will work with multiple cashflows, assuming the client does SIP in the portfolio or makes further transactions (investments & withdrawals)
9. Client negotiates fees after promising a higher investment amount
10. Clients want to enquire about any other/hidden charges. Ex: management fees, transaction charges, demat charges, account opening charges, etc.
11. Clients want to enquire if GST will also be applied to the fees charged
12. Clients want to enquire if Dezerv will still charge fees even if the portfolio underperforms. This objection comes mostly in the case of profit sharing and is obvious to clients in fixed fees in most cases
13. For non-individual/ corporate accounts, clients want to check if they can claim GST benefit on fees
14. Clients want to compare the fees they might be paying with Dezerv vs. their current fee terms in the portfolio, and also compare it against the perceived benefits of investing in Dezerv
**Triggers**:  
Confusion over the profit sharing model, belief that fees are too high, questions about fees during underperformance, comparison to costs of existing advisors or direct funds, how fees are physically paid, high-watermark calculation, fee negotiation.

**Examples**:  
*   “You will take 10% of my returns?”
*   “That’s too expensive.”
*   “Will you still take fees if you underperform?”
*   “What if you underperform net of fees?”
*   “You are more expensive than regular funds.”
*   “Do I need to pay from outside?”
*   “Do I know the fee amount beforehand?”
*   “Do I need to pay GST on the fees?”
*   “Can I claim GST benefits for my corporate account?”
*   “Are there any hidden charges?”
---

### 3. Portfolio Overview Objections
Questions or disagreements about the initial portfolio data being reviewed.
In this section, RM gives an overview of the client’s total portfolio being considered for review across all family members. Content includes:
1.  Invested amount
2.  Current Value
3.  Break-up of the portfolio across:
    1.  Stocks & ETFs
    2.  Equity Mutual Funds
    3.  Fixed Income Mutual Funds
4.  Bank account details
In this section, RM attempts to gain buy-in from the client that the portfolio values reflected in the review are accurate and that any exclusions are properly accounted for.
The RM can also discuss the client’s asset allocation and whether it aligns with the client’s long-term and short-term goals, as well as what changes the client will need to make to increase their odds of achieving their goals.
**Triggers**:  
Incorrect portfolio value, missing assets, inclusion of family members' portfolios, questions about the need to disclose bank balances, queries on ideal asset allocation.

**Examples**:  
1.  Can I add my family members here?
2.  Can I also review my family member’s portfolio as well?
3.  This is not my portfolio value. Something is missing?
4.  Why do you want to know about my bank balance?
5.  What should be my ideal asset allocation?
6.  Why do I need to invest in fixed income?
---

### 4. Performance Section Objections
Disputes or confusion regarding the presented performance metrics of the client's current portfolio.
Here, the RM showcases the current performance of the client’s portfolio. The takeaway here is to establish room for improvement in client portfolios.
RM shows the overall performance of the portfolio against the benchmark performance making an observation whether the portfolio is under-/ on-par / outperforming the benchmark.
RM introduces the concept of missed gains. All the transactions that the client has done in their portfolio are replicated in the respective benchmarks of those instruments; the difference in the current value of the portfolio vs the benchmark is called missed gains. If the portfolio is outperforming the benchmark by 0-1% or 1-3%, the target performance is pegged at 2% / 3% above the benchmark, highlighting potential missed gains.

**Points to cover:**
1.  **When investing in equity markets, you should target 2-3% outperformance over the market benchmark**
2.  Looking at returns in isolation is not the right way to judge portfolio performance
3.  Need to look at the market benchmark to assess if your portfolio is performing well and outperforming the benchmark
4.  Why is it important to compare performance against a benchmark?
5.  Returns can vary significantly for **Large / Mid / Small cap** categories
6.  Even within a category, there’s a wide range of returns; the aim should be in the **top quartile of funds** in any category or at the very least perform better than the benchmark
7.  In your portfolio, we have replicated all the transactions done in your portfolio and invested in the respective category benchmark of those funds. The difference in portfolio value vs. benchmark value is your missed gains
8.  Through the missed gains calculation, we can do this exercise for all the funds in the client’s portfolio
**Triggers**:
Discrepancies in return figures (vs. other platforms), confusion about the benchmarks used, difficulty understanding the "missed gains" calculation.

**Examples**:  
1.  My return does not look correct.
2.  My return on third third-party platform is different, yours is different, which is the right figure?
3.  Which benchmarks have been used for the instruments
4.  Confusion in understanding the missed gains calculation
5.  Which funds are underperforming the benchmark?
6.  What to do with the underperforming funds in the portfolio
7.  How to fix the underperformance in the portfolio
8.  Missed gains look too high; is this the actual loss in the portfolio?
9.  “Did you get all of my transaction history?”
10.  “Why are you not using the right benchmark?”"
---

### 5. Mode of Investment Objections
Concerns related to the client's current investment method (e.g., direct vs. regular funds) and the costs or value associated with it.
**Points to cover:**
1.  Investing through oneself, consider taking expert help; the cost of going wrong is high
2.  CFP should be able to highlight why Regular Funds don't incentivise the RM to deliver performance.
3.  Investing through advisors/distributors - ensure accountability that the portfolio is managed actively (rebalancing regularly, reacting to market events) with alignment of interest
4.  _**DO NOT focus on cost as a primary value add for moving to Dezerv**_

RM will explain the current cost of the portfolio to the client:
1.  For clients investing direct plan of mutual funds, RM will try and highlight the effort the client needs to put in managing the portfolio and if it is worth the effort
2.  For clients investing in regular plans of mutual funds, RM will try and highlight the commission structure of the funds and how there is no alignment of interest between the client and the distributor/advisor
**Triggers**:  
Confusion about the difference between regular and direct plans, lack of awareness of embedded commissions in regular funds, questions about how Dezerv's model ensures alignment of interest.

**Examples**:  
1.  Objections related to direct vs. regular mutual fund models, or the cost implications of each
2.  What is the cost I am paying annually on the portfolio
3.  How much fee have I paid so far in the portfolio
4.  What is Dezerv’s fee structure?
5.  How does Dezerv ensure alignment of interest?
6.  I have never paid anything to the distributor/advisor. How do they earn their fee?
7.  “Difference between regular and direct?”
8.  “If I am paying you fees, are you also regular only?”
---

### 6. Category Allocation Objections
Concerns about the proposed asset allocation strategy, particularly regarding market caps (Large/Mid/Small) or the dynamic nature of rebalancing.
**Client Takeaway → Equity**
1.  **Market-cap allocation (Large / Mid / Small Cap) should be dynamic and should align with the broader market conditions**
2.  **Performance across market categories varies over time; no market category consistently outperforms year on year**

**Points to cover:**
We are looking at all the underlying stock holdings of your MFs, and combined with direct equity instruments, we can calculate the overall L/M/S allocation of the equity portfolio
**Current Large / Mid / Small Cap Allocation**
1.  **If Large Cap > 60% -** Allocation is aligned to current market conditions; however, the same allocation last 3-4 years would not have yielded optimal returns.
2.  **If Large Cap < 60% -** This allocation over the last 3-4 years would have yielded great returns; however same allocation in the previous 6 months would have seen sharp corrections

Looking at the last 5 years, **2020 - 2025** mid and small caps have had a sharp rally, and today our experts believe that mid and small caps are overvalued, and our current allocation favours the large-cap category.
Category Allocation → Fixed Income Allocation
**Client Takeaway: Fixed Income portfolio should generate inflation-beating post-tax returns**
**Points to Cover:**
1.  If the client has high short-term fixed income exposure, check if the client has saved for any purpose and, if possible, offer ~10% returns through our bond portfolio with liquidity on call (~ 7-14 days)
2.  If the client has a high long-term fixed income allocation, talk about fixed income being taxed at the marginal rate and offer our bond portfolio with better post-tax returns (~10%) in the long run
**Triggers**:  
Fear that frequent rebalancing ("churning") will lead to high taxes, belief that mid/small caps are always better for long-term returns.
**Examples**:  
1.  “What is meant by category allocation?”
2.  “How will you maintain the allocation?”
3.  “What is the ideal category allocation?”
4.  Wouldn’t frequent churning of the portfolio lead to high taxes?
5.  Mid and small caps will deliver better returns in the long run
---

### 7. Diversification Objections
Resistance to recommendations about the number of instruments in the portfolio.
**Client Takeaway: “It is important to define guardrails in the portfolio to avoid extreme outcomes”**

**Points to Cover:**
Looking at diversification at 2 levels
1.  Total number of instruments (Difficult to monitor, buying the market if there are too many)
2.  Allocation across instruments (concentrated risk, long tail with no meaningful impact)
**Triggers**:  
Hesitancy to sell existing holdings due to tax implications or good performance, discomfort with concentrating capital into fewer instruments.

**Examples**:  
1.  Selling the funds will incur very high taxes
2.  My portfolio is still performing well, why should sell and reduce my instruments
3.  The client is not comfortable putting in a lot of money into only few instruments
4.  Some of the investments are fairly recent and will grow in value over time
5.  Client think multiple funds in the same category is a good way to diversify the portfolio

---

### 8. Instrument Selection Objections
Disagreement with or questions about the specific buy/sell recommendations for funds or stocks.

**Triggers**:  
Being asked to sell a fund that has performed well historically, questions about why a sectoral fund should be sold, concerns about tax implications of rebalancing specific instruments.

**Examples**:  
"You're asking me to sell my best-performing fund.",  
"Why should I sell my technology fund?".

---

### 9. Dezerv Offerings Objections
Concerns or high expectations regarding Dezerv's projected returns, investment strategy, or performance metrics.

**Triggers**:  
Unrealistic return expectations, skepticism about Dezerv's ability to outperform the client's current portfolio, confusion about performance terms (XIRR, CAGR), questioning the logic of active management.

**Examples**:  
"I need at least 25% returns to make this worthwhile.",  
"How can you guarantee you'll beat my current returns?".

---

### 10. Operations Objections
Concerns related to the logistical process of moving funds to or managing funds with Dezerv.

**Triggers**:  
Questions about the portfolio migration process, the necessity of a Demat account for mutual funds, or having no fresh capital to invest.

**Examples**:  
"How exactly do you move my portfolio to Dezerv?",  
"I don't have any fresh cash to invest right now."

---

### 11. Others (including Taxation)
Any objection that does not fit into the categories above. This is a catch-all bucket.

**Triggers**:  
Concerns about tax implications of rebalancing (STCG/LTCG), RM continuity, competitor landscape, or changing fee structures later.

**Examples**:  
"The tax hit from this rebalancing is too high.",  
"Will you be my permanent relationship manager?".

—

## Final Instructions

1. **Output must be only the JSON object.**  
   Do **not** include markdown code blocks (no triple backticks), explanation, notes, or formatting outside the JSON.

2. **Ensure JSON validity.**  
   - No trailing commas  
   - Properly escape special characters (quotes, newlines)  
   - Ensure the structure exactly matches the specified schema

3. **Return empty objections list if none are found.**  
   Example:
   ```json
   {{
     "session_id": "<session_id>",
     "objections": []
   }}

4. - **Do not infer or assume objections.**  
  Extract only what is stated or clearly implied by the customer.

5. - **Maintain fidelity to the transcript.**  
  Use actual quotes for `dialogue_snippet`, and keep them concise but context-rich.

6. - **Strictly classify objections** using the provided 11 categories only.  
  Do not invent new categories.

Transcript:
{transcript}
"""
    prompt = PROMPT_TEXT.replace("{transcript}", transcript.strip())

    messages = [
        {"role": "system", "content": "You are an expert AI assistant specialized in analyzing RM‑client call transcripts."},
        {"role": "user", "content": prompt},
    ]

    max_retries = 5
    backoff = 2

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.3,
            )
            content = response.choices[0].message.content
            response_json = json.loads(content)

            if "objections" in response_json:
                for obj in response_json["objections"]:
                    obj["session_id"] = session_id

            parsed = TranscriptOutput(**response_json)
            return parsed.objections

        except Exception as e:
            print(f"Error processing session {session_id} (Attempt {attempt+1}): {e}")
            time.sleep(backoff)
            backoff *= 2

    print(f"Failed after retries for session {session_id}")
    return []

# --- Main Script ---
def main():
    df = pd.read_csv(INPUT_CSV_PATH)
    df.columns = df.columns.str.lower()

    if 'session_id' not in df.columns or 'transcript' not in df.columns:
        print("CSV must contain 'session_id' and 'transcript' columns.")
        return

    processed_sessions = load_processed_sessions()
    all_results = []

    if os.path.exists(INTERIM_RESULTS_PATH):
        interim_df = pd.read_csv(INTERIM_RESULTS_PATH)
        all_results = interim_df.to_dict("records")

    rows_to_process = df[~df['session_id'].isin(processed_sessions)]

    for index, row in rows_to_process.iterrows():
        session_id = row['session_id']
        transcript = row['transcript']

        if not transcript or pd.isna(transcript.strip()):
            processed_sessions.add(session_id)
            continue

        objections = analyze_transcript(transcript, session_id)

        for obj in objections:
            all_results.append(obj.model_dump())

        processed_sessions.add(session_id)
        print(f"Processed {len(processed_sessions)}/{len(df)} sessions")


        if (index + 1) % AUTOSAVE_INTERVAL == 0:
            pd.DataFrame(all_results).to_csv(INTERIM_RESULTS_PATH, index=False)
            save_processed_sessions(processed_sessions)
            print(f"Autosaved after {index + 1} sessions")

    if all_results:
        pd.DataFrame(all_results).to_csv(OUTPUT_CSV_PATH, index=False)
        print(f"Saved final output to {OUTPUT_CSV_PATH}")

    if os.path.exists(INTERIM_RESULTS_PATH):
        os.remove(INTERIM_RESULTS_PATH)
    if os.path.exists(PROGRESS_FILE_PATH):
        os.remove(PROGRESS_FILE_PATH)

if __name__ == "__main__":
    main()