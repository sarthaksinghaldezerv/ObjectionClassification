import pandas as pd
import google.generativeai as genai
import os
import time
import json
import pickle
from collections import Counter

# --- Configuration ---
# IMPORTANT: Replace with your actual API key
# You can get an API key from Google AI Studio: https://aistudio.google.com/
API_KEY = "AIzaSyDiPfZlJEhCZnBe2VkbeozziVPCPzIUKgk" 

# Model to use for analysis. 
# Using "gemini-1.5-flash-latest" as requested for a model with the highest RPM.
MODEL_NAME = "gemini-2.0-flash-lite" 

# Input and Output file paths
INPUT_CSV_PATH = 'test100.csv'
OUTPUT_EXCEL_PATH = 'objection_analysis_test100.xlsx'
PROGRESS_FILE_PATH = 'processed_sessions.pkl'
INTERIM_RESULTS_PATH = 'interim_results.csv'

# How often to save progress (after how many rows)
AUTOSAVE_INTERVAL = 10 

# --- Prompt Definition ---
# This is the core prompt that will be sent to the Gemini model for each transcript.
# It's constructed based on the detailed rules from your markdown file.
SYSTEM_PROMPT = """
# RM-Client Call Objection Detection – Prompt & Bucketing Logic

## Prompt Objective
You are an expert AI assistant in analysing RM-client acquisition call transcripts to detect customer objections. Your task is to extract a structured Excel file capturing key objections faced by the customer on the call, properly categorised into the respective objection buckets. 

---

## General Guidelines

Before extracting objections:

- Carefully review the transcript for explicit mentions and signals for each objection.
- For every objection, identify and reason through the relevant quotes or verbatim from the transcript.
- Only detect an objection if:
  - The customer directly states or
  - Clearly implies it.
- Use exact quotes wherever possible for context, so that I can understand how the customer presented his objection.
- For more context give the verbatim quote from the customer, and then the RM’s response if it is relevant to the objection.
- Focus only on the customer's objections — capture the voice of the customer accurately.
- Give concise dialogue snippets that capture the essence of the objection.
- Strictly don't give the sales agent statements or responses unless they are directly relevant to the objection. Even when they are relevant, 
  only include them if they provide necessary context or resolution to the objection.

If there is any ambiguity:
- Prefer using "none" or "unclear".
- Do NOT hallucinate or interpret based on assumptions.

---

## Input File
I will be inputting a file called `test100.csv` which contains 2 columns → one is the `SESSION_ID` and the other is `TRANSCRIPT`.

---

**Objection Buckets & Examples**

1.  **Company Objections**
    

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
    

Examples:

*   “You are a new company, how do I trust you?”
    
*   “Isn't IIFL the same company where a scam happened a few years ago?”
    
*   “You have only been in the market for 4 years; the market has only gone up.”
    
*   “You are a loss-making company. What if you shut down?”
    
*   “You don't have a physical office in my city, so I need a physical meeting.”
    
*   “What differentiates you from Zerodha, Groww, etc?”
    
*   “What do you do with my portfolio data? Is it safe?”
    
*   “I have not heard of Dezerv before. How do I build confidence?”
    

1.  **Fees Objections**
    

Concerns related to pricing, fee structure, GST, double charges, or value received vs. cost.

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

9. Client negotiates fees after promising a  higher investment amount

10. Clients want to enquire about any other/hidden charges. Ex: management fees, transaction charges, demat charges, account opening charges, etc.

11. Clients want to enquire if GST will also be applied to the fees charged

12. Clients want to enquire if Dezerv will still charge fees even if the portfolio underperforms. This objection comes mostly in the case of profit sharing and is obvious to clients in fixed fees in most cases

13. For non-individual/ corporate accounts, clients want to check if they can claim GST benefit on fees

14. Clients want to compare the fees they might be paying with Dezerv vs. their current fee terms in the portfolio, and also compare it against the perceived benefits of investing in Dezerv

Examples:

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
    

**3. Portfolio Overview**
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

Common questions that can come are:

1.  Can I add my family members here?
    
2.  Can I also review my family member’s portfolio as well?
    
3.  This is not my portfolio value. Something is missing?
    
4.  Why do you want to know about my bank balance?
    
5.  What should be my ideal asset allocation?
    
6.  Why do I need to invest in fixed income?
    

4. **Performance Section Objections:**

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
    

Clients can have questions around the following:

1.  My return does not look correct.
    
2.  My return on third third-party platform is different, yours is different, which is the right figure?
    
3.  Which benchmarks have been used for the instruments
    
4.  Confusion in understanding the missed gains calculation
    
5.  Which funds are underperforming the benchmark?
    
6.  What to do with the underperforming funds in the portfolio
    
7.  How to fix the underperformance in the portfolio
    
8.  Missed gains look too high; is this the actual loss in the portfolio?
    
9.  “Did you get all of my transaction history?”
    
10.  “Why are you not using the right benchmark?”
    

**5. Mode of Investment Objections**

_**Client Takeaway: Whether investing through self/advisor, clients need to ensure they are getting the right value and portfolio is being managed actively**_

**Points to cover:**

1.  Investing through oneself, consider taking expert help; the cost of going wrong is high
    
2.  CFP should be able to highlight why Regular Funds don't incentivise the RM to deliver performance.
    
3.  Investing through advisors/distributors - ensure accountability that the  portfolio is managed actively (rebalancing regularly, reacting to market events) with alignment of interest
    
4.  _**DO NOT focus on cost as a primary value add for moving to Dezerv**_
    

RM will explain the current cost of the portfolio to the client:

1.  For clients investing direct plan of mutual funds, RM will try and highlight the effort the client needs to put in managing the portfolio and if it is worth the effort
    
2.  For clients investing in regular plans of mutual funds, RM will try and highlight the commission structure of the funds and how there is no alignment of interest between the client and the distributor/advisor
    

Client queries can be like:

1.  Objections related to direct vs. regular mutual fund models, or the cost implications of each
    
2.  What is the cost I am paying annually on the portfolio
    
3.  How much fee have I paid so far in the portfolio
    
4.  What is Dezerv’s fee structure?
    
5.  How does Dezerv ensure alignment of interest?
    
6.  I have never paid anything to the distributor/advisor. How do they earn their fee?
    
7.  “Difference between regular and direct?”
    
8.  “If I am paying you fees, are you also regular only?”
    

**6. Category Allocation Objections**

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
    

Client queries can be around the following:

1.  “What is meant by category allocation?”
    
2.  “How will you maintain the allocation?”
    
3.  “What is the ideal category allocation?”
    
4.  Wouldn’t frequent churning of the portfolio lead to high taxes?
    
5.  Mid and small caps will deliver better returns in the long run
    

**7. Diversification Objections**

**Client Takeaway: “It is important to define guardrails in the portfolio to avoid extreme outcomes”**

**Points to Cover:**

Looking at diversification at 2 levels

1.  Total number of instruments (Difficult to monitor, buying the market if there are too many)
    
2.  Allocation across instruments (concentrated risk, long tail with no meaningful impact)
    

**Defining limits helps in controlling the overall risk in the portfolio and keeping the portfolio aligned with the end goals**

**Allocation limits**

*   Upper cap - 25% - To avoid over-concentration
    
*   Lower cap - 5%  - To avoid over-diversification
    

Client queries could be around:

1.  Selling the funds will incur very high taxes
    
2.  My portfolio is still performing well, why should sell and reduce my instruments
    
3.  The client is not comfortable putting in a lot of money into only few instruments
    
4.  Some of the investments are fairly recent and will grow in value over time
    
5.  Client think multiple funds in the same category is a good way to diversify the portfolio
    

**8. Instrument Selection Objections**

**Client Takeaway: Instrument selection should be based on macro market and alignment with fund fundamentals, and not simply based on past performance**

**Points to cover:**

Active management is a constant process. With changing market conditions, the client should strive to keep aligning the portfolio with the broader market.

Highlight the underperformance in the active portfolio to make a case for needing expert help in selecting & managing the portfolio.

**Note: Active Portfolio excludes index funds, short-term debt, arbitrage and liquid fund**

Discuss the client’s instrument selection, take _**relevant examples**_ to drive the narrative on data-backed fund selection. Some examples:

1.  Funds:
    
    1.  Multiple Funds in the same category (ex, 4+ funds in large caps / mid caps, etc.)
        
    2.  Sectoral Funds (difficult to time the market, MF portfolio manager does it efficiently with no transaction costs)
        
    3.  Funds with high allocation heavily under-performing the benchmark (Ask the client about the rationale behind not rebalancing the fund)
        
    4.  Highlight outperforming funds with small allocations (No meaningful contribution in the overall portfolio)
        
    5.  IDCW-R/P funds are tax inefficient, because dividends are taxed at the income slab
        
2.  Stocks:
    
    1.  The total no. of stocks, the higher the number, the more difficult it is to manage
        
    2.  Stocks with small allocations are not making a meaningful contribution to the overall portfolio
        
    3.  Discuss the client’s approach to stock selection
        

Doubts or challenges about the recommendations made. Examples:

*   “You are asking me to sell my best-performing funds.”
    
*   “Did you get all of my transaction history?”
    
*   “Why are you not using the right benchmark?”
    
*   “Why should I sell my sectoral funds?”
    
*   “My data does not match
    
*   “How much is overperforming and how much is underperforming?”
    
*   Which of my funds are underperforming the benchmark, and which ones are outperforming
    
*   What are the RMs' views on certain instruments, and what should the client do with them
    
*   What will be the tax liability for rebalancing the portfolio
    

**9. Dezerv offerings:**

Points to cover:

1.  **Active oversight**: Our future-focused, data-driven model constantly monitors the market and makes necessary changes as and when required to keep your portfolio aligned with the changing market conditions
    
2.  **Automated execution:** Our centralised tech handles all the portfolio transactions, reducing execution TAT and offering a hands-off investment experience
    
3.  **Dedicated Team:** You get a dedicated team of client partners to help you in your wealth creation journey
    

Where do we invest:

**Client Takeaway: We manage money and allocate capital at an overall portfolio level across three buckets.**

**Points to cover:**

1.  **Equity:**
    

*   Portfolio of active & passive mutual funds, the objective is to outperform the benchmark in the long run
    
*   Selected through a data-driven process, complete alignment of interest
    
*   Core/bulk of the portfolio will be managed in this bucket, explained in detail using the next slides
    

1.  **Fixed Income:**
    

*   Sleep well at night money/emergency corpus, the aim is not to deliver high returns but to **preserve capital through inflation-beating returns and outperform traditional FDs.** Helps cushion portfolio in market downturns
    
*   Portfolio of bonds (Listed, secured with strong balance sheets)
    
*   Gross yield of ~10%, no lock-ins, liquidity at call (T+7 days)
    

Dezerv category allocation:

**Client Takeaway: Dezerv takes active calls to align your portfolio with the market and take advantage of market opportunities**

**Points to cover:**

1.  In addition to our fund selection model, we actively track the markets, identify opportunities, and keep aligning your portfolio with changing market conditions.
    
2.  While we keep a close track of market events, we only make changes to our portfolio when the opportunity is large enough to offset the costs of rebalancing (taxes, exit loads)
    
3.  During the US Banking crisis in 2023 (Silicon Valley Bank), the small-cap index went down by ~12% although there were no changes in the fundamentals
    
4.  Our model recommended us to increase exposure to small caps, which reaped great benefits to our clients as small caps rallied after that by ~28%
    

Dezerv diversification:

**Client Takeaway: Dezerv has defined clear guardrails in its strategies to avoid extreme outcomes and control the overall risk of the portfolio**

Dezerv instrument selection:

**Client Takeaway: Dezerv follows a future-focused, data-backed approach to build portfolios**

**Points to cover:**

1.  Fund performance is a function of:
    
2.  The current macroeconomic environment
    
3.  Mutual Fund’s underlying portfolio and its alignment with the overall market conditions
    

At Dezerv, we follow a data-driven approach, where we look at 60+ macro and micro economic factors to build your portfolio. 

**Note: Use the past success stories to drive the point of active fund selection**

Dezerv performance:

**Client Takeaway: Dezerv’s active management has delivered actual outperformance for clients over the last 3 years**

**Points to cover:**

1.  As a result of our fund selection model, we have been able to outperform the markets by **~4% (net of fees)**, with lower volatility **(down-capture)** than the market.
    
2.  Down capture is the drop in our portfolio when the market goes down by 100 pts
    

This allows us to create net outperformance for our customers

**Note:**

1.  **For return-conscious clients, try to focus on out-performance**
    
2.  **For risk-averse investors, down capture would be a great talking point**
    

**Up-Capture Ratio:** Measures how much of the market’s upside a portfolio captures when the market is rising. Example: If Nifty goes up 10%, and the portfolio goes up 8%, the up-capture ratio is 80%.

**Down-Capture Ratio:** Measures how much of the market’s downside a portfolio captures when the market is falling. Example: If Nifty falls 10%, and the portfolio falls only 6%, the down-capture ratio is 60%.

Dezerv vs client:

**Client Takeaway: Dezerv's active management approach would have delivered better returns in your portfolio since Sept 2022**

**Points to cover:**

1.  Our fund selection model and active management of portfolio help create outperformance for our clients.
    
2.  If you had been investing with us since **Sept 2022**, you would have already gained x lakhs in addition to your current returns.
    
3.  This outperformance is also **net of fees,** as our daily NAV is already adjusted for fees.
    

**Note:**

**This chart will only show up if the difference in ERS vs Client portfolio is:**

1.  **\> 1 Lac**
    
2.  **Difference in gains is >2%: (ERS Value as of calculation date - Client Portfolio Value as of calculation date) / Client Portfolio Value as of calculation date => 2%**
    

**This chart is not related to the missed gains calculation in the 1st slide. There we are comparing client portfolios with their fund benchmarks, and here we are comparing against the ERS strategy**

Performance (this is also a part of Dezerv Offerings)

Objections about projected returns, strategy performance, or metrics. Examples:

*   “I want 25–30% returns, otherwise it’s not meaningful.”
    
*   “How will you beat my current returns?”
    
*   “How can I track portfolio performance?”
    
*   “Difference between XIRR, CAGR, TWRR?”
    
*   “Why churn funds if long-term investing is better?”
    

10. Operations

Objections related to process of migration, shifting platforms, demat creation, or cash availability. Examples:

*   “How will you migrate my portfolio to Dezerv?”
    
*   “Why do you need a demat account for MFs?”
    
*   “I don’t have fresh cash, what do I do?”
    

11. Others

Catch-all bucket for anything that doesn't fall into above categories. Examples:

*   “Will you be my RM? What happens if you leave?”
    
*   “Who are your competitors?”
    
*   “How do I change my fee structure later?”
    
*   “I’m taking a major tax hit today. I’m not okay with this.”
    

Taxation - this bucket is part of the others bucket.

Concerns about STCG, LTCG, fees-related GST, or realization of tax liability. Examples:

*   “I have very high profit in this fund, my tax liability will be huge.”
    
*   “By when will I be able to cover up my tax liability?”
    
*   “Do I need to pay GST on the fees?”
    
*   “For corporates, can I claim a GST benefit on fees?”

## Output Format

Respond strictly with a **single Excel file**, with **5 columns**:

| Column Name          | Description                                                                 |
|----------------------|-----------------------------------------------------------------------------|
| `session_id`         | Taken from input file                                                       |
| `category of objection` | Bucketing based on the rules mentioned above                           |
| `resolution status`  | One of: `Not addressed`, `Partially addressed`, `Resolved`                 |
| `dialogue snippet`   | Verbatim quote with context                                                 |
| `problem summary`    | Concise summary of the objection                                            |

---

## Summary Sheet

Make a **new sheet** in the **same Excel file**, named `Summary`, with:

| Objection Category   | Count of Objections |
|----------------------|---------------------|
| Company              | X                   |
| Fees                 | Y                   |
| ...                  | ...                 |

---

## Important Reminders

- Always infer from transcript content. **Never guess.**
- **Never hallucinate values**—use `"none"` or `"unclear"` as defined.
- **Absolutely no explanatory or narrative text**—Excel file only.
- Use **direct quotes** where required, and **concise reasoning** otherwise.
- Ensure the output is **well-structured** and **easy to read**.
**Example JSON Output:**
{
  "objections": [
    {
      "category_of_objection": "Fees Objections",
      "resolution_status": "Partially Addressed",
      "dialogue_snippet": "Customer: 'So you're saying you will take 10% of my returns? That sounds really high compared to what I'm paying now.' RM: 'Let me clarify our fee structure...'",
      "problem_summary": "Customer believes the 10% fee on returns is too expensive."
    },
    {
      "category_of_objection": "Company Objections",
      "resolution_status": "Resolved",
      "dialogue_snippet": "Customer: 'I have not heard of Dezerv before, how do I build confidence in a new company?' RM: 'That's a fair question. We were founded in 2021 and are backed by...'",
      "problem_summary": "Customer is skeptical about the company's credibility due to its newness."
    }
  ]
}
"""

def configure_gemini():
    """Configures the Gemini API with the provided key."""
    try:
        genai.configure(api_key=API_KEY)
        print("Gemini API configured successfully.")
    except Exception as e:
        print(f"Error configuring Gemini API: {e}")
        print("Please make sure you have set your API_KEY correctly.")
        exit()

def load_processed_sessions():
    """Loads the set of already processed session IDs from the progress file."""
    if os.path.exists(PROGRESS_FILE_PATH):
        with open(PROGRESS_FILE_PATH, 'rb') as f:
            return pickle.load(f)
    return set()

def save_processed_sessions(processed_ids):
    """Saves the set of processed session IDs to the progress file."""
    with open(PROGRESS_FILE_PATH, 'wb') as f:
        pickle.dump(processed_ids, f)

def analyze_transcript(transcript, session_id):
    """
    Analyzes a single transcript using the Gemini API with exponential backoff for rate limiting.
    
    Args:
        transcript (str): The call transcript to analyze.
        session_id (str): The session ID for logging purposes.

    Returns:
        list: A list of dictionaries, where each dictionary is an extracted objection.
              Returns an empty list if there's an error or no objections are found.
    """
    model = genai.GenerativeModel(
        MODEL_NAME,
        system_instruction=SYSTEM_PROMPT,
        generation_config={"response_mime_type": "application/json"}
    )
    
    max_retries = 5
    backoff_time = 2  # Start with 2 seconds

    for attempt in range(max_retries):
        try:
            prompt = f"Analyze the following transcript for session_id: {session_id}\n\nTranscript:\n---\n{transcript}"
            response = model.generate_content(prompt)
            
            # The response text should be a JSON string.
            response_json = json.loads(response.text)
            return response_json.get("objections", [])

        except genai.types.generation_types.BlockedPromptException as e:
            print(f"Warning: Prompt blocked for session {session_id}. Skipping. Reason: {e}")
            return [] # Skip this transcript
        except Exception as e:
            # This catches various errors, including potential rate limit errors
            print(f"An error occurred for session {session_id} on attempt {attempt + 1}: {e}")
            if "rate limit" in str(e).lower():
                print(f"Rate limit likely hit. Waiting for {backoff_time} seconds before retrying...")
                time.sleep(backoff_time)
                backoff_time *= 2  # Exponential backoff
            else:
                # For other errors (like JSON parsing), break and move on
                print("This was not a rate limit error. Skipping this transcript.")
                return []

    print(f"Failed to process session {session_id} after {max_retries} attempts.")
    return []

def main():
    """Main function to run the analysis pipeline."""
    configure_gemini()

    # --- Load Data and Progress ---
    try:
        df = pd.read_csv(INPUT_CSV_PATH)
        # **UPDATE**: Make column names lowercase to handle case-insensitivity (e.g., SESSION_ID vs session_id)
        df.columns = df.columns.str.lower()

        # Ensure required columns exist
        if 'session_id' not in df.columns or 'transcript' not in df.columns:
            print(f"Error: Input CSV '{INPUT_CSV_PATH}' must contain 'session_id' and 'transcript' columns.")
            return
    except FileNotFoundError:
        print(f"Error: Input file not found at '{INPUT_CSV_PATH}'")
        return

    processed_sessions = load_processed_sessions()
    all_results = []

    # Load interim results if they exist
    if os.path.exists(INTERIM_RESULTS_PATH):
        interim_df = pd.read_csv(INTERIM_RESULTS_PATH)
        all_results = interim_df.to_dict('records')
        print(f"Loaded {len(all_results)} results from the interim save file.")

    print(f"Found {len(df)} total sessions. Already processed {len(processed_sessions)}.")
    
    # --- Process Transcripts ---
    rows_to_process = df[~df['session_id'].isin(processed_sessions)]
    
    for index, row in rows_to_process.iterrows():
        session_id = row['session_id']
        transcript = row['transcript']

        print(f"\nProcessing session_id: {session_id} ({index + 1}/{len(df)})...")
        
        if pd.isna(transcript) or not transcript.strip():
            print(f"Skipping session {session_id} due to empty transcript.")
            processed_sessions.add(session_id)
            continue

        objections = analyze_transcript(transcript, session_id)

        if objections:
            print(f"Found {len(objections)} objections for session {session_id}.")
            for obj in objections:
                # Add session_id to each result
                obj['session_id'] = session_id
                all_results.append(obj)
        else:
            print(f"No objections found or error processing session {session_id}.")

        processed_sessions.add(session_id)

        # --- Auto-save progress ---
        if (index + 1) % AUTOSAVE_INTERVAL == 0:
            print("\n--- AUTOSAVING PROGRESS ---")
            save_processed_sessions(processed_sessions)
            if all_results:
                temp_df = pd.DataFrame(all_results)
                temp_df.to_csv(INTERIM_RESULTS_PATH, index=False)
            print(f"Saved progress for {len(processed_sessions)} sessions.")
            print("---------------------------\n")

    # --- Final Save and Cleanup ---
    print("\nProcessing complete. Generating final Excel file...")
    save_processed_sessions(processed_sessions) # Final save of progress

    if not all_results:
        print("No objections were found in any of the transcripts. No output file will be created.")
        return

    # Create the main results DataFrame
    results_df = pd.DataFrame(all_results)
    # Reorder columns to match the requested format
    final_columns = ['session_id', 'category_of_objection', 'resolution_status', 'dialogue_snippet', 'problem_summary']
    results_df = results_df[final_columns]

    # Create the summary DataFrame
    objection_counts = Counter(results_df['category_of_objection'])
    summary_df = pd.DataFrame(objection_counts.items(), columns=['Objection Category', 'Count'])
    summary_df = summary_df.sort_values(by='Count', ascending=False)

    # Write to Excel
    with pd.ExcelWriter(OUTPUT_EXCEL_PATH, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name='Objection Details', index=False)
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
    
    print(f"Successfully created Excel file: '{OUTPUT_EXCEL_PATH}'")

    # Clean up interim files
    if os.path.exists(INTERIM_RESULTS_PATH):
        os.remove(INTERIM_RESULTS_PATH)
    if os.path.exists(PROGRESS_FILE_PATH):
        os.remove(PROGRESS_FILE_PATH)
    print("Cleaned up temporary progress files.")


if __name__ == '__main__':
    main()
