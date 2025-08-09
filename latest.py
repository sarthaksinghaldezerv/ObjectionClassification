import pandas as pd
import google.generativeai as genai
import os
import time
import json
import pickle
from pydantic import BaseModel, Field, ValidationError
from typing import List, Literal

# --- Configuration ---
# Make sure to replace with your actual API key
API_KEY = "AIzaSyA2wy9ZiqI47EuFf0Tq-jOSGD5HoZyfTGc" 
MODEL_NAME = "gemini-2.0-flash" 
INPUT_CSV_PATH = "sample10calls.csv"
OUTPUT_CSV_PATH = "objectionsamplenewprompt10_2.0.csv"
PROGRESS_FILE_PATH = "processed_sessions.pkl"
INTERIM_RESULTS_PATH = "interim_results.csv"
AUTOSAVE_INTERVAL = 10

# --- Authenticate Gemini ---
genai.configure(api_key=API_KEY)

# --- Pydantic Schema Definitions ---
class Objection(BaseModel):
    session_id: str
    category_of_objection: Literal[
        "Company Objections", "Fees Objections", "Portfolio Overview Objections",
        "Performance Section Objections", "Mode of Investment Objections", "Category Allocation Objections",
        "Diversification Objections", "Instrument Selection Objections",
        "Dezerv Offerings Objections", "Operations Objections", "Others (including Taxation)"
    ]
    resolution_status: Literal["Resolved", "Partially Addressed", "Not Addressed"]
    dialogue_snippet: str = Field(description="The verbatim quote from the customer raising the objection. Must be long enough for context.")
    followup_dialogues: str = Field(description="The direct conversational exchange (approx. 10 lines before and 10 lines after) surrounding the objection to show the interaction and resolution attempt.")
    dialogue_timestamp: str
    problem_summary: str = Field(description="A concise summary of the customer's core issue.")
    

class TranscriptOutput(BaseModel):
    session_id: str
    objections: List[Objection]

# --- Utility Functions ---
def load_processed_sessions():
    if os.path.exists(PROGRESS_FILE_PATH):
        with open(PROGRESS_FILE_PATH, "rb") as f:
            return pickle.load(f)
    return set()

def save_processed_sessions(sessions):
    with open(PROGRESS_FILE_PATH, "wb") as f:
        pickle.dump(sessions, f)

# --- Gemini Model Setup ---
model = genai.GenerativeModel(
    MODEL_NAME,
    generation_config={"response_mime_type": "application/json"}
)

def analyze_transcript(transcript, session_id):
    prompt = f"""
    You are a meticulous and precise data extraction AI. Your task is to analyze a call transcript between a Relationship Manager (RM) and a customer. Your sole purpose is to identify and extract objections raised **by the customer only**.

    ## Reference Guide: Dezerv's Call Process and Offerings
    First, use the following document ONLY for context to understand Dezerv's internal processes, terminology, products, and sales methodology. This guide will help you accurately categorize objections and understand the conversation's flow. **DO NOT extract any objections or data from this reference guide itself.**

    <Reference_Guide>
    Dezerv Portfolio Review Call: Guiding You Towards Smarter Wealth Management
---------------------------------------------------------------------------
Dezerv offers exclusive portfolio review calls to potential clients who download our "Wealth Monitor" app. During this personalised session, our Relationship Managers (RMs) help you evaluate your current portfolio, identify areas for improvement, and demonstrate how Dezerv's solutions can optimise your investments to achieve your financial goals.
* * * * *

### Understanding Our Process: What to Expect During Your Call

Your portfolio review call is structured to provide a comprehensive and insightful experience. Here's a breakdown of each section:

#### RM Introduction

Your RM will begin by introducing themselves, aiming to build a trusting and comfortable rapport right from the start.

#### Dezerv Introduction

We'll provide a concise overview of Dezerv's journey, highlighting our AUM (Assets Under Management) and the total number of clients we serve. This brief introduction aims to establish our credibility and scale.

#### Client Introduction

This segment is all about you. We'll create a relaxed environment to understand your current investment philosophy and the specific objectives you have for your portfolio.

#### Portfolio Overview

In this section, your RM will provide a clear overview of your total portfolio under review, encompassing assets across all family members. Our goal here is to ensure complete transparency and accuracy. We'll present:

-   Invested Amount: The total capital you've put into your investments.

-   Current Value: The current market value of your portfolio.

-   Portfolio Breakdown: A detailed categorisation of your assets, including:

-   Stocks & ETFs

-   Equity Mutual Funds

-   Fixed Income Mutual Funds

-   Bank Account Details (for a holistic view of your liquid assets).

Beyond just the numbers, we'll discuss your current asset allocation and evaluate whether it's truly aligned with your financial goals and risk appetite. We'll also confirm that these reflected portfolio values are accurate and that any assets not included in this review, perhaps held elsewhere, are properly accounted for. This ensures we have a precise understanding of your complete financial picture.

#### Performance Overview

In this crucial section, your RM will present a clear picture of your portfolio's current performance. Our primary goal here is to identify and establish the room for improvement within your investments.

We'll begin by showcasing your portfolio's overall performance directly against its relevant benchmark performance. This will allow us to observe whether your portfolio is underperforming, on par with, or outperforming the benchmark.

Crucially, we'll introduce the concept of "missed gains." To illustrate this, all the transactions you've made in your portfolio are replicated within the respective benchmarks of those instruments. The difference between the current value of your portfolio and its benchmark's value reveals these missed gains. For instance, if your portfolio is outperforming its benchmark by a modest 0-1% or even 1-3%, we'll project a target performance of 2% or 3% above the benchmark, clearly highlighting the potential gains you might have missed by not optimising your portfolio.

* * * * *

### Unpacking Performance: Factors Influencing Your Returns

Performance is a direct result of the processes and methodologies used to build and manage your portfolio. In this section, we'll delve into the key factors that may be negatively impacting your returns and demonstrate how Dezerv addresses these challenges.

#### Mode of Investment

-   Self-Managed: If you manage your investments, we'll explore your current process. We'll discuss the costly consequences of mistakes and suggest the benefits of professional expertise if your current approach is suboptimal.

-   Advisor/Distributor: For those working with an advisor or distributor, we'll help you assess whether you're receiving adequate value for the fees you pay. This often ties into any underperformance or inefficiencies we identify in your portfolio.

#### Category Allocation

Effective portfolio management requires dynamically adjusting category allocations based on changing market conditions. This proactive approach is crucial for controlling risk and enhancing overall performance. We'll highlight if your current portfolio lacks this dynamic adjustment and explain how Dezerv's strategies can expertly manage this for you.

#### Diversification

Establishing clear diversification guardrails is essential for preventing over- or under-concentration and ensuring better portfolio management. We'll evaluate your portfolio based on two critical parameters:

-   Total Number of Instruments: Is your portfolio too fragmented or too concentrated?

-   Allocation Across Instruments: Are Your Investments Appropriately Distributed to Mitigate Risk?

Total Number of Instruments:

-   Funds
-   Under: Less than 5
-   Ideal: 5 to 12
-   Over: More than 12
-   Stocks
-   Under: Less than 15
-   Ideal: 15 to 25
-   Over: More than 25
#### Instrument Selection
Optimal instrument selection should be driven by data and robust analysis, not solely by past performance. Your RM will explore the rationale behind your current instrument choices and provide Dezerv's expert perspective on them. Here's how we'll do this:
-   For Funds:
-   Multiple Funds in the Same Category: (e.g., more than four funds in large-cap or mid-cap categories). This can lead to unnecessary complexity and diluted returns.
-   Sectoral Funds: We'll discuss the difficulty of timing sector-specific movements and how mutual fund managers can achieve this more efficiently, without transaction costs.
-   Heavily Underperforming Funds with High Allocation: We'll inquire about the rationale for not rebalancing these funds and their impact on your overall returns.
-   Outperforming Funds with Small Allocations: These funds often don't contribute meaningfully to the overall portfolio due to their minimal allocation.
-   IDCW-R/P Funds (Income Distribution cum Capital Withdrawal - Reinvestment/Payout): We'll explain why these funds can be tax-inefficient, as dividends are taxed at your income slab.
-   For Stocks:
-   Total Number of Stocks: A higher number of individual stocks can make a portfolio more challenging to manage effectively.
-   Stocks with Small Allocations: These often fail to make a significant contribution to your overall portfolio performance.
-   Your Stock Selection Approach: We'll delve into your methodology for choosing individual stocks.
* * * * *
### Dezerv Solutions: Tailored for Your Success
#### Summary
After a thorough review, your RM will summarise the key pain points identified in your portfolio. We'll then seamlessly transition to showcasing Dezerv's offerings and how our solutions can help you better manage your investments and achieve your financial goals.
#### Dezerv Offerings
This section outlines what Dezerv brings to the table, starting with our core approach to wealth management:
-   Active Oversight: Our future-focused, data-driven model constantly monitors the market and makes necessary changes as required to keep your portfolio aligned with changing market conditions.
-   Automated Execution: Our centralised technology handles all portfolio transactions, reducing execution time and offering a truly hands-off investment experience.
-   Dedicated Team: You'll have a dedicated team of client partners supporting you throughout your wealth creation journey.
Your RM will then detail Dezerv's investment strategies, explaining how we can manage your entire portfolio based on your unique goals and risk appetite.
-   Equity:
-   A robust portfolio of active and passive mutual funds, designed with the objective of outperforming the benchmark in the long run.
-   Funds are selected through a data-driven process, ensuring complete alignment of interest.
-   This will form the core of your portfolio and will be explained in detail.
-   Fixed Income:
-   Consider this your "sleep well at night" money or emergency corpus. The aim here isn't high returns, but capital preservation through inflation-beating returns, outperforming traditional FDs. It also helps cushion your portfolio during market downturns.
-   Composed of listed, secured bonds from companies with strong balance sheets.
-   Offers a gross yield of approximately 10%, with no lock-ins and liquidity on call (T+7 days).
Following this, the RM will delve deeper into how we manage our equity strategies, directly comparing them against the four critical factors used to critique your current portfolio:
#### Dezerv Category Allocation
Client Takeaway: Dezerv actively takes calculated decisions to align your portfolio with market dynamics and capitalise on emerging opportunities.
-   In addition to our sophisticated fund selection model, we actively track markets, identify opportunities, and continuously align your portfolio with changing market conditions.
-   While we closely monitor market events, we only make portfolio changes when the opportunity is significant enough to offset rebalancing costs (like taxes and exit loads).
-   For instance, during the US Banking crisis in 2023 (Silicon Valley Bank), the small-cap index dropped by approximately 12% without any fundamental changes. Our model recommended increasing exposure to small caps, which greatly benefited our clients as small caps rallied by about 28% afterwards.
#### Dezerv Diversification
Dezerv has established clear guardrails within its strategies to prevent extreme outcomes and control the overall risk of your portfolio.
-   Portfolio Level:
-   Our Allocation: Typically 5--12 funds within one strategy.
-   How this helps: This helps us maximise returns while managing the portfolio efficiently.
-   AMC (Asset Management Company) Level:
-   Our Allocation: A maximum of 40% allocation in a single AMC.
-   How this helps: This reduces the risk of potential underperformance or adverse events affecting a specific AMC.
-   Instrument Level:
-   Our Allocation:
-   Maximum 25% allocation in a single instrument.
-   Minimum 5% allocation in a single instrument.
-   How this helps: This avoids concentration risk and protects against large corrections, while also reducing over-diversification and ensuring each instrument's performance meaningfully impacts the portfolio.
#### Dezerv Instrument Selection
Client Takeaway: Dezerv adopts a future-focused, data-backed approach to constructing portfolios.
-   Fund performance is a function of:
-   The current macroeconomic environment.
-   The mutual fund's underlying portfolio and its alignment with overall market conditions.
-   At Dezerv, we follow a rigorous data-driven approach, examining over 60 macro and microeconomic factors to build your portfolio.
-   We'll share past success stories to illustrate the effectiveness of our active fund selection process.
After covering all four performance factors, the RM will highlight how this disciplined, data-driven approach has delivered strong returns in Dezerv's Equity Revival Strategy (ERS).
#### Dezerv Performance
Client Takeaway: Dezerv's active management has delivered tangible outperformance for clients over the last three years.
-   As a direct result of our fund selection model, we've been able to outperform the markets by approximately 4% (net of fees), with lower volatility (down-capture) than the market.
-   "Down-capture" refers to the percentage drop in our portfolio when the market declines by 100 points.
-   This ultimately allows us to create superior net outperformance for our clients.
-   Note: For return-conscious clients, focus on the outperformance. For risk-averse investors, the lower down-capture is a compelling talking point.
Once Dezerv's performance is discussed, the RM will compare your portfolio's performance since September 1, 2022, against Dezerv's Equity Revival Strategy. This is done by replicating your cash flows from that date within the Dezerv ERS, using your September 1, 2022, portfolio value as the starting point for both comparisons.
#### Dezerv vs. Client Portfolio
Client Takeaway: Dezerv's active management approach would have delivered better returns in your portfolio since September 2022.
-   Our fund selection model and active portfolio management consistently help create outperformance for our clients.
-   If you had invested with us since September 2022, you could have gained X lakhs in addition to your current returns.
-   This outperformance is also net of fees, as our daily NAV (Net Asset Value) is already adjusted for all charges.
-   Note: This chart is separate from the "missed gains" calculation on the first slide. There, we compare your portfolio against its fund benchmarks; here, we compare it directly against our ERS strategy.
* * * * *
### How to Get Started with Dezerv
Once the RM has discussed Dezerv's strategies and how we manage them, we'll explain the operational steps for you to start working with us. Dezerv offers Portfolio Management Services (PMS), which requires a minimum commitment of INR 50 lakhs.
-   If you hold direct mutual funds, we can migrate them directly to your PMS account and gradually begin rebalancing your portfolio based on a thorough cost-benefit analysis.
-   Since migrating a portfolio directly into Dezerv's equity revival strategy can initially impact its overall performance, Dezerv has launched the Capital Reserve strategy. This acts as an interim holding for your current instruments before they are fully transitioned into Dezerv's dedicated Equity and Debt strategies.
-   Alternatively, you can choose to redeem from your current investments or provide fresh capital to invest directly into our dedicated strategies.
#### Two Ways to Begin Your Wealth Management Journey:

Client Takeaway: Dezerv offers flexible options to seamlessly transition your wealth management.
-   We can migrate your existing portfolio and gradually align it with the current market environment and your investment objectives. To facilitate this, your portfolio will first move into our Capital Reserve strategy, from where our investment team will gradually consolidate it into our dedicated strategies.
-   Alternatively, you can rebalance part of your portfolio now or provide fresh capital to invest directly into our dedicated strategies.
Finally, the RM will discuss Dezerv's fee terms for portfolio management. We offer two transparent fee structures:
-   Fixed Fees: Charged as a percentage of your Assets Under Management (AUM).
-   Profit Sharing: Charged on the profits generated, with a high watermark ensuring you only pay on new gains.
Dezerv's fee structure
-   AUM 50 Lakhs - 1 Crore: 10% profit sharing OR 1% fixed fee.
-   AUM 1 Crore - 5 Crores: 8% profit sharing OR 0.8% fixed fee.
-   AUM 5 Crores and onwards: 5% profit sharing OR 0.5% fixed fee.
You can choose either of these two fee structures.
#### Fees
Client Takeaway: Dezerv offers a transparent fee structure that's fully aligned with your financial goals.
-   Our fee structure reflects our strong belief in the alignment of interest with our clients. We offer two clear options:
-   A profit-share-based plan, where we only charge 10% of the profits we generate for you. This ensures our fees are directly tied to the returns we deliver, aligning our interests perfectly.
-   A fixed-fee-based plan, allowing you to set your costs at a flat 1%, making it predictable.
Note: When discussing fees, avoid comparing them directly with regular mutual funds. Instead, focus on the value for money Dezerv provides and how our investment approach is superior to that of an average distributor. Comparing our fees to other PMS peers will highlight our cost efficiency within the industry.
    </Reference_Guide>

    -----
    
    ## Primary Task: Extract Customer Objections from the Call Transcript
    Now, adhering to the "Golden Rule" below, analyze the following call transcript. All your outputs MUST come exclusively from this transcript.
    ## The Golden Rule: The Transcript is the ONLY Source of Truth
    - **YOU MUST NOT USE THE EXAMPLES OR DESCRIPTIONS FROM THE CATEGORIES BELOW IN YOUR OUTPUT.** They are for classification guidance only.
    - Every field in your JSON output (`dialogue_snippet`, `problem_summary`, etc.) MUST be derived **exclusively** from the provided transcript text.
    - If you see a concept mentioned in the category descriptions (e.g., "high fees") but the customer does not explicitly state it in the transcript, you **MUST NOT** create an objection for it.
    - Only include objections that are **explicitly** raised by the customer in the transcript.
    - **DO NOT HALLUCINATE. DO NOT INVENT. DO NOT ASSUME.** If no customer objections are found, you must return an empty list.

    ---
    ## Output Specification: Structured JSON
    Your response MUST be a single, valid JSON object that strictly adheres to the following Pydantic-style schema. Do not add any text or markdown before or after the JSON.

    ```json
    {{
      "session_id": "string",
      "objections": [
        {{
          "session_id": "string",
          "category_of_objection": "string (Enum)",
          "resolution_status": "string (Enum)",
          "dialogue_snippet": "string",
          "followup_dialogues": "string",
          "dialogue_timestamp": "string",
          "problem_summary": "string"
        }}
      ]
    }}
    ```
    
    ---
    ## Field Definitions & Rules:

    - **session_id (string)**: The unique identifier for the call. THIS MUST BE INCLUDED IN THE TOP-LEVEL OBJECT AND IN **EACH** INDIVIDUAL OBJECTION OBJECT.
    - **objections (List[Object])**: A list of all distinct objections raised **by the customer**.

    - **objections[].category_of_objection (string)**: Classify the objection into one of the 11 categories defined below.
    - **objections[].resolution_status (string)**: Must be one of:
        - `Resolved`: The RM provides a direct and complete answer addressing the customer's specific concern.
        - `Partially Addressed`: The RM gives an incomplete, vague, or tangential answer that doesn't fully satisfy the concern.
        - `Not Addressed`: The RM ignores, deflects, or completely fails to answer the customer's objection.
    
    - **objections[].dialogue_snippet (string)**: The verbatim quote from the **customer** raising the objection. This must be an exact quote from the transcript and long enough to provide context.
    - **objections[].followup_dialogues (string)**: Extract the surrounding conversation (approximately 5 lines before and 5 lines after the objection) to provide context for how the objection was handled. This must be a direct quote from the transcript.
    - **objections[].dialogue_timestamp (string)**: The timestamp corresponding to the `dialogue_snippet`.
    - **objections[].problem_summary (string)**: A brief, neutral summary of the customer's core problem or question, based *only* on the transcript.

    ---
    ## Objection Categories for Classification

    ### 1. Company Objections
    Concerns about Dezerv's credibility, reputation, age, or business model.
    **Triggers**: Customer questions about the company's short track record (est. 2021), its VC-backed status, founders' history, lack of brand recognition, regulatory status, data privacy, or lack of a local physical office.

    ### 2. Fees Objections
    Concerns about pricing, fee structure (fixed vs. profit sharing), calculations, value for money, or hidden charges.
    **Triggers**: Customer confusion over profit sharing vs. fixed fees, claims that fees are too high compared to competitors or existing advisors, questions about how fees are charged, how the high-watermark works, or inquiries about GST and other hidden costs.

    ### 3. Portfolio Overview Objections
    Disputes or questions about the basic portfolio data being reviewed.
    **Triggers**: Customer states their portfolio value is incorrect, that assets are missing, or questions the inclusion of family members' portfolios. They may also ask about the ideal asset allocation or why they need to disclose certain assets like bank balances.

    ### 4. Performance Section Objections
    Disputes or confusion regarding the performance metrics of the client's current portfolio.
    **Triggers**: Customer claims their return figures seem wrong (e.g., "My return on another app is different"), questions the benchmarks being used, or expresses confusion about the "missed gains" calculation.

    ### 5. Mode of Investment Objections
    Concerns about the client's current investment method (e.g., direct vs. regular funds).
    **Triggers**: Customer asks to understand the difference between regular and direct plans, is unaware of embedded commissions in their regular funds, or questions how Dezerv's model differs or provides better alignment.

    ### 6. Category Allocation Objections
    Concerns about the proposed asset allocation strategy, especially regarding market caps or rebalancing.
    **Triggers**: Customer fears that portfolio rebalancing ("churning") will lead to high taxes, or they believe a static allocation (e.g., "mid/small caps are always better") is superior to a dynamic one.

    ### 7. Diversification Objections
    Resistance to recommendations about the number of instruments in the portfolio.
    **Triggers**: Customer is hesitant to sell existing holdings due to tax implications or emotional attachment, or is uncomfortable concentrating capital into fewer, high-conviction instruments.

    ### 8. Instrument Selection Objections
    Disagreement with specific buy/sell recommendations for funds or stocks.
    **Triggers**: Customer objects to selling a fund that has performed well for them, questions the rationale for selling a specific fund (e.g., a thematic or sectoral one), or is concerned about the tax impact of a specific trade.

    ### 9. Dezerv Offerings Objections
    Concerns or unrealistic expectations about Dezerv's projected returns or investment strategy.
    **Triggers**: Customer demands a specific high return (e.g., "I need at least 25%"), is skeptical that Dezerv can outperform their current setup, or questions the logic of active management.

    ### 10. Operations Objections
    Concerns about the logistics of investing with Dezerv.
    **Triggers**: Customer asks how the portfolio migration process works, why a Demat account is needed, or states they have no fresh capital to invest.

    ### 11. Others (including Taxation)
    Any other objection not fitting the categories above.
    **Triggers**: General concerns about the tax implications of rebalancing (STCG/LTCG), questions about RM continuity, or other miscellaneous topics.

    ---
    ## FINAL INSTRUCTION: ANALYZE THE FOLLOWING TRANSCRIPT
    Remember the Golden Rule. The transcript is your only reality. Base all outputs strictly on the text provided below.

    **Session ID**: {session_id}
    
    **Transcript**:
    ```
    {transcript}
    ```
    """
    
    max_retries = 3
    backoff = 2

    for attempt in range(max_retries):
        try:
            response = model.generate_content(prompt)
            cleaned_json_text = response.text.strip().replace("```json", "").replace("```", "")
            response_json = json.loads(cleaned_json_text)

            # This block adds the session_id to each objection before validation,
            # making the code robust against the AI's common mistake.
            if "objections" in response_json and isinstance(response_json["objections"], list):
                top_level_session_id = response_json.get("session_id", session_id)
                for obj in response_json["objections"]:
                    if "session_id" not in obj:
                        obj["session_id"] = top_level_session_id
            
            parsed = TranscriptOutput(**response_json)
            
            return parsed.objections

        except genai.types.generation_types.BlockedPromptException as e:
            print(f"Prompt blocked for session {session_id}. Reason: {e}")
            return []
        except (json.JSONDecodeError, ValidationError) as e:
            print(f"Data parsing error for session {session_id} (Attempt {attempt+1}): {e}")
            time.sleep(backoff)
            backoff *= 2
        except Exception as e:
            print(f"An unexpected error occurred for session {session_id} (Attempt {attempt+1}): {e}")
            time.sleep(backoff)
            backoff *= 2

    print(f"Failed to process session {session_id} after {max_retries} retries.")
    return []

def main():
    if not os.path.exists(INPUT_CSV_PATH):
        print(f"Error: Input file not found at {INPUT_CSV_PATH}")
        return

    df = pd.read_csv(INPUT_CSV_PATH)
    df.columns = [col.strip().lower() for col in df.columns]

    # === CHANGE 1: Update required columns check ===
    required_cols = ['session_id', 'transcript', 'fixit_url', 'session_url']
    if not all(col in df.columns for col in required_cols):
        missing_cols = [col for col in required_cols if col not in df.columns]
        print(f"Error: Input CSV is missing required columns: {', '.join(missing_cols)}")
        return

    processed_sessions = load_processed_sessions()
    all_results = []

    if os.path.exists(INTERIM_RESULTS_PATH):
        try:
            interim_df = pd.read_csv(INTERIM_RESULTS_PATH)
            all_results = interim_df.to_dict("records")
        except pd.errors.EmptyDataError:
            all_results = []

    rows_to_process = df[~df['session_id'].astype(str).isin(processed_sessions)]

    total_to_process = len(rows_to_process)
    if total_to_process == 0:
        print("No new sessions to process.")
        return

    print(f"Starting processing for {total_to_process} new sessions...")

    for i, (index, row) in enumerate(rows_to_process.iterrows()):
        session_id = str(row['session_id'])
        transcript = row['transcript']

        # === CHANGE 2: Get the new URL data from the current row ===
        fixit_url = row.get('fixit_url', '')
        one_hundred_ms_url = row.get('session_url', '')

        if pd.isna(transcript) or not str(transcript).strip():
            processed_sessions.add(session_id)
            continue

        objections = analyze_transcript(transcript, session_id)

        # === CHANGE 3: Add the new URL data to each objection dictionary ===
        for obj in objections:
            objection_dict = obj.model_dump()
            objection_dict['fixit_url'] = fixit_url
            objection_dict['session_url'] = one_hundred_ms_url
            all_results.append(objection_dict)

        processed_sessions.add(session_id)

        print(f"\rProgress: {i + 1}/{total_to_process} sessions processed.", end="")

        if (i + 1) % AUTOSAVE_INTERVAL == 0 and all_results:
            pd.DataFrame(all_results).to_csv(INTERIM_RESULTS_PATH, index=False)
            save_processed_sessions(processed_sessions)

    if all_results:
        final_df = pd.DataFrame(all_results)
        final_df.to_csv(OUTPUT_CSV_PATH, index=False)
        print(f"\n\n✅ Success! Saved final output with {len(final_df)} objections to {OUTPUT_CSV_PATH}")
    else:
        print("\n\nNo objections were found in any of the processed transcripts.")

    if os.path.exists(INTERIM_RESULTS_PATH):
        os.remove(INTERIM_RESULTS_PATH)
    if os.path.exists(PROGRESS_FILE_PATH):
        os.remove(PROGRESS_FILE_PATH)


if __name__ == "__main__":
    main()