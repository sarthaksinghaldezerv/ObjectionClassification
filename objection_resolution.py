import pandas as pd
import google.generativeai as genai
import os
import time
import json
import pickle
from pydantic import BaseModel, Field, ValidationError
from typing import List, Literal

# --- Configuration ---
API_KEY = "AIzaSyA2wy9ZiqI47EuFf0Tq-jOSGD5HoZyfTGc"
MODEL_NAME = "gemini-2.0-flash"  # or "gemini-1.5-flash-latest", "gpt-4o-mini", etc.
INPUT_CSV_PATH = "sample10calls.csv"
OUTPUT_CSV_PATH = "objections_with_reasoning.csv"
CONTEXT_FILE_PATH = "Dezerv_Context.txt"
PROGRESS_FILE_PATH = "processed_sessions_global.pkl"
INTERIM_RESULTS_PATH = "interim_results_global.csv"
AUTOSAVE_INTERVAL = 5

# --- Authenticate Gemini ---
genai.configure(api_key=API_KEY)

# --- Pydantic Models for the Two-Pass Workflow ---

class IdentifiedObjection(BaseModel):
    session_id: str
    category_of_objection: Literal[
        "Company Objections", "Fees Objections", "Portfolio Overview Objections",
        "Performance Section Objections", "Mode of Investment Objections", "Category Allocation Objections",
        "Diversification Objections", "Instrument Selection Objections",
        "Dezerv Offerings Objections", "Operations Objections", "Others (including Taxation)"
    ]
    dialogue_snippet: str = Field(description="The verbatim quote from the customer raising the objection.")
    dialogue_timestamp: str
    problem_summary: str = Field(description="A concise summary of the customer's core issue.")

class ResolutionResult(BaseModel):
    resolution_status: Literal["Resolved", "Partially Addressed", "Not Addressed"]
    status_reasoning: str = Field(description="A brief explanation of the logic for why the resolution_status was chosen.")
    rm_resolution_snippet: str = Field(description="The complete and verbatim response from the Dezerv Representative that addresses the objection.")
    followup_dialogues: str = Field(description="The conversational exchange (approx. 10 lines) where the objection was addressed.")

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

# --- Function for Pass 1: Identify All Objections ---
def identify_objections(transcript: str, session_id: str, context: str) -> List[IdentifiedObjection]:
    prompt = f"""
    You are a meticulous data extraction AI. Your task is to analyze a call transcript and identify every distinct objection or critical question raised by the Customer/Client only.

    ## Reference Guide: Dezerv's Call Process and Offerings
    Use the following document ONLY for context. DO NOT extract any data from this guide.
    <Reference_Guide>
    {context}
    </Reference_Guide>
    ---
    ## Primary Task: Identify All Customer Objections
    Read the entire transcript below and extract every unique customer objection into a list. Do NOT determine the resolution status yet.

    ### Speaker Filtering Rule (CRITICAL)
    - Extract objections from the **Customer/Client ONLY**.
    - The Dezerv Representative can be `RM`, `Client Partner`, or `Sales Agent`. Do NOT extract objections from them.

    ## Output Specification: Structured JSON
    Your response MUST be a single, valid JSON object with a root key "objections" containing a list of objection objects.
    ```json
    {{
      "objections": [
        {{
          "category_of_objection": "string (Enum)",
          "dialogue_snippet": "string",
          "dialogue_timestamp": "string",
          "problem_summary": "string"
        }}
      ]
    }}
    ```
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
    **Transcript**:
    ```
    {transcript}
    ```
    """
    try:
        response = model.generate_content(prompt)
        data = json.loads(response.text.strip().replace("```json", "").replace("```", ""))
        return [IdentifiedObjection(session_id=session_id, **obj) for obj in data.get("objections", [])]
    except Exception as e:
        print(f"\nError in Pass 1 for session {session_id}: {e}")
        return []

# --- Function for Pass 2: Check Global Resolution for One Objection ---
def check_global_resolution(transcript: str, objection: IdentifiedObjection) -> ResolutionResult:
    prompt = f"""
    You are a logical resolution analysis AI. You will be given a full call transcript and a specific customer objection. Your task is to analyze the entire transcript to determine if, how, and where this objection was resolved, and to explain your reasoning.

    ## Full Call Transcript to Analyze:
    ```
    {transcript}
    ```
    ---
    ## Specific Customer Objection to Check:
    - **Time of Objection**: {objection.dialogue_timestamp}
    - **Objection Summary**: {objection.problem_summary}
    - **Customer's Exact Words**: "{objection.dialogue_snippet}"
    ---
    ## Your Task:
    1.  Read the **entire transcript** from start to finish.
    2.  Search for any dialogue from the Dezerv Representative (RM/Client Partner/Sales Agent) that addresses the specific objection.
    3.  **Determine the `resolution_status`**: Decide if the objection was 'Resolved', 'Partially Addressed', or 'Not Addressed' based on the RM's response anywhere in the call.
    4.  **Provide `status_reasoning` (CRITICAL)**: In one or two sentences, explain the logic for your `resolution_status` choice. For example: "The status is Resolved because the RM directly answered the customer's question about the high-watermark with a clear example." or "The status is Partially Addressed because the RM confirmed fees are high but did not justify the value." If not addressed, state that the RM never returned to the topic.
    5.  **Extract `rm_resolution_snippet`**: This must be the verbatim quote from the Dezerv Representative that directly answers the objection.
    6.  **Extract `followup_dialogues`**: This should be the broader conversational exchange (approx. 10 lines) around the resolution to provide context.
    7.  Return your findings in the specified JSON format. Everything must be derived from the transcript only.

    ## Output Specification: Structured JSON
    Your response MUST be a single, valid JSON object.
    ```json
    {{
      "resolution_status": "string (Enum: 'Resolved', 'Partially Addressed', 'Not Addressed')",
      "status_reasoning": "string",
      "rm_resolution_snippet": "string",
      "followup_dialogues": "string"
    }}
    ```
    """
    try:
        response = model.generate_content(prompt)
        data = json.loads(response.text.strip().replace("```json", "").replace("```", ""))
        return ResolutionResult(**data)
    except Exception as e:
        print(f"\nError in Pass 2 for objection '{objection.problem_summary[:30]}...': {e}")
        return ResolutionResult(
            resolution_status="Not Addressed",
            status_reasoning="Error during analysis.",
            rm_resolution_snippet="Error during analysis.",
            followup_dialogues="Error during analysis."
        )

# --- Main Orchestration Logic ---
def main():
    if not os.path.exists(INPUT_CSV_PATH):
        print(f"Error: Input file not found at {INPUT_CSV_PATH}")
        return

    try:
        with open(CONTEXT_FILE_PATH, "r", encoding="utf-8") as f:
            dezerv_context = f.read()
    except FileNotFoundError:
        print(f"Error: Context file not found at '{CONTEXT_FILE_PATH}'")
        print("Please create this file in the same directory and paste your Dezerv script into it.")
        return

    df = pd.read_csv(INPUT_CSV_PATH)
    df.columns = [col.strip().lower().replace(' ', '_') for col in df.columns]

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

    print(f"Starting two-pass processing for {total_to_process} new sessions...")

    for i, (index, row) in enumerate(rows_to_process.iterrows()):
        session_id = str(row['session_id'])
        transcript = row['transcript']
        fixit_url = row.get('fixit_url', '')
        session_url = row.get('session_url', '')

        if pd.isna(transcript) or not str(transcript).strip():
            processed_sessions.add(session_id)
            continue

        print(f"\n({i+1}/{total_to_process}) Processing Session: {session_id}")

        print(f"  -> Pass 1: Identifying objections...")
        identified_objections = identify_objections(transcript, session_id, dezerv_context)

        if not identified_objections:
            print(f"  -> No objections found.")
            processed_sessions.add(session_id)
            continue

        print(f"  -> Found {len(identified_objections)} objections. Starting Pass 2 for each.")

        for j, objection in enumerate(identified_objections):
            print(f"    -> Pass 2 ({j+1}/{len(identified_objections)}): Checking '{objection.problem_summary[:40]}...'")
            resolution_result = check_global_resolution(transcript, objection)

            final_objection_data = {
                **objection.model_dump(),
                **resolution_result.model_dump(),
                'fixit_url': fixit_url,
                'session_url': session_url
            }
            all_results.append(final_objection_data)

        processed_sessions.add(session_id)

        if (i + 1) % AUTOSAVE_INTERVAL == 0 and all_results:
            pd.DataFrame(all_results).to_csv(INTERIM_RESULTS_PATH, index=False)
            save_processed_sessions(processed_sessions)
            print("\n--- AUTOSAVED progress ---")

    if all_results:
        final_df = pd.DataFrame(all_results)
        # Reorder columns for a cleaner output file
        column_order = [
            'session_id', 'fixit_url', 'session_url', 'category_of_objection',
            'resolution_status', 'status_reasoning', 'problem_summary', 'dialogue_snippet',
            'rm_resolution_snippet', 'followup_dialogues', 'dialogue_timestamp'
        ]
        final_df_cols = [col for col in column_order if col in final_df.columns]
        final_df = final_df[final_df_cols]

        final_df.to_csv(OUTPUT_CSV_PATH, index=False)
        print(f"\n\n✅ Success! Saved final output with {len(final_df)} objections to {OUTPUT_CSV_PATH}")
    else:
        print("\n\nNo objections were found in any of the processed transcripts.")

    # Cleanup
    if os.path.exists(INTERIM_RESULTS_PATH):
        os.remove(INTERIM_RESULTS_PATH)
    if os.path.exists(PROGRESS_FILE_PATH):
        os.remove(PROGRESS_FILE_PATH)


if __name__ == "__main__":
    main()