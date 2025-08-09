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
INPUT_CSV_PATH = "sample1.csv"
OUTPUT_CSV_PATH = "objectionsamplenewprompt.csv"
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
    followup_dialogues: str = Field(description="The direct conversational exchange (approx. 5 lines before and 5 lines after) surrounding the objection to show the interaction and resolution attempt.")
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

    ## The Golden Rule: The Transcript is the ONLY Source of Truth
    - **YOU MUST NOT USE THE EXAMPLES OR DESCRIPTIONS FROM THE CATEGORIES BELOW IN YOUR OUTPUT.** They are for classification guidance only.
    - Every field in your JSON output (`dialogue_snippet`, `problem_summary`, etc.) MUST be derived **exclusively** from the provided transcript text.
    - If you see a concept mentioned in the category descriptions (e.g., "high fees") but the customer does not explicitly state it in the transcript, you **MUST NOT** create an objection for it.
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

    if 'session_id' not in df.columns or 'transcript' not in df.columns:
        print("Error: CSV must contain 'session_id' and 'transcript' columns.")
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

        if pd.isna(transcript) or not str(transcript).strip():
            processed_sessions.add(session_id)
            continue

        objections = analyze_transcript(transcript, session_id)

        for obj in objections:
            all_results.append(obj.model_dump())

        processed_sessions.add(session_id)
        
        # A minimal progress indicator
        print(f"\rProgress: {i + 1}/{total_to_process} sessions processed.", end="")

        if (i + 1) % AUTOSAVE_INTERVAL == 0 and all_results:
            pd.DataFrame(all_results).to_csv(INTERIM_RESULTS_PATH, index=False)
            save_processed_sessions(processed_sessions)

    # Final save
    if all_results:
        final_df = pd.DataFrame(all_results)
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