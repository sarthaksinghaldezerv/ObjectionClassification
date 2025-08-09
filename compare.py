import pandas as pd
import google.generativeai as genai
import os
import time
import json
import pickle
from pydantic import BaseModel
from typing import List, Literal

# --- Configuration ---
API_KEY = "AIzaSyD-oKxT4ZKjEtbdALK0Ba536wM81FDQCUg"
MODEL_NAME = "gemini-2.0-flash"
INPUT_FILES = [("january.csv", "objection_analysis_january.csv"), 
               ("july.csv", "objection_analysis_july.csv")]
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
    dialogue_snippet: str
    dialogue_timestamp: str
    problem_summary: str

class TranscriptOutput(BaseModel):
    session_id: str
    objections: List[Objection]

# --- Utility Functions ---
def load_processed_sessions(progress_file_path):
    if os.path.exists(progress_file_path):
        with open(progress_file_path, "rb") as f:
            return pickle.load(f)
    return set()

def save_processed_sessions(sessions, progress_file_path):
    with open(progress_file_path, "wb") as f:
        pickle.dump(sessions, f)

# --- Gemini Model Setup ---
model = genai.GenerativeModel(
    MODEL_NAME,
    generation_config={"response_mime_type": "application/json"}
)

def analyze_transcript(transcript, session_id):
    prompt = f"""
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
    Must be one of: `"Resolved"`, `"Partially Addressed"`, `"Not Addressed"`. This status should reflect how the RM or sales agent or Client Partner addressed the customer's objection. It should be strictly checked from the transcript that whether or not the RM or sales agent or Client Partner provided a clear, comprehensive answer to the customer's objection. 

  - **objections[].dialogue_snippet (string)**: The verbatim quote from the customer raising the objection, including maximum surrounding text for context. It is really important to capture the customer's exact words and surrounding text to get an idea of the context in which the objection was raised.

  - **objections[].dialogue_timestamp (string)**: The timestamp of the verbatim quote.

  - **objections[].problem_summary (string)**: A summary of the customer's core issue explained.

---

### Core Analysis and Processing Rules

**Customer Focus**: Your analysis must exclusively capture objections, questions, and concerns stated or clearly implied by the customer only. Do not include anything raised by the RM, Sales Agent, or Client Partner.

**Contextual Understanding**: Ensure that the `dialogue_snippet` captures enough context to understand the objection. It should be a direct quote from the customer, not a paraphrase. Also at the point where the customer raises this objection, give me 5 lines of conversation before that point and 5 lines after that point.


**Evidence-Based**: Every identified objection object in the list must be directly supported by a `dialogue_snippet` from the transcript.

**No Hallucination**: Do not invent or assume objections. If no objections are present, return an empty list for the `objections` key.

**Define Resolution Status**:
- **Resolved**: The RM or sales agent or Client Partner provides a clear, comprehensive answer, and the customer acknowledges satisfaction (e.g., "Okay, that makes sense," "Got it.").
- **Partially Addressed**: The RM's or sales agent’s or client partner’s answer is incomplete or evasive, or the customer continues to express confusion.
- **Not Addressed**: The RM (or Sales Agent or Client Partner) ignores or deflects the customer's objection.

**Contextual Snippets**: Ensure the `dialogue_snippet` is long enough to provide context but focuses on the customer's exact words.

---

## Objection Categories (For `category_of_objection` field)

You must classify each identified objection into one of the following 11 categories.

### 1. Company Objections
Concerns regarding the credibility, reputation, stability, or operational model of Dezerv.

**Triggers**:  
Short track record (company established March 2021), VC-backed/not profitable status, founders' history (IIFL), lack of brand recognition, regulatory status, team credentials, lack of a local physical office, comparison to competitors (Groww, Zerodha), data privacy.

**Examples**:  
"You're a new company, how can I trust you?",  
"What happens if you shut down since you're loss-making?",  
"I've never heard of Dezerv before."

---

### 2. Fees Objections
Concerns related to pricing, fee structure (fixed vs. profit sharing), fee calculation, perceived value for cost, hidden charges, and GST.

**Triggers**:  
Confusion over the profit sharing model, belief that fees are too high, questions about fees during underperformance, comparison to costs of existing advisors or direct funds, how fees are physically paid, high-watermark calculation, fee negotiation.

**Examples**:  
"So you take 10% of all my returns?",  
"That's too expensive.",  
"Are there any hidden charges?".

---

### 3. Portfolio Overview Objections
Questions or disagreements about the initial portfolio data being reviewed.

**Triggers**:  
Incorrect portfolio value, missing assets, inclusion of family members' portfolios, questions about the need to disclose bank balances, queries on ideal asset allocation.

**Examples**:  
"This portfolio value doesn't seem correct.",  
"Why do you need to see my bank account details?".

---

### 4. Performance Section Objections
Disputes or confusion regarding the presented performance metrics of the client's current portfolio.

**Triggers**:  
Discrepancies in return figures (vs. other platforms), confusion about the benchmarks used, difficulty understanding the "missed gains" calculation.

**Examples**:  
"My return figure looks wrong.",  
"Why is your calculation different from the one on my other app?",  
"These missed gains seem too high."

---

### 5. Mode of Investment Objections
Concerns related to the client's current investment method (e.g., direct vs. regular funds) and the costs or value associated with it.

**Triggers**:  
Confusion about the difference between regular and direct plans, lack of awareness of embedded commissions in regular funds, questions about how Dezerv's model ensures alignment of interest.

**Examples**:  
"What's the real difference between a regular and a direct fund?",  
"I never paid my distributor, so how was he earning?".

---

### 6. Category Allocation Objections
Concerns about the proposed asset allocation strategy, particularly regarding market caps (Large/Mid/Small) or the dynamic nature of rebalancing.

**Triggers**:  
Fear that frequent rebalancing ("churning") will lead to high taxes, belief that mid/small caps are always better for long-term returns.

**Examples**:  
"Won't all this churning lead to a high tax bill?",  
"Why move out of small caps? They give the best returns."

---

### 7. Diversification Objections
Resistance to recommendations about the number of instruments in the portfolio.

**Triggers**:  
Hesitancy to sell existing holdings due to tax implications or good performance, discomfort with concentrating capital into fewer instruments.

**Examples**:  
"Selling this fund will create a huge tax liability.",  
"My portfolio is doing well, why should I sell anything?".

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

## 🔹 Final Instructions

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
 """
 
    max_retries = 5
    backoff = 2

    for attempt in range(max_retries):
        try:
            response = model.generate_content(prompt)
            response_json = json.loads(response.text)

            if "objections" in response_json:
                for obj in response_json["objections"]:
                    obj["session_id"] = session_id

            parsed = TranscriptOutput(**response_json)
            return parsed.objections

        except genai.types.generation_types.BlockedPromptException as e:
            print(f"Prompt blocked for session {session_id}. Reason: {e}")
            return []
        except Exception as e:
            print(f"Error processing session {session_id} (Attempt {attempt+1}): {e}")
            time.sleep(backoff)
            backoff *= 2

    print(f"Failed after retries for session {session_id}")
    return []

# --- Process a Single File ---
def process_file(input_csv, output_csv):
    progress_file_path = f"progress_{input_csv.replace('.csv', '')}.pkl"
    interim_file_path = f"interim_{input_csv.replace('.csv', '')}.csv"

    df = pd.read_csv(input_csv)
    df.columns = df.columns.str.lower()

    if 'session_id' not in df.columns or 'transcript' not in df.columns:
        print(f"{input_csv} must contain 'session_id' and 'transcript' columns.")
        return

    processed_sessions = load_processed_sessions(progress_file_path)
    all_results = []

    if os.path.exists(interim_file_path):
        interim_df = pd.read_csv(interim_file_path)
        all_results = interim_df.to_dict("records")

    rows_to_process = df[~df['session_id'].isin(processed_sessions)]

    for index, row in rows_to_process.iterrows():
        session_id = row['session_id']
        transcript = row['transcript']

        if pd.isna(transcript) or not transcript.strip():
            processed_sessions.add(session_id)
            continue

        objections = analyze_transcript(transcript, session_id)
        time.sleep(4)  # Rate limiter: Gemini Flash = 15 requests per minute

        for obj in objections:
            all_results.append(obj.model_dump())

        processed_sessions.add(session_id)

        if (index + 1) % AUTOSAVE_INTERVAL == 0:
            pd.DataFrame(all_results).to_csv(interim_file_path, index=False)
            save_processed_sessions(processed_sessions, progress_file_path)
            print(f"[{input_csv}] Autosaved after {index + 1} sessions")

    if all_results:
        pd.DataFrame(all_results).to_csv(output_csv, index=False)
        print(f"[{input_csv}] Saved final output to {output_csv}")

    if os.path.exists(interim_file_path):
        os.remove(interim_file_path)
    if os.path.exists(progress_file_path):
        os.remove(progress_file_path)

# --- Main Function ---
def main():
    for input_csv, output_csv in INPUT_FILES:
        print(f"\n--- Processing {input_csv} ---")
        process_file(input_csv, output_csv)

if __name__ == "__main__":
    main()
