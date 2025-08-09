import pandas as pd
import os
import time
import openai
from tqdm import tqdm

# === CONFIGURATION ===
INPUT_FILE = "test30.csv"
OUTPUT_FILE = "analysis_output.csv"
AUTOSAVE_INTERVAL = 1  # Save after every N transcripts
MODEL = "gpt-4"  # You can use "gpt-3.5-turbo" for faster/cheaper runs

openai.api_key = os.getenv("OPENAI_API_KEY")

# === RM Performance Checklist ===
checklist = [
    "Did the RM clearly state their experience, qualifications, and role?",
    "Did the RM build trust by highlighting Dezerv's scale and team experience?",
    "Did the RM outline 3-part agenda?",
    "Did RM ask if client wanted to add anything to the agenda?",
    "Did RM ask open-ended questions to understand client's goals and approach?",
    "Was the conversation natural and not interrogative?",
    "Did RM confirm total portfolio value?",
    "Did RM ask about other assets like FDs?",
    "Did RM introduce the four pillars (Mode, Allocation, Diversification, Selection)?",
    "Did RM use the 'missed gains' calculation to show underperformance?",
    "Did RM explain benchmarking as essential to judging performance?",
    "Did RM highlight flaws in client's current investment method?",
    "Did RM explain dynamic asset allocation?",
    "Did RM refer to Dezerv's house view?",
    "Did RM explain diversification as disciplined guardrails?",
    "Did RM use specific client examples for poor instrument selection?",
]

# === Prompt Template ===
def build_prompt(transcript, question):
    return f"""
You are an expert AI agent analyzing a Relationship Manager (RM) and client investment advisory call.

Based on the following transcript, assess the checklist question:
**{question}**

Transcript:
\"\"\"
{transcript}
\"\"\"

Respond in this format (JSON only):
{{
  "RM_Delivered": "yes" or "no" or "partial",
  "Client_Received": "yes" or "no" or "partial",
  "Notes": "Brief rationale (1-2 lines)"
}}
"""

# === Load Data ===
df = pd.read_csv(INPUT_FILE)
results = []

# === Output Recovery ===
if os.path.exists(OUTPUT_FILE):
    existing = pd.read_csv(OUTPUT_FILE)
    processed_sessions = set(existing["SESSION_ID"].unique())
    results.extend(existing.to_dict("records"))
else:
    processed_sessions = set()

# === Processing ===
for idx, row in tqdm(df.iterrows(), total=len(df)):
    session_id = row["SESSION_ID"]
    transcript = row["TRANSCRIPT"]

    if session_id in processed_sessions:
        continue

    for i, question in enumerate(checklist, 1):
        prompt = build_prompt(transcript, question)

        try:
            response = openai.ChatCompletion.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": "You are a precise and objective call transcript analyst."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2
            )

            content = response["choices"][0]["message"]["content"]
            parsed = eval(content) if "{" in content else {}
            results.append({
                "SESSION_ID": session_id,
                "Checklist_#": i,
                "Checklist_Question": question,
                "RM_Delivered": parsed.get("RM_Delivered", "NA"),
                "Client_Received": parsed.get("Client_Received", "NA"),
                "Notes": parsed.get("Notes", "")
            })

        except Exception as e:
            print(f"❌ Error in session {session_id}, Q{i}: {e}")
            results.append({
                "SESSION_ID": session_id,
                "Checklist_#": i,
                "Checklist_Question": question,
                "RM_Delivered": "error",
                "Client_Received": "error",
                "Notes": str(e)
            })

    # === Autosave ===
    if (len(processed_sessions) + 1) % AUTOSAVE_INTERVAL == 0:
        pd.DataFrame(results).to_csv(OUTPUT_FILE, index=False)
        print(f"[Autosaved after {AUTOSAVE_INTERVAL} session(s)]")

    processed_sessions.add(session_id)

# === Final Save ===
pd.DataFrame(results).to_csv(OUTPUT_FILE, index=False)
print("✅ All transcripts processed and saved to analysis_output.csv.")
