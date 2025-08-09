import pandas as pd
import google.generativeai as genai
import json
import time

# --- 1. Configuration ---
# Paste your Gemini API Key in the quotes below.
API_KEY = "AIzaSyA2wy9ZiqI47EuFf0Tq-jOSGD5HoZyfTGc"

# Constants for the retry mechanism
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 5


# --- Do not edit below this line unless you are an advanced user ---

# Safety check to ensure the API key has been added.
if API_KEY == "PASTE_YOUR_GEMINI_API_KEY_HERE":
    print("ERROR: Please open the script and paste your Gemini API key into the API_KEY variable.")
    exit()

# Configure the Gemini client
genai.configure(api_key=API_KEY)

# --- The Master Prompt ---
# This is the detailed set of instructions for the AI model.
MASTER_PROMPT = """
You are a factual, evidence-based AI call analyst. Your task is to analyze the following transcript and extract specific information.
**CRITICAL RULE: Your entire analysis MUST be based ONLY on the provided transcript.** Do not infer or assume any information. For every 'Yes' or 'No' answer, you MUST provide a direct quote from the transcript that justifies your conclusion.
Return a single, valid JSON object with the exact structure below. Do not add any extra text, comments, or markdown formatting.
{
  "recap_given": { "answer": "Yes | No | N/A", "justification_quote": "Direct quote from transcript." },
  "migration_plan_percent": "Integer representing the percentage for 'Migration Plan'.",
  "portfolio_review_percent": "Integer representing the percentage for 'Portfolio Review'.",
  "value_prop_percent": "Integer representing the percentage for 'Value Prop/Credibility'.",
  "process_steps_percent": "Integer representing the percentage for 'Process Steps'.",
  "next_steps_discussed": { "answer": "Yes | No | N/A", "justification_quote": "Direct quote from transcript." }
}
--- TRANSCRIPT START ---
{transcript}
--- TRANSCRIPT END ---
"""

def analyze_transcript_with_retries(transcript: str) -> dict:
    """
    Analyzes a transcript with a retry mechanism for robustness.
    """
    if not isinstance(transcript, str) or not transcript.strip():
        print("--> Skipping empty or invalid transcript.")
        return {}

    retries = 0
    while retries < MAX_RETRIES:
        try:
            # --- API Call ---
            generation_config = genai.types.GenerationConfig(temperature=0.1)
            model = genai.GenerativeModel('gemini-1.5-flash-latest')
            prompt = MASTER_PROMPT.format(transcript=transcript)
            response = model.generate_content(prompt, generation_config=generation_config)

            # --- Response Validation and Parsing ---
            # Check if the response has any content, sometimes it can be blocked
            if not response.parts:
                print("--> WARNING: AI response was empty. This might be due to a safety block on the input transcript.")
                return {}
            
            raw_text = response.text
            start_index = raw_text.find('{')
            end_index = raw_text.rfind('}') + 1

            if start_index != -1 and end_index != 0:
                json_text = raw_text[start_index:end_index]
                # If we successfully parse the JSON, we return it and exit the function
                return json.loads(json_text)
            else:
                print(f"--> ERROR: Could not find a JSON object in the AI response: {raw_text}")
                return {}

        except Exception as e:
            # This catches API errors (like rate limiting) or other issues
            retries += 1
            print(f"--> API call attempt {retries}/{MAX_RETRIES} failed. Error: {e}")
            if retries < MAX_RETRIES:
                print(f"--> Waiting for {RETRY_DELAY_SECONDS} seconds before retrying...")
                time.sleep(RETRY_DELAY_SECONDS)
            else:
                print("--> Max retries reached. Moving to the next transcript.")
    
    # If the loop finishes without success, return an empty dictionary
    return {}

def main():
    """
    Main function to load transcripts, process them, and save the analysis.
    """
    input_filename = "followuptranscripts.csv"
    output_filename = "ai_call_analysis_final.csv"
    
    try:
        df = pd.read_csv(input_filename)
    except FileNotFoundError:
        print(f"FATAL ERROR: The input file '{input_filename}' was not found.")
        return

    processed_results = []
    print(f"Starting new analysis of {len(df)} transcripts...")

    for index, row in df.iterrows():
        session_id = row['SESSION_ID']
        print(f"\nProcessing SESSION_ID: {session_id}...")
        
        # Call the new, more robust analysis function
        ai_data = analyze_transcript_with_retries(row['TRANSCRIPT'])
        
        # Flatten the data for the CSV file
        flat_data = {
            "SESSION_ID": session_id,
            "recap_given": ai_data.get("recap_given", {}).get("answer", "Error"),
            "recap_justification": ai_data.get("recap_given", {}).get("justification_quote", "Error"),
            "migration_plan_percent": ai_data.get("migration_plan_percent", 0),
            "portfolio_review_percent": ai_data.get("portfolio_review_percent", 0),
            "value_prop_percent": ai_data.get("value_prop_percent", 0),
            "process_steps_percent": ai_data.get("process_steps_percent", 0),
            "next_steps_discussed": ai_data.get("next_steps_discussed", {}).get("answer", "Error"),
            "next_steps_justification": ai_data.get("next_steps_discussed", {}).get("justification_quote", "Error")
        }
        processed_results.append(flat_data)
        
    print("\n----------------------------------")
    print("Analysis complete. Saving results...")
    
    final_df = pd.DataFrame(processed_results)
    final_df.to_csv(output_filename, index=False)
    
    print(f"Success! 🚀 Analysis saved to '{output_filename}'")
    print("----------------------------------")


if __name__ == "__main__":
    main()