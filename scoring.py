import google.generativeai as genai
import pandas as pd
import textwrap
import sys
import os
import time
import json

def analyze_csv_transcripts():
    """
    Reads a CSV file, analyzes the transcripts from a specified column, 
    scores them, and saves the results to an Excel file.
    """
    # --- ⬇️ PASTE YOUR NEW, SECURE API KEY HERE ⬇️ ---
    API_KEY = "AIzaSyDbFKRWZwOF5jFZsI7Dd_IUbFQGzD2oHR8"
    # -----------------------------------------

    # --- Configuration ---
    INPUT_CSV_FILE = "test100.csv"
    OUTPUT_FILENAME = "call_analysis_report_new.xlsx"

    if not API_KEY or API_KEY == "PASTE_YOUR_NEW_API_KEY_HERE":
        print("🔴 ERROR: API Key is missing. Please paste your key into the API_KEY variable.")
        sys.exit()

    if not os.path.exists(INPUT_CSV_FILE):
        print(f"🔴 ERROR: Input file '{INPUT_CSV_FILE}' not found.")
        print("   Please make sure it's in the same folder as the script.")
        sys.exit()

    try:
        # --- Configure the AI Model ---
        genai.configure(api_key=API_KEY)
        model = genai.GenerativeModel(
            model_name="gemini-2.0-flash-lite",
            generation_config={"response_mime_type": "application/json"},
            system_instruction="You are an AI agent expert in analyzing client-RM call transcripts. You follow instructions precisely and only return data in the requested JSON format."
        )

        # --- Read the input CSV ---
        print(f"Reading input file '{INPUT_CSV_FILE}'...")
        df_input = pd.read_csv(INPUT_CSV_FILE)
        
        # CHANGED: Checking for 'TRANSCRIPT' (singular) as requested.
        if 'SESSION_ID' not in df_input.columns or 'TRANSCRIPT' not in df_input.columns:
            print("🔴 ERROR: The CSV file must contain 'SESSION_ID' and 'TRANSCRIPT' columns.")
            sys.exit()

        all_results = []
        total_rows = len(df_input)
        print(f"Found {total_rows} transcripts to analyze. Starting process...")

        # --- Analysis Loop (Iterating over CSV rows) ---
        for index, row in df_input.iterrows():
            session_id = row['SESSION_ID']
            # CHANGED: Using 'TRANSCRIPT' (singular) as requested.
            transcript_text = row['TRANSCRIPT']
            
            if not isinstance(transcript_text, str) or not transcript_text.strip():
                print(f"🟡 WARNING: Skipping row {index + 1} (SESSION_ID: {session_id}) due to empty transcript.")
                continue

            print(f"\nAnalyzing SESSION_ID: {session_id} ({index + 1}/{total_rows})...")
            prompt = create_analysis_prompt(transcript_text)

            # --- Rate limit handler with retry logic ---
            max_retries = 3
            delay_seconds = 60 
            for attempt in range(max_retries):
                try:
                    response = model.generate_content(prompt)
                    analysis_data = json.loads(response.text)
                    analysis_data['SESSION_ID'] = session_id 
                    all_results.append(analysis_data)
                    print(f"✅ Success for SESSION_ID: {session_id}.")
                    time.sleep(1) # Add a small 1-second delay between successful calls
                    break  # Exit retry loop on success

                except Exception as e:
                    if "429" in str(e) or "503" in str(e) or "rate limit" in str(e).lower():
                        print(f"🟡 Rate limit hit for SESSION_ID: {session_id}. Waiting {delay_seconds} seconds... (Attempt {attempt + 1}/{max_retries})")
                        time.sleep(delay_seconds)
                    else:
                        print(f"🔴 Error analyzing SESSION_ID: {session_id}: {e}")
                        break
            
            if attempt == max_retries - 1:
                print(f"🔴 Failed to analyze SESSION_ID: {session_id} after {max_retries} attempts.")

        # --- Save to Excel ---
        if not all_results:
            print("\nNo analysis was successfully completed. Excel file will not be created.")
            return

        print("\nAll analyses complete. Compiling report...")
        df_output = pd.DataFrame(all_results)
        
        column_order = [
            'SESSION_ID', 'introduction_score', 'fees_score',
            'introduction_good_attributes_found', 'introduction_bad_attributes_found',
            'fees_good_attributes_found', 'fees_bad_attributes_found'
        ]
        df_output = df_output.reindex(columns=column_order)
        df_output.to_excel(OUTPUT_FILENAME, index=False, engine='openpyxl')
        print(f"✅ Success! Report saved to '{OUTPUT_FILENAME}'")

    except Exception as e:
        print(f"🔴 An unexpected error occurred: {e}")

def create_analysis_prompt(transcript):
    """Creates the detailed prompt for the Gemini API."""
    rules_text = """
    Here are the attributes to check for.
    
    **INTRODUCTION SECTION ATTRIBUTES:**
    *Good Attributes (+1 point each):*
    - Educational Background mentioned
    - Past work experience mentioned
    - Current designation at Dezerv and work mentioned
    - Simple sentences and not complex financial jargons used
    - Greeting the client
    - Dezerv: Manage over 12K crore
    - Dezerv: Expert team has over 20+ years of experience
    - Dezerv: Serving over 11K+ clients
    - Dezerv: Operate in 5 major cities
    - Dezerv: Licenses (SEBI/AMFI etc.) mentioned
    - Dezerv: 400+ employees
    - Dezerv: Portraying investors as backers/supporters
    - Customer Intro: Tries to build a personal rapport
    - Customer Intro: Asks questions conversationally
    - Customer Intro: Where are you based?
    - Customer Intro: Where do you work?
    - Customer Intro: How do you currently invest?
    - Customer Intro: How is your current experience?
    - Customer Intro: Are you facing any challenges?
    - Customer Intro: Asks questions one at a time and waits for response
    - Customer Intro: Asks the client for their financial goals and objectives
    - Customer Intro: Asks about the client's investment preferences
    - Customer Intro: Asks about the client's risk appetite
    - Customer Intro: Asks about the client's investment horizon
    - Customer Intro: Asks about the client's expectations from Dezerv

    *Bad Attributes (-1 point each):*
    - Skipping self introduction
    - Bad grammar used
    - Not greeting the client
    - Mention of founders' experience at IIFL wealth
    - Going in depth into funding rounds and amount raised
    - Interrupting the client while they are speaking
    - Asking too many questions at once
    - Not listening to the client and interrupting them
    - Mentioning that the company is only 4 years old
    - Mentioning that the company is a startup
    - Asking more than 2 questions at once
    - Asking more than 5 questions in total

    **FEES SECTION ATTRIBUTES:**
    *Good Attributes (+1 point each):*
    - Offer 2 fee structures, fixed and profit sharing with no bias
    - Explain profit sharing approach with a relevant example
    - Highlighting alignment of interest with profit sharing
    - Explain concepts like high watermark, hurdle simply
    - Explain fixed fee as predictable and cost-efficient
    - Client can choose any option with no difference
    - Highlighting superior value in portfolio management
    - Highlighting market fee structure as efficient
    
    *Bad Attributes (-1 point each):*
    - Presenting Dezerv as cheaper only
    - Covering profit sharing without example
    - Showing bias to a specific fee structure
    """
    
    prompt = textwrap.dedent(f"""
        You will analyze the following call transcript. Your task is to identify which attributes from the provided rules are present in the RM's conversation for the 'Introduction' and 'Fees' sections.
        
        **ANALYSIS AND SCORING INSTRUCTIONS:**
        1. Read the entire transcript.
        2. For the 'Introduction' section, identify all good and bad attributes present. The score is the count of good attributes minus the count of bad attributes.
        3. For the 'Fees' section, do the same. If the fees section is not discussed, the score is 0 and the attribute lists should be empty.
        4. Be strict. Only list attributes that are clearly and explicitly demonstrated in the transcript. Do not make assumptions.
        5. Return your analysis ONLY as a JSON object with the following structure:
        {{
          "introduction_score": <number>,
          "introduction_good_attributes_found": ["attribute one", "attribute two", ...],
          "introduction_bad_attributes_found": ["attribute one", "attribute two", ...],
          "fees_score": <number>,
          "fees_good_attributes_found": ["attribute one", "attribute two", ...],
          "fees_bad_attributes_found": ["attribute one", "attribute two", ...]
        }}
        
        **TRANSCRIPT TO ANALYZE:**
        ---
        {transcript}
        ---
    """)
    return prompt

if __name__ == "__main__":
    analyze_csv_transcripts()