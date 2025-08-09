import google.generativeai as genai
import pandas as pd
import textwrap
import sys
import time

def generate_and_save_scripts():
    """
    Generates RM training scripts with a rate limit handler and saves them to Excel.
    """
    # --- ⬇️ PASTE YOUR API KEY HERE ⬇️ ---
    API_KEY = "AIzaSyAbERG6Y4Ng6ftL1pVEVDM3oZZbyxYXHuA"
    # -----------------------------------------

    if not API_KEY or API_KEY == "PASTE_YOUR_API_KEY_HERE":
        print("🔴 ERROR: API Key is missing. Please paste your key into the API_KEY variable.")
        sys.exit()

    try:
        genai.configure(api_key=API_KEY)
        model = genai.GenerativeModel(
            model_name="gemini-2.0-flash-lite",
            system_instruction="You are an AI agent expert in creating training scripts for financial Relationship Managers (RMs). Your tone should be professional, clear, and engaging.",
        )

        prompt = textwrap.dedent("""
            Based on the provided rules, your task is to create two ideal 'super scripts' for a Relationship Manager (RM) to use during a client call. These scripts will be used for training.

            The two scripts must cover:
            1. The entire 'Introduction' section of the call.
            2. The 'Fees' section of the call.

            You must construct these scripts by strictly adhering to the following rules. The goal is to create a perfect, model conversation that incorporates all the good attributes and avoids all the bad ones. Do not hallucinate any information not present in these rules.

            ---
            **RULES & ATTRIBUTES**
            ---

            **INTRODUCTION SECTION (Combine RM, Dezerv, and Customer Intro into one seamless flow)**

            * **RM Introduction - Good Attributes:** Mention educational background, past work experience, current designation at Dezerv, and use simple sentences.
            * **Dezerv Introduction - Good Attributes:** Mention managing over 12K crore, 20+ years of team experience, serving over 11K+ clients, operating in 5 major cities, SEBI/AMFI licenses, 400+ employees, reputable investors as backers, and being a 4-year-old company.
            * **Customer Introduction - Good Attributes & Process:** Build personal rapport and ask questions conversationally.
            * **Customer Introduction - Questions to Weave In:** Where are you based? Where do you work? How do you currently invest? How is your current experience? Are you facing any challenges?
            * **All Introductions - Bad Attributes to AVOID:** Skipping intro, bad grammar, not greeting, mentioning founders' past employers, deep diving on funding, asking too many questions at once, interrupting.

            ---

            **FEES SECTION**

            * **Good Attributes:** Offer two fee structures (fixed and profit sharing) without bias, explain profit sharing with a simple example, highlight interest alignment, simply explain 'high watermark', explain fixed fee as predictable, emphasize client choice, focus on superior value (not just being cheap), and highlight efficient structure.
            * **Bad Attributes to AVOID:** Positioning Dezerv as only cheaper, explaining profit sharing without an example, showing bias for one fee structure.

            ---
            **OUTPUT REQUIREMENT**
            ---

            Please generate the two separate super scripts below. Use markdown headings for each script as specified.

            ## Super Script: Introduction 🗣️

            ## Super Script: Fees 💰
        """)
        
        # --- New part: Rate limit handler with retry logic ---
        max_retries = 3
        delay_seconds = 5
        for attempt in range(max_retries):
            try:
                print("✨ Attempting to generate super scripts with Gemini API...")
                response = model.generate_content(prompt)
                print("✅ Scripts generated successfully. Now saving to Excel...")

                # Process the text and save to Excel
                full_text = response.text
                intro_header = "## Super Script: Introduction 🗣️"
                fees_header = "## Super Script: Fees 💰"
                parts = full_text.split(fees_header)
                intro_script = parts[0].replace(intro_header, "").strip() if intro_header in parts[0] else "Introduction script not found."
                fees_script = parts[1].strip() if len(parts) > 1 else "Fees script not found."

                df = pd.DataFrame({
                    'Section': ['Introduction', 'Fees'],
                    'Super Script': [intro_script, fees_script]
                })

                output_filename = "super_scripts.xlsx"
                df.to_excel(output_filename, index=False, engine='openpyxl')
                
                print(f"✅ Success! Output saved to '{output_filename}'")
                return # Exit the function on success

            except Exception as e:
                # This error often indicates a rate limit or overload issue.
                if "429" in str(e) or "503" in str(e) or "rate limit" in str(e).lower():
                    print(f"🟡 Rate limit hit. Waiting for {delay_seconds} seconds before retrying... (Attempt {attempt + 1}/{max_retries})")
                    time.sleep(delay_seconds)
                    delay_seconds *= 2  # Exponential backoff
                else:
                    # For other errors, just raise them immediately.
                    raise e
        
        print(f"🔴 Failed to generate script after {max_retries} attempts.")


    except Exception as e:
        print(f"🔴 An unexpected error occurred: {e}")

if __name__ == "__main__":
    generate_and_save_scripts()