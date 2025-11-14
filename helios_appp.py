import streamlit as st
import httpx
import asyncio
import json
import PyPDF2
import docx
import io
import time
import sqlite3
import pandas as pd
import re
import datetime
from typing import List, Dict, Any, Optional, Tuple

# --- 1. AI CONFIGURATION (Google Gemini) ---
# The API_KEY is where you paste your key from Google AI Studio
API_URL = "https://generativela" + "nguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent?key="
API_KEY = "AIzaSyCLMmmA49qite4dPR0lTqOMEBwh_oKx3Iw" # <-- PASTE YOUR GOOGLE AI API KEY HERE
DB_NAME = "helios.db"

# --- 2. LOCAL PARSING ENGINE (NEW FOR V8: PERFORMANCE) ---

# Simple keyword lists. In a real app, this would be more extensive.
EDUCATION_LEVELS = {
    "bachelor": "Bachelor's", "b.s.": "Bachelor's", "b.a.": "Bachelor's",
    "master": "Master's", "m.s.": "Master's", "m.a.": "Master's", "mba": "Master's",
    "phd": "PhD", "doctorate": "PhD"
}
SKILL_KEYWORDS = [
    "Python", "Java", "C++", "JavaScript", "React", "Angular", "Vue", "Node.js", "SQL", 
    "PostgreSQL", "MySQL", "MongoDB", "AWS", "Azure", "GCP", "Docker", "Kubernetes", 
    "Terraform", "Git", "Agile", "Scrum", "Jira", "Machine Learning", "PyTorch", "TensorFlow",
    "Data Analysis", "Tableau", "Power BI", "Leadership", "Team Management"
]

def local_parse_resume(text: str) -> Dict[str, Any]:
    """
    NEW V8: Instant, free, local parsing for filtering.
    This is the core of the "Hybrid Parsing Engine".
    """
    text_lower = text.lower()
    
    # 1. Extract Experience
    # This regex looks for "X years", "X+ years", "X-Y years"
    exp_years = 0.0
    matches = re.findall(r"(\d+)\s*\+?\s*(?:-|to)?\s*(\d+)?\s+years?[\s,.]?of[\s,.]?experience", text_lower)
    if matches:
        # Get the max value found (e.g., in "5-7 years", use 7)
        all_exp = [float(y) for x in matches for y in x if y]
        if all_exp:
            exp_years = max(all_exp)
    elif (matches := re.findall(r"(\d+)\s+years?", text_lower)):
        all_exp = [float(x) for x in matches]
        if all_exp:
            exp_years = max(all_exp)

    # 2. Extract Education
    edu_level = "None"
    edu_val = 0
    for key, val in EDUCATION_LEVELS.items():
        if key in text_lower:
            current_val = education_level_to_int(val)
            if current_val > edu_val:
                edu_level = val
                edu_val = current_val
                
    # 3. Extract Location (Simple proxy - looks for common formats)
    location = "Not found"
    loc_matches = re.findall(r"\b([A-Za-z\s]+,\s*[A-Za-z]{2,3})\b", text) # "City, State/Country"
    if loc_matches:
        location = loc_matches[0]
    
    # 4. Extract Skills
    skills = list(set([skill for skill in SKILL_KEYWORDS if skill.lower() in text_lower]))
    
    return {
        "total_experience_years": exp_years,
        "education_level": edu_level,
        "location": location,
        "skills": skills
    }

# --- 3. DATABASE SETUP (NEW FOR V8: PERSISTENCE) ---

def get_db():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.execute('''
        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            parsed_json TEXT,
            culture_text TEXT,
            raw_text TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        ''')
        conn.execute('''
        CREATE TABLE IF NOT EXISTS candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id INTEGER NOT NULL,
            filename TEXT NOT NULL,
            raw_text TEXT,
            local_parse_json TEXT,
            deep_dive_json TEXT,
            FOREIGN KEY(job_id) REFERENCES jobs(id)
        )
        ''')
        conn.execute('''
        CREATE TABLE IF NOT EXISTS team_notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id INTEGER NOT NULL,
            note TEXT NOT NULL,
            author TEXT DEFAULT 'Recruiter',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(candidate_id) REFERENCES candidates(id)
        )
        ''')
        conn.commit()

# --- 4. AI PROMPTS & SCHEMAS (NEW V8: MULTI-CALL) ---

# We still use a light parse for the JD, as it's a one-time call.
JD_LIGHT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "job_title": {"type": "STRING"},
        "min_experience_years": {"type": "NUMBER"},
        "education_requirement": {"type": "STRING", "description": "e.g., 'Bachelor''s'"},
        "required_skills": {"type": "ARRAY", "items": {"type": "STRING"}},
        "nice_to_have_skills": {"type": "ARRAY", "items": {"type": "STRING"}}
    },
    "required": ["job_title", "min_experience_years", "education_requirement", "required_skills"]
}
JD_LIGHT_PROMPT = "Extract data from this JD using the provided schema. Focus only on these fields."

# --- NEW V8: Deep Dive is now multiple, smaller, more robust calls ---

DEEP_DIVE_PROMPTS = {
    "summary_sw": {
        "prompt": "Analyze the candidate's strengths and weaknesses for this role. Provide a 5-bullet summary.",
        "schema": {
            "type": "OBJECT",
            "properties": {
                "candidate_summary": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Exactly 5 bullet points summarizing the candidate."},
                "strengths": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Top 3-5 strengths for this specific role."},
                "weaknesses": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Top 3-5 weaknesses or gaps for this role."}
            }
        }
    },
    "fit_score": {
        "prompt": "Provide a Role Fit Score (0-100) with justification and a Culture Fit Score (0-100) with justification.",
        "schema": {
            "type": "OBJECT",
            "properties": {
                "role_fit_score": {"type": "NUMBER", "description": "A score from 0-100 for overall role fit."},
                "role_fit_justification": {"type": "STRING", "description": "A 2-3 sentence justification for the score."},
                "culture_fit_score": {"type": "NUMBER", "description": "A 0-100 score for culture fit."},
                "culture_fit_reasoning": {"type": "STRING", "description": "Justification based on resume language vs. culture notes."}
            }
        }
    },
    "skills_ats": {
        "prompt": "Analyze all skills. Provide key technical, soft, and hidden (inferred) skills. Then, provide an ATS score (0-100) and a Match Map of JD keywords.",
        "schema": {
            "type": "OBJECT",
            "properties": {
                "skill_analysis": {
                    "type": "OBJECT",
                    "properties": {
                        "key_technical_skills": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "soft_skills": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "hidden_skills": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Skills implied but not stated (e.t., 'leadership' from 'managed a team')."}
                    }
                },
                "ats_score": {"type": "NUMBER", "description": "A 0-100 keyword match score."},
                "match_map": {
                    "type": "OBJECT",
                    "properties": {
                        "exact_matches": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "partial_matches": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "missing_keywords": {"type": "ARRAY", "items": {"type": "STRING"}}
                    }
                }
            }
        }
    },
    "red_flags": {
        "prompt": "Analyze the resume for red flags: employment gaps, job-hopping, unclear roles, or potential exaggerations. Provide a boolean for each and reasoning.",
        "schema": {
            "type": "OBJECT",
            "properties": {
                "red_flags": {
                    "type": "OBJECT",
                    "properties": {
                        "has_employment_gaps": {"type": "BOOLEAN"},
                        "is_job_hopping": {"type": "BOOLEAN"},
                        "has_unclear_roles": {"type": "BOOLEAN"},
                        "has_potential_exaggerations": {"type": "BOOLEAN"},
                        "reasoning": {"type": "STRING", "description": "Justification if any flags are true."}
                    }
                }
            }
        }
    },
    "salary_interview": {
        "prompt": "Estimate a salary range for this candidate. Then, generate 3 technical and 3 behavioral interview questions.",
        "schema": {
            "type": "OBJECT",
            "properties": {
                "salary_estimate": {
                    "type": "OBJECT",
                    "properties": {
                        "min": {"type": "NUMBER"}, "max": {"type": "NUMBER"}, "currency": {"type": "STRING", "description": "e.g., 'USD'"},
                        "justification": {"type": "STRING", "description": "Based on experience, location, and skills."}
                    }
                },
                "interview_questions": {
                    "type": "OBJECT",
                    "properties": {
                        "technical": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "behavioral": {"type": "ARRAY", "items": {"type": "STRING"}}
                    }
                }
            }
        }
    },
    "growth_plan": {
        "prompt": "Provide resume improvement suggestions and a skill gap roadmap for this candidate.",
        "schema": {
            "type": "OBJECT",
            "properties": {
                "growth_plan": {
                    "type": "OBJECT",
                    "properties": {
                        "resume_improvements": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "skill_gap_roadmap": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "An upskilling plan for missing skills."}
                    }
                }
            }
        }
    },
    "compare": {
        "prompt": """
        You are the lead AI Recruitment Advisor. You will be given a job's requirements,
        the company's culture, and two candidates (A and B).
        
        Your task is to generate a detailed, side-by-side comparison in Markdown
        to help me decide who to hire.
        
        1.  Create a comparison table with rows:
            - *Role Fit* (A brief summary)
            - *Strengths* (Key advantages for this role)
            - *Weaknesses* (Potential gaps or concerns)
            - *Role Fit Score* (The 0-100 score)
            - *Skill Match* (vs. Required)
            - *Experience* (vs. Required)
            - *Culture Alignment* (based on resume vs. culture)
            - *Red Flags* (Any detected?)
        2.  After the table, provide a final "Gemini's Recommendation" and
            justify your choice in 2-3 sentences.
        
        ---
        CONTEXT:
        Job Data: {job_data}
        Company Culture: {company_culture}
        Candidate A (Full Deep Dive Analysis): {candidate_a_data}
        Candidate B (Full Deep Dive Analysis): {candidate_b_data}
        ---
        
        Generate the Candidate Comparison now.
        """,
        "schema": None # This is a pure text-gen prompt
    }
}

# --- 5. ASYNC API & DB CALL FUNCTIONS ---

async def call_gemini_api(payload: Dict[str, Any], is_chat: bool = False) -> Dict[str, Any]:
    """Helper function to call the Gemini API with retry logic."""
    headers = {'Content-Type': 'application/json'}
    url = f"{API_URL}{API_KEY}"
    
    if not API_KEY:
        raise ValueError("API_KEY is not set. Please add your Google AI API key at the top of the script.")

    async with httpx.AsyncClient(timeout=180.0) as client:
        retries = 3
        delay = 2
        for attempt in range(retries):
            try:
                response = await client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                result = response.json()
                
                if not result.get("candidates") or not result["candidates"][0].get("content"):
                    raise Exception("Invalid AI response format.")

                response_text = result["candidates"][0]["content"]["parts"][0]["text"]
                if is_chat:
                    return {"text": response_text}
                else:
                    return json.loads(response_text)

            except httpx.HTTPStatusError as e:
                if e.response.status_code == 403:
                    st.error("ERROR: 403 Forbidden. Your API key is likely invalid or has not been enabled. Please check your Google AI Studio settings.")
                    raise
                print(f"API call error (attempt {attempt+1}): {e}")
                if attempt < retries - 1:
                    await asyncio.sleep(delay * (2 ** attempt))
                else:
                    raise
            except json.JSONDecodeError as e:
                print(f"JSON decode error: {e}. AI response was: {response_text}")
                raise Exception(f"AI returned invalid JSON. Response: {response_text}")
            except Exception as e:
                print(f"Non-HTTP error: {e}")
                raise

async def run_ai_schema_parse(system_prompt: str, schema: Dict[str, Any], context_text: str) -> Dict[str, Any]:
    """Runs the AI parsing with a specific schema."""
    payload = {
        "contents": [{"parts": [{"text": context_text}]}],
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": schema
        }
    }
    return await call_gemini_api(payload)

async def run_ai_copilot(prompt: str) -> str:
    """Runs the co-pilot generative prompts."""
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    result = await call_gemini_api(payload, is_chat=True)
    return result["text"]

# --- 6. FILE READING FUNCTIONS (Unchanged) ---

def read_pdf(file_stream: io.BytesIO) -> str:
    try:
        pdf_reader = PyPDF2.PdfReader(file_stream)
        text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text: text += page_text
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}"); return ""

def read_docx(file_stream: io.BytesIO) -> str:
    try:
        document = docx.Document(file_stream)
        text = ""
        for para in document.paragraphs:
            text += para.text + "\n"
        return text
    except Exception as e:
        st.error(f"Error reading DOCX: {e}"); return ""

def read_csv(file_stream: io.BytesIO) -> pd.DataFrame:
    try:
        return pd.read_csv(file_stream)
    except Exception as e:
        st.error(f"Error reading CSV: {e}"); return pd.DataFrame()

# --- 7. CORE APP LOGIC (SCORING & FILTERS) ---

def education_level_to_int(level_str: str) -> int:
    level = (level_str or "none").lower()
    if "phd" in level: return 3
    if "master" in level: return 2
    if "bachelor" in level: return 1
    return 0

def calculate_local_score(job_data: Dict[str, Any], cand_data: Dict[str, Any]) -> int:
    """Calculates the "local" score for ranking, based on local parse data."""
    
    # 1. Required Skills (60%)
    job_req_skills = set([s.lower() for s in job_data.get('required_skills', [])])
    cand_skills = set([s.lower() for s in cand_data.get('skills', [])])
    matched_req_skills = job_req_skills.intersection(cand_skills)
    skill_match_score = len(matched_req_skills) / len(job_req_skills) if job_req_skills else 1.0
    
    # 2. Experience (20%)
    job_exp = job_data.get('min_experience_years', 0)
    cand_exp = cand_data.get('total_experience_years', 0)
    exp_match_score = min(cand_exp / job_exp, 1.0) if job_exp > 0 else 1.0
        
    # 3. Education (10%)
    job_edu_req = education_level_to_int(job_data.get('education_requirement', 'None'))
    cand_edu_level = education_level_to_int(cand_data.get('education_level', 'None'))
    education_score = 1.0 if cand_edu_level >= job_edu_req else 0.0
    
    # 4. Proxy/Bonus (10%)
    proxy_score = min(len(cand_skills) / 20.0, 1.0) # Simple proxy
    
    total_score = (
        (skill_match_score * 0.60) +
        (exp_match_score * 0.20) +
        (education_score * 0.10) +
        (proxy_score * 0.10)
    )
    return int(total_score * 100)

def filter_candidates(scored_candidates, filters):
    filtered_list = scored_candidates
    
    min_exp, max_exp = filters['experience']
    filtered_list = [
        (c_id, data, score) for c_id, data, score in filtered_list
        if min_exp <= data.get('total_experience_years', 0) <= max_exp
    ]
    
    degrees = filters['degree']
    if degrees:
        degrees_int = [education_level_to_int(d) for d in degrees]
        min_degree_req = min(degrees_int) if degrees_int else 0
        filtered_list = [
            (c_id, data, score) for c_id, data, score in filtered_list
            if education_level_to_int(data.get('education_level', 'None')) >= min_degree_req
        ]
        
    location_query = filters['location'].lower()
    if location_query:
        filtered_list = [
            (c_id, data, score) for c_id, data, score in filtered_list
            if location_query in data.get('location', '').lower()
        ]
    return filtered_list

# --- 8. STREAMLIT APP (NEW V8 UI) ---

def initialize_session_state():
    if 'active_job_id' not in st.session_state:
        st.session_state.active_job_id = None
    if 'active_job_title' not in st.session_state:
        st.session_state.active_job_title = "No Job Selected"

# --- Async Runner Functions (Updated) ---
async def run_job_parser(jd_text, culture_text):
    with st.spinner("🤖 Calling AI to analyze job description..."):
        try:
            parsed_json = await run_ai_schema_parse(JD_LIGHT_PROMPT, JD_LIGHT_SCHEMA, jd_text)
            parsed_json_str = json.dumps(parsed_json)
            
            with get_db() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO jobs (title, parsed_json, culture_text, raw_text) VALUES (?, ?, ?, ?)",
                    (parsed_json['job_title'], parsed_json_str, culture_text, jd_text)
                )
                conn.commit()
                st.session_state.active_job_id = cursor.lastrowid
                st.session_state.active_job_title = parsed_json['job_title']
            st.success(f"Job '{parsed_json['job_title']}' saved and activated!")
        except Exception as e:
            st.error(f"Failed to parse job description: {e}")

async def run_local_parsers(files_to_parse: List[Tuple[str, str]]):
    """
    NEW V8: Takes a list of (filename, text) and runs the
    fast local parser, saving results to the DB.
    """
    if not st.session_state.active_job_id:
        st.error("No active job selected. Please set a job in Tab 2."); return
    
    job_id = st.session_state.active_job_id
    progress_bar = st.progress(0, text="Starting local parse...")
    
    candidates_to_insert = []
    for i, (filename, text) in enumerate(files_to_parse):
        progress_text = f"Locally parsing {filename}... ({i+1}/{len(files_to_parse)})"
        progress_bar.progress((i+1) / len(files_to_parse), text=progress_text)
        try:
            local_parse_data = local_parse_resume(text)
            local_parse_json = json.dumps(local_parse_data)
            candidates_to_insert.append((job_id, filename, text, local_parse_json))
        except Exception as e:
            st.warning(f"Failed to parse {filename}: {e}")
    
    with get_db() as conn:
        conn.executemany(
            "INSERT INTO candidates (job_id, filename, raw_text, local_parse_json) VALUES (?, ?, ?, ?)",
            candidates_to_insert
        )
        conn.commit()
    
    progress_bar.empty()
    st.success(f"Successfully parsed and saved {len(candidates_to_insert)} resumes!")

async def run_deep_dive(candidate_id: int, job_data: Dict, culture: str, resume_text: str):
    """
    NEW V8: Runs the robust 7-call Deep Dive for a single candidate.
    """
    with st.spinner(f"🤖 Performing Deep Dive analysis... (This may take a minute)"):
        try:
            full_report = {}
            context_text = f"Job: {json.dumps(job_data)}\nCulture: {culture}\nResume: {resume_text}"
            
            # --- FIX: Run all 6 small AI calls in parallel ---
            tasks = []
            for key, config in DEEP_DIVE_PROMPTS.items():
                if config['schema']: # Only run schema-based prompts
                    tasks.append(run_ai_schema_parse(config['prompt'], config['schema'], context_text))
            
            results = await asyncio.gather(*tasks)
            
            # --- FIX: Combine the results correctly ---
            for result in results:
                full_report.update(result)
            
            # Save to DB
            with get_db() as conn:
                conn.execute(
                    "UPDATE candidates SET deep_dive_json = ? WHERE id = ?",
                    (json.dumps(full_report), candidate_id)
                )
                conn.commit()
            st.success(f"Deep Dive complete and saved!")
        except Exception as e:
            st.error(f"Failed to run Deep Dive: {e}")

# --- Main App Function (NEW UI) ---
def main():
    st.set_page_config(
        page_title="Helios v8 - AI Co-Pilot",
        layout="wide",
        initial_sidebar_state="auto"
    )
    
    # --- FIX: Initialize session state at the very start ---
    initialize_session_state() 
    
    init_db() # Ensure DB tables exist
    
    st.title("🚀 Helios v8 - The Polished Co-Pilot")
    st.caption("The real-world AI solution for practical, refined, and collaborative hiring.")

    if not API_KEY:
        st.error("Hold on! You need to add your Google AI API key to the 'API_KEY' variable at the top of the script.", icon="🚨")
        return

    # --- Sidebar (Job Selection) ---
    with st.sidebar:
        st.header("Active Job")
        with get_db() as conn:
            jobs = conn.execute("SELECT id, title FROM jobs ORDER BY created_at DESC").fetchall()
        
        if jobs:
            job_options = {job['title']: job['id'] for job in jobs}
            
            # Set default index if active_job_id is set
            default_index = 0
            if st.session_state.active_job_id:
                try:
                    active_title = [title for title, id in job_options.items() if id == st.session_state.active_job_id][0]
                    default_index = list(job_options.keys()).index(active_title)
                except Exception:
                    pass
            
            selected_title = st.selectbox(
                "Select a job to work on:", 
                job_options.keys(), 
                index=default_index,
                key="job_selector"
            )
            if selected_title:
                st.session_state.active_job_id = job_options[selected_title]
                st.session_state.active_job_title = selected_title
        else:
            st.session_state.active_job_id = None
            st.session_state.active_job_title = "No Job Selected"

        st.info(f"*Active Job:* {st.session_state.active_job_title}")
        st.markdown("(Create a new job in '1. Job Setup')")
    
    tab_list = [
        "Dashboard",
        "1. Job Setup",
        "2. Candidate Pipeline",
        "3. Deep Dive & Compare"
    ]
    tab1, tab2, tab3, tab4 = st.tabs(tab_list)

    # --- TAB 1: DASHBOARD (FIXED) ---
    with tab1:
        st.header("Dashboard")
        if not st.session_state.active_job_id:
            st.info("No job selected. Please select a job from the sidebar or create one in '1. Job Setup'.")
        else:
            # A job is selected, get its data
            with get_db() as conn:
                job_data = conn.execute("SELECT * FROM jobs WHERE id = ?", (st.session_state.active_job_id,)).fetchone()
            
            if job_data:
                # --- Dashboard Stats ---
                job_id = st.session_state.active_job_id
                with get_db() as conn:
                    total_cands = conn.execute("SELECT COUNT(*) FROM candidates WHERE job_id = ?", (job_id,)).fetchone()[0]
                    deep_dives_run = conn.execute("SELECT COUNT(*) FROM candidates WHERE job_id = ? AND deep_dive_json IS NOT NULL", (job_id,)).fetchone()[0]
                
                c1, c2, c3 = st.columns(3)
                c1.metric("Active Job", st.session_state.active_job_title)
                c2.metric("Total Candidates in Pipeline", total_cands)
                c3.metric("Candidates for Deep Dive", total_cands - deep_dives_run)
                
                st.divider()
                st.subheader("Your Hiring Funnel")
                st.markdown(f"""
                1.  *Job Setup:* You have an active job. To create a new one, go to '1. Job Setup'.
                2.  *Candidate Pipeline:* Go to '2. Candidate Pipeline' to upload resumes (PDF/CSV) for *{st.session_state.active_job_title}*.
                3.  *Filter & Rank:* Use the filters in the Pipeline to find your top candidates.
                4.  *Deep Dive & Compare:* Go to '3. Deep Dive & Compare' to select top candidates, run the 16-point AI analysis, and compare them side-by-side.
                """)
            else:
                st.info("No job data found for this ID.")

    # --- TAB 2: JOB SETUP ---
    with tab2:
        st.header("1. Job Setup")
        st.markdown("Create a new job profile. This will be saved to the database.")
        
        with st.form("new_job_form"):
            jd_text = st.text_area("Job Description", height=300, placeholder="Paste your job description here...")
            culture_text = st.text_area("Company Culture", height=300, placeholder="Describe your company culture...")
            submitted = st.form_submit_button("Create and Activate Job Profile", type="primary")
            
            if submitted:
                if jd_text and culture_text:
                    asyncio.run(run_job_parser(jd_text, culture_text))
                    st.rerun() # Rerun to update sidebar
                else:
                    st.warning("Please fill out both the Job Description and Company Culture.")
        
        st.subheader("Current Active Job Details")
        if st.session_state.active_job_id:
            with get_db() as conn:
                job_data = conn.execute("SELECT * FROM jobs WHERE id = ?", (st.session_state.active_job_id,)).fetchone()
            if job_data:
                with st.expander("Show Parsed JD JSON"):
                    st.json(job_data['parsed_json'])
                with st.expander("Show Culture Memo"):
                    st.info(job_data['culture_text'])
        else:
            st.info("No job active.")

    # --- TAB 3: CANDIDATE PIPELINE ---
    with tab3:
        st.header("2. Candidate Pipeline")
        if not st.session_state.active_job_id:
            st.warning("Please select or create a job first in '1. Job Setup'."); st.stop()

        job_id = st.session_state.active_job_id

        # --- NEW V8: ATS Connect (CSV Upload) ---
        with st.expander("Upload from ATS (CSV)"):
            st.markdown("Upload a CSV from your ATS (e.g., Greenhouse, Lever). Must have a 'resume_text' column.")
            ats_file = st.file_uploader("Upload CSV", type="csv")
            if st.button("Parse ATS CSV"):
                if ats_file:
                    df = read_csv(ats_file)
                    if "resume_text" in df.columns:
                        files_to_parse = []
                        for index, row in df.iterrows():
                            filename = f"csv_row_{index}"
                            if 'name' in df.columns:
                                filename = row['name']
                            files_to_parse.append((filename, row['resume_text']))
                        asyncio.run(run_local_parsers(files_to_parse))
                    else:
                        st.error("CSV must contain a 'resume_text' column.")
                else:
                    st.warning("Please upload a CSV file.")
        
        # --- PDF/DOCX Upload ---
        with st.expander("Upload Resumes (PDF/DOCX) & LinkedIn"):
            uploaded_files = st.file_uploader(
                "Choose resumes (PDF or DOCX)...",
                type=["pdf", "docx"],
                accept_multiple_files=True
            )
            if st.button("Parse Uploaded Resumes", type="primary"):
                if uploaded_files:
                    files_to_parse = []
                    for file in uploaded_files:
                        file_stream = io.BytesIO(file.getvalue())
                        text = ""
                        if file.name.endswith(".pdf"): text = read_pdf(file_stream)
                        elif file.name.endswith(".docx"): text = read_docx(file_stream)
                        if text:
                            files_to_parse.append((file.name, text))
                    asyncio.run(run_local_parsers(files_to_parse))
                else:
                    st.warning("Please upload at least one resume.")
            
            st.text_input("LinkedIn Profile URL", placeholder="https://www.linkedin.com/in/...", key="linkedin_url")
            st.caption("How to parse from LinkedIn: Go to the profile > More > Save to PDF, then upload the PDF here.")
        
        st.divider()

        # --- Ranking & Filtering ---
        with get_db() as conn:
            job_data_row = conn.execute("SELECT parsed_json FROM jobs WHERE id = ?", (job_id,)).fetchone()
            candidates = conn.execute("SELECT id, filename, local_parse_json FROM candidates WHERE job_id = ?", (job_id,)).fetchall()
        
        if not job_data_row:
            st.warning("Job data not found."); st.stop()
        if not candidates:
            st.info("No candidates uploaded for this job yet."); st.stop()

        job_data = json.loads(job_data_row['parsed_json'])
        
        scored_candidates = []
        for cand in candidates:
            try:
                cand_data = json.loads(cand['local_parse_json'])
                # Add filename to cand_data for display
                cand_data['filename'] = cand['filename']
                score = calculate_local_score(job_data, cand_data)
                scored_candidates.append((cand['id'], cand_data, score))
            except Exception as e:
                st.error(f"Error scoring {cand['filename']}: {e}")
        
        st.subheader("Filters")
        with st.container(border=True):
            all_exp = [float(c.get('total_experience_years', 0)) for _, c, _ in scored_candidates]
            min_exp_val, max_exp_val = (0.0, 20.0)
            if all_exp:
                min_exp_val, max_exp_val = (min(all_exp), max(all_exp) + 1.0)
            
            c1, c2, c3 = st.columns(3)
            with c1:
                exp_filter = st.slider("Experience (Years)", 0.0, 30.0, (min_exp_val, max_exp_val), 0.5)
            with c2:
                degree_filter = st.multiselect("Minimum Degree", ["Bachelor's", "Master's", "PhD"])
            with c3:
                location_filter = st.text_input("Location (contains...)")
        
        filters = {"experience": exp_filter, "degree": degree_filter, "location": location_filter}
        filtered_list = filter_candidates(scored_candidates, filters)
        
        st.subheader(f"Ranked Candidates (Showing {len(filtered_list)} of {len(scored_candidates)})")
        filtered_list.sort(key=lambda x: x[2], reverse=True)
        
        for i, (cand_id, cand_data, score) in enumerate(filtered_list):
            with st.container(border=True):
                col1, col2, col3 = st.columns([1.5, 3, 1.5])
                with col1:
                    st.metric(label=f"Rank #{i+1} - {cand_data.get('filename', 'N/A')}", value=f"{score}%")
                with col2:
                    st.text(f"Exp: {cand_data.get('total_experience_years', 0)} yrs | Edu: {cand_data.get('education_level', 'N/A')} | Loc: {cand_data.get('location', 'N/A')}")
                    st.multiselect(f"Skills", cand_data.get('skills', []), cand_data.get('skills', []), disabled=True, key=f"skills_{cand_id}")
                with col3:
                    if st.button("Select for Deep Dive", key=f"select_{cand_id}", use_container_width=True):
                        st.session_state.selected_candidate_id = cand_id
                        st.success(f"Selected. Go to '3. Deep Dive & Compare' tab.")

    # --- TAB 4: DEEP DIVE & COMPARE (FIXED) ---
    with tab4:
        st.header("3. Deep Dive & Compare")
        if not st.session_state.active_job_id:
            st.warning("Please select or create a job first in '1. Job Setup'."); st.stop()
        
        job_id = st.session_state.active_job_id
        
        with get_db() as conn:
            job_row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            candidates_rows = conn.execute("SELECT id, filename, local_parse_json, deep_dive_json, raw_text FROM candidates WHERE job_id = ?", (job_id,)).fetchall()
        
        if not candidates_rows:
            st.info("No candidates in pipeline. Please upload resumes in Tab 2."); st.stop()
            
        candidate_options = {row['filename']: row['id'] for row in candidates_rows}
        candidate_options_list = [r['filename'] for r in candidates_rows]
        
        # --- Deep Dive Section ---
        st.subheader("Candidate Deep Dive (16-Point Analysis)")
        
        # --- NEW: Search Feature ---
        search_term = st.text_input("Search for a candidate by filename...", "")
        if search_term:
            filtered_options_list = [name for name in candidate_options_list if search_term.lower() in name.lower()]
        else:
            filtered_options_list = candidate_options_list
        
        # Set default selection
        default_index = 0
        if 'selected_candidate_id' in st.session_state and st.session_state.selected_candidate_id in [r['id'] for r in candidates_rows]:
            try:
                selected_filename = [r['filename'] for r in candidates_rows if r['id'] == st.session_state.selected_candidate_id][0]
                if selected_filename in filtered_options_list:
                    default_index = filtered_options_list.index(selected_filename)
            except Exception:
                pass
        
        if not filtered_options_list:
            st.warning(f"No candidates found matching '{search_term}'."); st.stop()
            
        selected_filename = st.selectbox(
            "Select a candidate to analyze:", 
            filtered_options_list,
            index=default_index,
            key="deep_dive_select"
        )
        
        selected_cand_id = candidate_options.get(selected_filename)
        
        if not selected_cand_id:
            st.info("Select a candidate to begin."); st.stop()
            
        # Get the full candidate data
        with get_db() as conn:
            cand_row = conn.execute("SELECT * FROM candidates WHERE id = ?", (selected_cand_id,)).fetchone()
        
        cand_deep_dive = json.loads(cand_row['deep_dive_json']) if cand_row['deep_dive_json'] else None
        
        if not cand_deep_dive:
            if st.button(f"Run Deep Dive Analysis for {cand_row['filename']}", type="primary", use_container_width=True):
                job_data = json.loads(job_row['parsed_json'])
                culture_text = job_row['culture_text']
                resume_text = cand_row['raw_text']
                asyncio.run(run_deep_dive(selected_cand_id, job_data, culture_text, resume_text))
                st.rerun()
        else:
            # --- RENDER THE 16-POINT REPORT (FIXED) ---
            report = cand_deep_dive
            st.title(f"Analysis for: {cand_row['filename']}")
            
            c1, c2 = st.columns([1, 2])
            with c1:
                st.metric("Overall Role Fit Score", f"{report.get('role_fit_score', 0)}%")
                st.caption(report.get('role_fit_justification', '...'))
                st.metric("Culture Fit Score", f"{report.get('culture_fit_score', 0)}%")
                st.caption(report.get('culture_fit_reasoning', '...'))
                st.subheader("Salary Estimate")
                salary_est = report.get('salary_estimate', {})
                st.success(f"{salary_est.get('min', 0):,} - {salary_est.get('max', 0):,} {salary_est.get('currency', 'N/A')}")
                
            with c2:
                st.subheader("Candidate Summary")
                for item in report.get('candidate_summary', []): st.markdown(f"- {item}")
                st.subheader("Red Flags")
                red_flags_data = report.get('red_flags', {})
                red_flag_bools = [v for k, v in red_flags_data.items() if k.startswith('has_') and v]
                if any(red_flag_bools):
                    st.error(f"*Flags Detected:* {red_flags_data.get('reasoning', 'See flags below.')}", icon="🚩")
                else:
                    st.success("*No Red Flags Detected*", icon="✅")
            
            st.divider()
            
            sub_tab1, sub_tab2, sub_tab3, sub_tab4, sub_tab5 = st.tabs([
                "Strengths & Weaknesses", "Skill & Match Map", "Interview Kit", "Growth Plan", "Team Notes"
            ])
            
            with sub_tab1:
                c1, c2 = st.columns(2)
                sw_data = report.get('summary_sw', {})
                with c1:
                    st.subheader("Strengths")
                    st.multiselect("Strengths", sw_data.get('strengths', []), sw_data.get('strengths', []), disabled=True, key=f"str_{selected_cand_id}")
                with c2:
                    st.subheader("Weaknesses")
                    st.multiselect("Weaknesses", sw_data.get('weaknesses', []), sw_data.get('weaknesses', []), disabled=True, key=f"weak_{selected_cand_id}")

            with sub_tab2:
                st.subheader("JD Match Map & ATS Score")
                ats_data = report.get('skills_ats', {})
                st.metric("Keyword ATS Score", f"{ats_data.get('ats_score', 0)}%")
                
                # --- NEW V8: Visual Match Map ---
                match_data = ats_data.get('match_map', {})
                exact = len(match_data.get('exact_matches', []))
                partial = len(match_data.get('partial_matches', []))
                missing = len(match_data.get('missing_keywords', []))
                total_skills = exact + partial + missing
                
                if total_skills > 0:
                    st.text("Exact Matches")
                    st.progress(exact / total_skills)
                    st.text("Partial Matches")
                    st.progress(partial / total_skills)
                    st.text("Missing Keywords")
                    st.progress(missing / total_skills)

                with st.expander("Show Keyword Lists"):
                    c1, c2, c3 = st.columns(3)
                    c1.multiselect("Exact", match_data.get('exact_matches', []), match_data.get('exact_matches', []), disabled=True, key=f"ex_{selected_cand_id}")
                    c2.multiselect("Partial", match_data.get('partial_matches', []), match_data.get('partial_matches', []), disabled=True, key=f"par_{selected_cand_id}")
                    c3.multiselect("Missing", match_data.get('missing_keywords', []), match_data.get('missing_keywords', []), disabled=True, key=f"miss_{selected_cand_id}")
                
            with sub_tab3:
                st.subheader("Tailored Interview Kit")
                interview_data = report.get('interview_questions', {})
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("*Behavioral Questions*")
                    for q in interview_data.get('behavioral', []): st.markdown(f"- {q}")
                with c2:
                    st.markdown("*Technical Questions*")
                    for q in interview_data.get('technical', []): st.markdown(f"- {q}")
            
            with sub_tab4:
                st.subheader("Candidate Growth Plan")
                growth_data = report.get('growth_plan', {})
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("*Resume Improvement Suggestions*")
                    for imp in growth_data.get('resume_improvements', []): st.markdown(f"- {imp}")
                with c2:
                    st.markdown("*Skill Gap Upskilling Roadmap*")
                    for road in growth_data.get('skill_gap_roadmap', []): st.markdown(f"- {road}")
            
            # --- NEW V8: Team Notes ---
            with sub_tab5:
                st.subheader("Collaborative Team Notes")
                with get_db() as conn:
                    notes = conn.execute(
                        "SELECT * FROM team_notes WHERE candidate_id = ? ORDER BY created_at DESC",
                        (selected_cand_id,)
                    ).fetchall()
                
                for note in notes:
                    st.info(f"{note['author']}** ({note['created_at']}):\n\n{note['note']}")
                
                with st.form("new_note_form"):
                    note_text = st.text_area("Add a new note...")
                    if st.form_submit_button("Save Note"):
                        if note_text:
                            with get_db() as conn:
                                conn.execute(
                                    "INSERT INTO team_notes (candidate_id, note) VALUES (?, ?)",
                                    (selected_cand_id, note_text)
                                )
                                conn.commit()
                            st.rerun()
        
        st.divider()
        # --- Candidate Compare Section ---
        st.header("Candidate Compare")
        st.markdown("Select any two candidates who have had a *Deep Dive* analysis completed.")
        
        deep_dive_candidates = [r for r in candidates_rows if r['deep_dive_json']]
        
        if len(deep_dive_candidates) < 2:
            st.warning("Please run a 'Deep Dive' analysis on at least two candidates to compare.")
        else:
            cand_a_id = st.selectbox(
                "Select Candidate A", 
                [r['id'] for r in deep_dive_candidates], 
                format_func=lambda x: [r['filename'] for r in deep_dive_candidates if r['id'] == x][0],
                key="comp_a"
            )
            cand_b_id = st.selectbox(
                "Select Candidate B",
                [r['id'] for r in deep_dive_candidates if r['id'] != cand_a_id],
                format_func=lambda x: [r['filename'] for r in deep_dive_candidates if r['id'] == x][0],
                key="comp_b"
            )
            
            if st.button("Compare Candidates", type="primary", use_container_width=True):
                if cand_a_id and cand_b_id:
                    with st.spinner("🤖 Generating AI comparison..."):
                        cand_a_data = json.loads([r['deep_dive_json'] for r in deep_dive_candidates if r['id'] == cand_a_id][0])
                        cand_b_data = json.loads([r['deep_dive_json'] for r in deep_dive_candidates if r['id'] == cand_b_id][0])
                        
                        # Add filenames to data for the prompt
                        cand_a_data['filename'] = [r['filename'] for r in deep_dive_candidates if r['id'] == cand_a_id][0]
                        cand_b_data['filename'] = [r['filename'] for r in deep_dive_candidates if r['id'] == cand_b_id][0]
                        
                        context = {
                            "job_data": json.dumps(json.loads(job_row['parsed_json'])),
                            "company_culture": job_row['culture_text'],
                            "candidate_a_data": json.dumps(cand_a_data),
                            "candidate_b_data": json.dumps(cand_b_data),
                        }
                        try:
                            compare_md = asyncio.run(run_ai_copilot(DEEP_DIVE_PROMPTS['compare']['prompt'].format(**context)))
                            st.markdown(compare_md)
                        except Exception as e:
                            st.error(f"Could not generate comparison: {e}")
                else:
                    st.error("Please select two different candidates.")


# --- Main entry point ---
if _name_ == "_main_":
    main()
