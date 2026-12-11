from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

from google import genai
from resume_parser import extract_resume_text

from dotenv import load_dotenv

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    jsonify
)

import sqlite3
import os
import json
import base64
import re
import numpy as np
import cv2

from facial_analysis import analyze_frame
from rag import retrieve_context
from database import (
    save_facial_observation,
    get_facial_observations,
    get_session_questions,
    get_session_responses,
    get_session_evaluations
)


# =========================================================
# FLASK APP
# =========================================================

app = Flask(__name__)

load_dotenv()


# =========================================================
# GEMINI CLIENT
# =========================================================

gemini_api_key = os.getenv("GEMINI_API_KEY")

if gemini_api_key:
    gemini_client = genai.Client(
        api_key=gemini_api_key
    )
else:
    gemini_client = None


GEMINI_MODEL = "gemini-3.8-flash"


# =========================================================
# FLASK SESSION SECRET
# =========================================================

app.secret_key = "mockmate_secret_key_123"


# =========================================================
# UPLOAD SETTINGS
# =========================================================

UPLOAD_FOLDER = "uploads"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Maximum upload size = 5 MB
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

ALLOWED_RESUME_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".jpg",
    ".jpeg",
    ".png"
}


# =========================================================
# DATABASE
# =========================================================

DATABASE = "database.db"


def get_db_connection():

    connection = sqlite3.connect(
        DATABASE
    )

    connection.row_factory = sqlite3.Row

    return connection


# =========================================================
# GEMINI HELPER
# =========================================================

def ask_gemini(prompt):

    if gemini_client is None:

        print("Gemini API key not found.")

        return None

    try:

        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        if response and response.text:

            return response.text.strip()

        print("Gemini returned an empty response.")

        return None

    except Exception as e:

        print("Gemini Error:", e)

        return None


# =========================================================
# RAG HELPER
# =========================================================

def get_rag_context(
    job_role,
    domain,
    difficulty,
    interview_type,
    question=None,
    answer=None
):

    rag_query = f"""
Job Role:
{job_role}

Technical Domain:
{domain}

Difficulty:
{difficulty}

Interview Type:
{interview_type}
"""

    if question:

        rag_query += f"""

Current Question:
{question}
"""

    if answer:

        rag_query += f"""

Candidate Answer:
{answer}
"""

    try:

        context = retrieve_context(
            rag_query,
            top_k=2
        )

        if context:

            return context

        return "No relevant knowledge was retrieved."

    except Exception as e:

        print("RAG Error:", e)

        return "No relevant knowledge was retrieved."


# =========================================================
# RESUME HELPER
# =========================================================

def get_resume_text():

    resume_text_path = session.get(
        "resume_text_path"
    )

    if not resume_text_path:

        return ""

    if not os.path.exists(
        resume_text_path
    ):

        return ""

    try:

        with open(
            resume_text_path,
            "r",
            encoding="utf-8"
        ) as file:

            text = file.read()

        return text.strip()

    except Exception as e:

        print(
            "Resume read error:",
            e
        )

        return ""


# =========================================================
# RESUME CONTEXT
# =========================================================

def get_resume_context():

    resume_text = get_resume_text()

    if not resume_text:

        return "No resume was uploaded."

    # Prevent extremely large prompts
    return resume_text[:12000]
# =========================================================
# DASHBOARD
# =========================================================

@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:
        return redirect("/")

    return render_template(
        "index.html",
        user_name=session.get("user_name", "Candidate")
    )


# =========================================================
# LOGIN PAGE
# =========================================================

@app.route("/")
def login():

    return render_template(
        "login.html"
    )


# =========================================================
# LOGIN
# =========================================================

@app.route(
    "/login",
    methods=["POST"]
)
def login_user():

    email = request.form[
        "email"
    ].strip()

    password = request.form[
        "password"
    ]

    connection = get_db_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT id, name, email, password
        FROM users
        WHERE email = ?
    """, (email,))

    user = cursor.fetchone()

    connection.close()

    if user is None:

        return render_template(
            "login.html",
            error="Email is not registered."
        )

    user_id = user["id"]

    user_name = user["name"]

    user_email = user["email"]

    hashed_password = user["password"]

    if not check_password_hash(
        hashed_password,
        password
    ):

        return render_template(
            "login.html",
            error="Incorrect password."
        )

    session["user_id"] = user_id

    session["user_name"] = user_name

    session["user_email"] = user_email

    return redirect(
    "/dashboard"
)


# =========================================================
# REGISTER
# =========================================================

@app.route(
    "/register",
    methods=["GET", "POST"]
)
def register():

    if request.method == "GET":

        return render_template(
            "register.html"
        )

    name = request.form[
        "name"
    ].strip()

    email = request.form[
        "email"
    ].strip()

    password = request.form[
        "password"
    ]

    confirm_password = request.form[
        "confirm_password"
    ]

    if not name:

        return render_template(
            "register.html",
            error="Please enter your full name."
        )

    if not email:

        return render_template(
            "register.html",
            error="Please enter your email."
        )

    if len(password) < 8:

        return render_template(
            "register.html",
            error="Password must be at least 8 characters."
        )

    if password != confirm_password:

        return render_template(
            "register.html",
            error="Passwords do not match."
        )

    hashed_password = generate_password_hash(
        password
    )

    connection = get_db_connection()

    cursor = connection.cursor()

    try:

        cursor.execute("""
            INSERT INTO users
            (name, email, password)
            VALUES (?, ?, ?)
        """, (
            name,
            email,
            hashed_password
        ))

        connection.commit()

        connection.close()

        return redirect("/")

    except sqlite3.IntegrityError:

        connection.close()

        return render_template(
            "register.html",
            error="This email is already registered. Please use another email."
        )


# =========================================================
# SETUP PAGE
# =========================================================

@app.route("/setup")
def setup():

    if "user_id" not in session:

        return redirect("/")

    return render_template(
        "setup.html",
        user_name=session.get(
            "user_name"
        )
    )


# =========================================================
# START INTERVIEW
# =========================================================

@app.route(
    "/interview",
    methods=["GET", "POST"]
)
def interview():

    if "user_id" not in session:

        return redirect("/")


    # =====================================================
    # RECEIVE SETUP FORM
    # =====================================================

    if request.method == "POST":

        name = request.form.get(
            "name",
            session.get("user_name", "")
        ).strip()

        job_role = request.form.get(
            "job_role",
            ""
        ).strip()

        domain = request.form.get(
            "domain",
            ""
        ).strip()

        difficulty = request.form.get(
            "difficulty",
            ""
        ).strip()

        interview_type = request.form.get(
            "interview_type",
            ""
        ).strip()


        session["user_name"] = name


        # =================================================
        # RESUME UPLOAD
        # =================================================

        resume = request.files.get(
            "resume"
        )

        if resume and resume.filename:

            original_filename = secure_filename(
                resume.filename
            )

            extension = os.path.splitext(
                original_filename
            )[1].lower()


            if extension not in ALLOWED_RESUME_EXTENSIONS:

                return render_template(
                    "setup.html",
                    user_name=session.get(
                        "user_name"
                    ),
                    error="Only PDF, DOCX, JPG, JPEG and PNG resumes are supported."
                )


            user_id = session.get(
                "user_id"
            )

            filename = (
                f"user_{user_id}_resume"
                f"{extension}"
            )


            resume_path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                filename
            )


            try:

                resume.save(
                    resume_path
                )


                # Extract text

                resume_text = extract_resume_text(
                    resume_path
                )


                if not resume_text:

                    return render_template(
                        "setup.html",
                        user_name=session.get(
                            "user_name"
                        ),
                        error="Could not extract text from the resume."
                    )


                # Save extracted text

                text_filename = (
                    f"user_{user_id}_resume.txt"
                )

                text_path = os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    text_filename
                )


                with open(
                    text_path,
                    "w",
                    encoding="utf-8"
                ) as file:

                    file.write(
                        resume_text
                    )


                session[
                    "resume_path"
                ] = resume_path

                session[
                    "resume_text_path"
                ] = text_path


                print(
                    "\n================================"
                )

                print(
                    "RESUME PROCESSED SUCCESSFULLY"
                )

                print(
                    "================================"
                )

                print(
                    "Resume:",
                    filename
                )

                print(
                    "Characters:",
                    len(resume_text)
                )

                print(
                    "================================\n"
                )


            except Exception as e:

                print(
                    "Resume processing error:",
                    e
                )

                return render_template(
                    "setup.html",
                    user_name=session.get(
                        "user_name"
                    ),
                    error="Unable to process the resume."
                )


        # Save interview configuration

        session["job_role"] = job_role

        session["domain"] = domain

        session["difficulty"] = difficulty

        session["interview_type"] = interview_type


        return redirect(
            url_for(
                "interview",
                name=name,
                job_role=job_role,
                domain=domain,
                difficulty=difficulty,
                interview_type=interview_type
            )
        )


    # =====================================================
    # GET INTERVIEW CONFIGURATION
    # =====================================================

    name = request.args.get(
        "name",
        session.get("user_name")
    )

    job_role = request.args.get(
        "job_role",
        session.get(
            "job_role",
            ""
        )
    )

    domain = request.args.get(
        "domain",
        session.get(
            "domain",
            ""
        )
    )

    difficulty = request.args.get(
        "difficulty",
        session.get(
            "difficulty",
            ""
        )
    )

    interview_type = request.args.get(
        "interview_type",
        session.get(
            "interview_type",
            ""
        )
    )


    session["job_role"] = job_role

    session["domain"] = domain

    session["difficulty"] = difficulty

    session["interview_type"] = interview_type


    # =====================================================
    # CREATE INTERVIEW SESSION
    # =====================================================

    connection = get_db_connection()

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO interview_sessions
        (
            user_id,
            job_role,
            domain,
            difficulty,
            interview_type,
            status
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        session["user_id"],
        job_role,
        domain,
        difficulty,
        interview_type,
        "started"
    ))

    interview_session_id = cursor.lastrowid

    session[
        "interview_session_id"
    ] = interview_session_id

    session[
        "question_number"
    ] = 1


    # =====================================================
    # RAG
    # =====================================================

    rag_context = get_rag_context(
        job_role=job_role,
        domain=domain,
        difficulty=difficulty,
        interview_type=interview_type
    )


    # =====================================================
    # RESUME CONTEXT
    # =====================================================

    resume_context = get_resume_context()


    print(
        "\n================ RAG CONTEXT ================"
    )

    print(rag_context)

    print(
        "================ RESUME CONTEXT ============"
    )

    print(resume_context[:2000])

    print(
        "=============================================\n"
    )


    # =====================================================
    # GEMINI QUESTION PROMPT
    # =====================================================

    prompt = f"""
You are an AI interviewer for MockMate AI.

This is an educational mock interview system.
It is NOT a real recruitment or hiring system.

Candidate Name:
{name}

Job Role:
{job_role}

Technical Domain:
{domain}

Difficulty:
{difficulty}

Interview Type:
{interview_type}

RESUME INFORMATION:
{resume_context}

RETRIEVED KNOWLEDGE FROM RAG:
{rag_context}

Generate ONE interview question suitable for this candidate.

Rules:

- Ask only ONE question.
- Match the selected difficulty.
- Match the job role.
- Match the technical domain.
- Use the retrieved knowledge when relevant.
- If a resume is available, personalize the question using the candidate's resume.
- The question may refer to a skill, project, education, or experience mentioned in the resume.
- Do not invent information that is not present in the resume.
- If interview type is HR, ask an HR or behavioral question.
- If interview type is Technical, ask a technical question.
- If interview type is Aptitude, ask an aptitude question.
- Do not provide the answer.
- Keep the question clear and professional.
- Return only the question.
"""


    question = ask_gemini(
        prompt
    )


    # =====================================================
    # FALLBACK QUESTION
    # =====================================================

    if not question:

        resume_text = get_resume_text()

        if resume_text:

            question = (
                "Can you explain one project or "
                "technical skill mentioned in your resume?"
            )

        else:

            domain_lower = domain.lower()

            if "python" in domain_lower:

                question = (
                    "What is Python and what are "
                    "its main features?"
                )

            elif "sql" in domain_lower:

                question = (
                    "What is SQL and what is it used for?"
                )

            elif "data" in domain_lower:

                question = (
                    "What are the main steps involved "
                    "in data analysis?"
                )

            elif "java" in domain_lower:

                question = (
                    "What are the main features of Java?"
                )

            else:

                question = (
                    "Tell me about yourself and "
                    "your technical skills."
                )


    # =====================================================
    # SAVE QUESTION
    # =====================================================

    cursor.execute("""
        INSERT INTO interview_questions
        (
            session_id,
            question_number,
            question
        )
        VALUES (?, ?, ?)
    """, (
        interview_session_id,
        1,
        question
    ))

    question_id = cursor.lastrowid

    session[
        "current_question_id"
    ] = question_id

    session[
        "current_question_text"
    ] = question

    connection.commit()

    connection.close()


    return render_template(
        "interview.html",
        user_name=name,
        job_role=job_role,
        domain=domain,
        difficulty=difficulty,
        interview_type=interview_type,
        question=question,
        question_number=1
    )


# =========================================================
# NEXT QUESTION
# =========================================================

@app.route(
    "/next_question",
    methods=["GET", "POST"]
)
def next_question():

    if "user_id" not in session:
        return jsonify({"error": "Not logged in"}), 401

    # Get the current interview session FIRST.
    interview_session_id = session.get("interview_session_id")
    if not interview_session_id:
        return jsonify({"error": "Interview session not found"}), 400

    job_role = request.args.get("job_role", session.get("job_role", ""))
    domain = request.args.get("domain", session.get("domain", ""))
    difficulty = request.args.get("difficulty", session.get("difficulty", ""))
    interview_type = request.args.get("interview_type", session.get("interview_type", ""))
    name = request.args.get("name", session.get("user_name", "Candidate"))

    # ---------------------------------------------------------
    # Load every question already asked in THIS session.
    # ---------------------------------------------------------
    previous_questions = get_session_questions(interview_session_id)
    previous_question_texts = []

    for q in previous_questions:
        try:
            # question is column 3 in the interview_questions table.
            text_value = q[3]
        except Exception:
            try:
                text_value = q["question"]
            except Exception:
                text_value = ""
        if text_value:
            previous_question_texts.append(str(text_value).strip())

    previous_questions_text = "\n".join(
        f"- {q}" for q in previous_question_texts
    ) or "- No previous questions"

    previous_question = session.get("current_question_text", "")
    previous_answer = session.get("last_answer", "")

    rag_context = get_rag_context(
        job_role,
        domain,
        difficulty,
        interview_type,
        previous_question,
        previous_answer
    )
    resume_context = get_resume_context()

    prompt = f"""
You are an AI interviewer for MockMate AI.
This is an educational mock interview system, not a hiring system.

Candidate: {name}
Job Role: {job_role}
Domain: {domain}
Difficulty: {difficulty}
Interview Type: {interview_type}

Resume:
{resume_context}

Relevant RAG knowledge:
{rag_context}

Previous question:
{previous_question}

Previous answer:
{previous_answer}

Questions already asked in this interview:
{previous_questions_text}

Generate ONE completely NEW interview question.

Rules:
- Never repeat any previous question, even with slightly different punctuation.
- Match role, domain, difficulty and interview type.
- Use the resume only when relevant and never invent resume facts.
- Technical = technical question.
- HR = behavioral/HR question.
- Aptitude = aptitude question.
- Return ONLY the question.
"""

    question = None

    # Try Gemini a few times because an occasional response can be empty.
    for attempt in range(3):
        candidate = ask_gemini(prompt)
        if not candidate:
            continue

        candidate = candidate.strip().strip('"').strip()
        candidate_norm = re.sub(r"[^a-z0-9 ]", "", candidate.lower())
        candidate_norm = re.sub(r"\s+", " ", candidate_norm).strip()

        duplicate = False
        for old in previous_question_texts:
            old_norm = re.sub(r"[^a-z0-9 ]", "", old.lower())
            old_norm = re.sub(r"\s+", " ", old_norm).strip()
            if candidate_norm == old_norm:
                duplicate = True
                break

        if not duplicate and len(candidate) >= 10:
            question = candidate
            break

        print("Duplicate/invalid Gemini question rejected:", candidate)

    # ---------------------------------------------------------
    # Safe fallback questions.
    # ---------------------------------------------------------
    domain_lower = domain.lower()

    if "python" in domain_lower:
        fallback_questions = [
            "What is the difference between a list and a tuple in Python?",
            "What are Python functions and why are they useful?",
            "What is Pandas used for in data analysis?",
            "What is exception handling in Python?",
            "What is the difference between a dictionary and a set in Python?",
            "What is a Python module?",
            "What is the difference between == and is in Python?",
            "What is a class and an object in Python?"
        ]
    elif "sql" in domain_lower:
        fallback_questions = [
            "What is a JOIN in SQL and why is it used?",
            "What is the difference between WHERE and GROUP BY?",
            "What is the purpose of the SELECT statement?",
            "What is the difference between INNER JOIN and LEFT JOIN?",
            "What is a primary key in a relational database?",
            "What is the purpose of ORDER BY in SQL?",
            "What is the difference between DELETE and DROP?"
        ]
    elif "data" in domain_lower:
        fallback_questions = [
            "What is exploratory data analysis?",
            "Why is data cleaning important?",
            "What is data visualization and why is it useful?",
            "What is the difference between mean and median?",
            "What is a histogram used for?",
            "What is the purpose of a scatter plot?",
            "What is the difference between correlation and causation?"
        ]
    elif "java" in domain_lower:
        fallback_questions = [
            "What is inheritance in Java?",
            "What is method overloading?",
            "What is the difference between an interface and an abstract class?",
            "What is encapsulation in Java?",
            "What is polymorphism in Java?",
            "What is exception handling in Java?"
        ]
    else:
        fallback_questions = [
            "Can you explain one important concept related to your technical domain?",
            "Can you give a practical example related to your technical domain?",
            "What is one important skill required for this role?",
            "How would you solve a simple problem in your chosen domain?",
            "What is a common challenge in your technical domain?"
        ]

    if not question:
        used_normalized = {
            re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", q.lower())).strip()
            for q in previous_question_texts
        }
        question = next(
            (q for q in fallback_questions if
             re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", q.lower())).strip()
             not in used_normalized),
            None
        )

    # Emergency fallback if every predefined question was already used.
    if not question:
        emergency_prompt = f"""
Generate one short, unique {difficulty} {domain} interview question for a {job_role} role.
Do not repeat these questions:
{previous_questions_text}
Return only the new question.
"""
        emergency = ask_gemini(emergency_prompt)
        if emergency:
            question = emergency.strip()
        else:
            question = f"How would you apply an important {domain} concept to a practical problem?"

    # ---------------------------------------------------------
    # Question number and database save.
    # ---------------------------------------------------------
    question_number = int(session.get("question_number", 1)) + 1
    session["question_number"] = question_number

    connection = get_db_connection()
    cursor = connection.cursor()
    cursor.execute("""
        INSERT INTO interview_questions
        (session_id, question_number, question)
        VALUES (?, ?, ?)
    """, (interview_session_id, question_number, question))

    question_id = cursor.lastrowid
    connection.commit()
    connection.close()

    session["current_question_id"] = question_id
    session["current_question_text"] = question

    print("\n================ NEW QUESTION ================")
    print("Question number:", question_number)
    print("Previous question count:", len(previous_question_texts))
    print("Question:", question)
    print("==============================================\n")

    return jsonify({
        "question": question,
        "question_number": question_number
    })


# =========================================================
# ANALYZE CANDIDATE ANSWER
# =========================================================

@app.route(
    "/analyze_answer",
    methods=["POST"]
)
def analyze_answer():

    if "user_id" not in session:
        return jsonify({"success": False, "error": "Not logged in"}), 401

    data = request.get_json(silent=True) or {}
    answer = str(data.get("answer", "")).strip()
    question = str(data.get("question", session.get("current_question_text", ""))).strip()
    job_role = str(data.get("job_role", session.get("job_role", ""))).strip()
    domain = str(data.get("domain", session.get("domain", ""))).strip()
    difficulty = str(data.get("difficulty", session.get("difficulty", ""))).strip()
    interview_type = str(data.get("interview_type", session.get("interview_type", ""))).strip()

    if not answer:
        return jsonify({
            "success": True,
            "response": "Take your time. You can continue when you're ready.",
            "thinking": True,
            "next_question": question,
            "relevance_score": 0,
            "correctness_score": 0,
            "clarity_score": 0,
            "completeness_score": 0
        })

    interview_session_id = session.get("interview_session_id")
    question_id = session.get("current_question_id")
    response_id = None

    if interview_session_id and question_id:
        try:
            connection = get_db_connection()
            cursor = connection.cursor()
            cursor.execute("""
                INSERT INTO candidate_responses
                (session_id, question_id, answer)
                VALUES (?, ?, ?)
            """, (interview_session_id, question_id, answer))
            response_id = cursor.lastrowid
            connection.commit()
            connection.close()
        except Exception as e:
            print("Database Response Save Error:", e)

    rag_context = get_rag_context(
        job_role=job_role,
        domain=domain,
        difficulty=difficulty,
        interview_type=interview_type,
        question=question,
        answer=answer
    )
    resume_context = get_resume_context()

    prompt = f"""
You are MockMate AI, a friendly AI interviewer.
This is an educational interview preparation system, not a hiring system.

Job Role: {job_role}
Technical Domain: {domain}
Difficulty: {difficulty}
Interview Type: {interview_type}

Resume:
{resume_context}

Question:
{question}

Candidate Answer:
{answer}

Relevant RAG Knowledge:
{rag_context}

Evaluate ONLY the candidate's answer to the question.

Scoring guide:
- relevance_score: 0-10, how directly the answer addresses the question
- correctness_score: 0-10, factual/technical correctness
- clarity_score: 0-10, how understandable and organized the answer is
- completeness_score: 0-10, how sufficiently the answer covers the question

Be strict enough to distinguish weak, partial and strong answers.
Do NOT give every answer the same score.
A very short, vague or unrelated answer should receive a low score.
A partially correct answer should receive a middle score.
A clear, accurate and complete answer should receive a high score.

Feedback rules:
- Be short, specific and constructive.
- If correct, briefly acknowledge what was done well.
- If partially correct, say what is missing.
- If incorrect, politely explain the key correction.
- If the candidate says they do not know, respond empathetically.
- Do not make hiring decisions.

Return ONLY valid JSON, with no markdown:
{{
  "thinking": false,
  "response": "short specific feedback",
  "next_question": "one relevant next interview question",
  "relevance_score": 0,
  "correctness_score": 0,
  "clarity_score": 0,
  "completeness_score": 0
}}

All four scores must be integers from 0 to 10.
"""

    result_text = ask_gemini(prompt)

    print("\n================ GEMINI ANSWER RESULT ================")
    print(result_text)
    print("=======================================================\n")

    evaluation = None

    if result_text:
        try:
            cleaned = result_text.strip()
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned)
            evaluation = json.loads(cleaned)
        except Exception as e:
            print("JSON parsing error:", e)
            print("RAW GEMINI RESPONSE:", result_text)

    # ---------------------------------------------------------
    # Validate Gemini scores. Never silently replace them with 5.
    # ---------------------------------------------------------
    def valid_score(value):
        try:
            value = int(round(float(value)))
            return max(0, min(10, value))
        except Exception:
            return None

    if isinstance(evaluation, dict):
        for key in (
            "relevance_score",
            "correctness_score",
            "clarity_score",
            "completeness_score"
        ):
            evaluation[key] = valid_score(evaluation.get(key))

        if any(evaluation.get(k) is None for k in (
            "relevance_score",
            "correctness_score",
            "clarity_score",
            "completeness_score"
        )):
            evaluation = None

    # ---------------------------------------------------------
    # Meaningful local fallback when Gemini fails or JSON is bad.
    # This is intentionally NOT 5/5/5/5.
    # ---------------------------------------------------------
    if not evaluation:
        answer_words = set(re.findall(r"[a-zA-Z0-9]+", answer.lower()))
        question_words = set(re.findall(r"[a-zA-Z0-9]+", question.lower()))
        stop_words = {
            "the", "a", "an", "is", "are", "was", "were", "what", "why",
            "how", "can", "you", "your", "and", "or", "to", "of", "in",
            "for", "on", "with", "do", "does", "this", "that", "it"
        }
        meaningful_question_words = question_words - stop_words
        overlap = len(answer_words & meaningful_question_words)
        coverage = overlap / max(1, len(meaningful_question_words))
        word_count = len(answer_words)

        if word_count == 0:
            relevance = correctness = clarity = completeness = 0
        else:
            relevance = min(10, max(1, round(3 + coverage * 7)))
            clarity = min(10, max(1, 3 + min(7, word_count // 12)))
            completeness = min(10, max(1, 2 + min(8, word_count // 15)))

            uncertainty_words = {"dont", "don't", "know", "not", "sure", "maybe", "guess"}
            if answer_words & uncertainty_words and word_count < 12:
                relevance = min(relevance, 3)
                correctness = 1
                completeness = min(completeness, 2)
            else:
                correctness = min(10, max(1, round((relevance + clarity + completeness) / 3)))

        evaluation = {
            "thinking": False,
            "response": (
                "Your answer has been recorded. Try to include the key concept "
                "and a practical example for a stronger response."
            ),
            "next_question": "Can you explain another important concept related to your domain?",
            "relevance_score": relevance,
            "correctness_score": correctness,
            "clarity_score": clarity,
            "completeness_score": completeness
        }

    # Ensure final values are always safe integers 0-10.
    for key in (
        "relevance_score",
        "correctness_score",
        "clarity_score",
        "completeness_score"
    ):
        score = valid_score(evaluation.get(key))
        evaluation[key] = 0 if score is None else score

    if response_id:
        try:
            connection = get_db_connection()
            connection.execute("""
                INSERT INTO response_evaluations
                (
                    response_id,
                    relevance_score,
                    correctness_score,
                    clarity_score,
                    completeness_score,
                    feedback
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                response_id,
                evaluation["relevance_score"],
                evaluation["correctness_score"],
                evaluation["clarity_score"],
                evaluation["completeness_score"],
                evaluation.get("response", "")
            ))
            connection.commit()
            connection.close()
        except Exception as e:
            print("Evaluation Database Error:", e)

    session["last_answer"] = answer
    session["last_evaluation"] = evaluation

    return jsonify({
        "success": True,
        "thinking": bool(evaluation.get("thinking", False)),
        "response": evaluation.get("response", "Thank you for your answer."),
        "next_question": evaluation.get("next_question", "Let's continue with the next question."),
        "relevance_score": evaluation["relevance_score"],
        "correctness_score": evaluation["correctness_score"],
        "clarity_score": evaluation["clarity_score"],
        "completeness_score": evaluation["completeness_score"]
    })


# =========================================================
# FACIAL ANALYSIS
# =========================================================

@app.route(
    "/analyze_face",
    methods=["POST"]
)
def analyze_face():

    if "user_id" not in session:

        return jsonify({
            "success": False,
            "error": "Not logged in"
        }), 401


    data = request.get_json() or {}

    image_data = data.get(
        "image",
        ""
    )


    if not image_data:

        return jsonify({
            "success": False,
            "error": "No image received"
        }), 400


    try:

        if "," in image_data:

            image_data = image_data.split(
                ",",
                1
            )[1]


        image_bytes = base64.b64decode(
            image_data
        )


        np_arr = np.frombuffer(
            image_bytes,
            np.uint8
        )


        frame = cv2.imdecode(
            np_arr,
            cv2.IMREAD_COLOR
        )


        if frame is None:

            return jsonify({
                "success": False,
                "error": "Invalid image"
            }), 400


        result = analyze_frame(
            frame
        )


        # =================================================
        # SAVE FACIAL OBSERVATION
        # =================================================

        interview_session_id = session.get(
            "interview_session_id"
        )


        if interview_session_id:

            try:

                save_facial_observation(
                    interview_session_id,

                    result.get(
                        "face_count",
                        0
                    ),

                    result.get(
                        "eye_count",
                        0
                    ),

                    result.get(
                        "smile_detected",
                        False
                    ),

                    result.get(
                        "observation",
                        ""
                    )
                )

            except Exception as e:

                print(
                    "Facial observation save error:",
                    e
                )


        return jsonify({

            "success": True,

            **result

        })


    except Exception as e:

        print(
            "Face analysis error:",
            e
        )


        return jsonify({

            "success": False,

            "error":
                "Unable to analyze frame"

        }), 500


# =========================================================
# REPEATED WORD ANALYSIS
# =========================================================

@app.route(
    "/analyze_words",
    methods=["GET"]
)
def analyze_words():

    if "user_id" not in session:

        return jsonify({

            "success": False,

            "error":
                "Not logged in"

        }), 401


    interview_session_id = session.get(
        "interview_session_id"
    )


    if not interview_session_id:

        return jsonify({

            "success": False,

            "error":
                "No active interview session"

        }), 400


    try:

        connection = get_db_connection()

        cursor = connection.cursor()


        cursor.execute("""
            SELECT answer
            FROM candidate_responses
            WHERE session_id = ?
            ORDER BY answered_at ASC
        """, (
            interview_session_id,
        ))


        rows = cursor.fetchall()

        connection.close()


        # =================================================
        # COMBINE ALL ANSWERS
        # =================================================

        all_answers = " ".join(

            row["answer"]

            for row in rows

            if row["answer"]

        )


        # =================================================
        # WORD EXTRACTION
        # =================================================

        words = re.findall(
            r"\b[a-zA-Z']+\b",
            all_answers.lower()
        )


        # =================================================
        # STOP WORDS
        # =================================================

        stop_words = {

            "a",
            "an",
            "the",
            "and",
            "or",
            "but",
            "if",
            "then",
            "than",
            "is",
            "am",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "to",
            "of",
            "in",
            "on",
            "at",
            "for",
            "from",
            "with",
            "by",
            "as",
            "it",
            "this",
            "that",
            "these",
            "those",
            "i",
            "me",
            "my",
            "mine",
            "we",
            "our",
            "you",
            "your",
            "he",
            "she",
            "they",
            "their",
            "them",
            "do",
            "does",
            "did",
            "have",
            "has",
            "had",
            "can",
            "could",
            "will",
            "would",
            "should",
            "not",
            "so",
            "very"

        }


        meaningful_words = [

            word

            for word in words

            if word not in stop_words

            and len(word) > 2

        ]


        # =================================================
        # WORD FREQUENCY
        # =================================================

        word_frequency = {}


        for word in meaningful_words:

            word_frequency[word] = (

                word_frequency.get(
                    word,
                    0
                ) + 1

            )


        # =================================================
        # REPEATED WORDS
        # =================================================

        repeated_words = {

            word: count

            for word, count

            in word_frequency.items()

            if count > 1

        }


        # =================================================
        # SORT
        # =================================================

        top_repeated = sorted(

            repeated_words.items(),

            key=lambda item: item[1],

            reverse=True

        )


        top_repeated = top_repeated[:15]


        total_words = len(words)

        unique_words = len(
            set(words)
        )


        repeated_word_occurrences = sum(

            count - 1

            for count

            in repeated_words.values()

        )


        repeated_unique_words = len(
            repeated_words
        )


        if total_words > 0:

            repetition_percentage = round(

                (

                    repeated_word_occurrences

                    / total_words

                ) * 100,

                2

            )

        else:

            repetition_percentage = 0


        return jsonify({

            "success": True,

            "total_words":
                total_words,

            "unique_words":
                unique_words,

            "repeated_word_occurrences":
                repeated_word_occurrences,

            "repeated_unique_words":
                repeated_unique_words,

            "repetition_percentage":
                repetition_percentage,

            "top_repeated_words": [

                {

                    "word":
                        word,

                    "count":
                        count

                }

                for word, count

                in top_repeated

            ]

        })


    except Exception as e:

        print(
            "Word analysis error:",
            e
        )


        return jsonify({

            "success": False,

            "error":
                "Unable to analyze repeated words"

        }), 500
# =========================================================
# COMPLETE INTERVIEW
# =========================================================

@app.route(
    "/complete_interview",
    methods=["GET", "POST"]
)
def complete_interview():

    if "user_id" not in session:

        return jsonify({
            "success": False,
            "error": "Not logged in"
        }), 401

    interview_session_id = session.get(
        "interview_session_id"
    )

    if not interview_session_id:

        return jsonify({
            "success": False,
            "error": "No interview session found"
        }), 400

    try:

        connection = get_db_connection()

        cursor = connection.cursor()

        cursor.execute("""
            UPDATE interview_sessions
            SET completed_at = CURRENT_TIMESTAMP,
                status = 'completed'
            WHERE id = ?
        """, (
            interview_session_id,
        ))

        connection.commit()

        connection.close()

        # Store completed interview
        session["completed_session_id"] = (
            interview_session_id
        )

        return jsonify({

            "success": True,

            "message":
                "Interview completed successfully.",

            "redirect":
                "/report"

        })

    except Exception as e:

        print(
            "Interview completion error:",
            e
        )

        return jsonify({

            "success": False,

            "error":
                "Unable to complete interview"

        }), 500
    #===============-===========================
    #interview report
    #==============================================
@app.route("/report")
def report():

    if "user_id" not in session:
        return redirect("/login")

    try:

        # =====================================================
        # GET SESSION ID
        # =====================================================

        session_id = request.args.get("session_id")

        if session_id:
            completed_session_id = int(session_id)
        else:
            completed_session_id = session.get(
                "completed_session_id"
            )

        if not completed_session_id:
            return redirect("/history")

        # =====================================================
        # VERIFY SESSION BELONGS TO CURRENT USER
        # =====================================================

        connection = get_db_connection()
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                id,
                user_id,
                job_role,
                domain,
                difficulty,
                interview_type,
                started_at,
                completed_at,
                status
            FROM interview_sessions
            WHERE id = ?
              AND user_id = ?
        """, (
            completed_session_id,
            session["user_id"]
        ))

        interview_session = cursor.fetchone()

        connection.close()

        if not interview_session:
            return redirect("/history")

        # =====================================================
        # GET INTERVIEW DATA
        # =====================================================

        questions = get_session_questions(
            completed_session_id
        )

        responses = get_session_responses(
            completed_session_id
        )

        evaluations = get_session_evaluations(
            completed_session_id
        )

        facial_observations = get_facial_observations(
            completed_session_id
        )

        # =====================================================
        # CALCULATE MARKS
        # =====================================================

        total_score = 0

        evaluation_count = 0

        relevance_total = 0
        correctness_total = 0
        clarity_total = 0
        completeness_total = 0

        for evaluation in evaluations:

            try:

                relevance = float(
                    evaluation[2] or 0
                )

                correctness = float(
                    evaluation[3] or 0
                )

                clarity = float(
                    evaluation[4] or 0
                )

                completeness = float(
                    evaluation[5] or 0
                )

                relevance_total += relevance
                correctness_total += correctness
                clarity_total += clarity
                completeness_total += completeness

                question_score = (
                    relevance
                    + correctness
                    + clarity
                    + completeness
                ) / 4

                total_score += question_score

                evaluation_count += 1

            except Exception as e:

                print(
                    "Evaluation processing error:",
                    e
                )

        # =====================================================
        # AVERAGE SCORE
        # =====================================================

        if evaluation_count > 0:

            average_score = round(
                total_score /
                evaluation_count,
                2
            )

            relevance_average = round(
                relevance_total /
                evaluation_count,
                2
            )

            correctness_average = round(
                correctness_total /
                evaluation_count,
                2
            )

            clarity_average = round(
                clarity_total /
                evaluation_count,
                2
            )

            completeness_average = round(
                completeness_total /
                evaluation_count,
                2
            )

        else:

            average_score = 0
            relevance_average = 0
            correctness_average = 0
            clarity_average = 0
            completeness_average = 0

        # =====================================================
        # OVERALL PERCENTAGE
        # =====================================================

        overall_percentage = round(
            (
                average_score /
                10
            ) * 100,
            2
        )

        # =====================================================
        # REPEATED WORD ANALYSIS
        # =====================================================

        all_answers = []

        for response in responses:

            try:

                answer = response[3]

                if answer:
                    all_answers.append(
                        str(answer)
                    )

            except Exception:
                continue

        combined_text = " ".join(
            all_answers
        )

        words = re.findall(
            r"\b[a-zA-Z]+\b",
            combined_text.lower()
        )

        stop_words = {
            "a", "an", "the",
            "and", "or", "but",
            "if", "then", "than",
            "is", "am", "are",
            "was", "were",
            "be", "been", "being",
            "to", "of", "in",
            "on", "at", "for",
            "from", "with", "by",
            "as", "it", "this",
            "that", "these",
            "those", "i", "me",
            "my", "mine",
            "we", "our", "you",
            "your", "he", "she",
            "they", "their",
            "them", "do",
            "does", "did",
            "have", "has",
            "had", "can",
            "could", "will",
            "would", "should",
            "not", "so", "very"
        }

        meaningful_words = [
            word
            for word in words
            if word not in stop_words
            and len(word) > 2
        ]

        word_frequency = {}

        for word in meaningful_words:

            word_frequency[word] = (
                word_frequency.get(
                    word,
                    0
                ) + 1
            )

        repeated_words = {
            word: count
            for word, count
            in word_frequency.items()
            if count > 1
        }

        repeated_word_occurrences = sum(
            count - 1
            for count
            in repeated_words.values()
        )

        repeated_unique_words = len(
            repeated_words
        )

        total_words = len(words)

        unique_words = len(
            set(words)
        )

        if total_words > 0:

            repetition_percentage = round(
                (
                    repeated_word_occurrences /
                    total_words
                ) * 100,
                2
            )

        else:

            repetition_percentage = 0

        top_repeated = sorted(
            repeated_words.items(),
            key=lambda item: item[1],
            reverse=True
        )

        top_repeated = top_repeated[:10]

        # =====================================================
        # REPORT DATA
        # =====================================================

        report_data = {

            "user_name":
                session.get(
                    "user_name",
                    "Candidate"
                ),

            "session_id":
                completed_session_id,

            "job_role":
                interview_session[2],

            "domain":
                interview_session[3],

            "difficulty":
                interview_session[4],

            "interview_type":
                interview_session[5],

            "started_at":
                interview_session[6],

            "completed_at":
                interview_session[7],

            "status":
                interview_session[8],

            "total_questions":
                len(questions),

            "total_answers":
                len(responses),

            "evaluation_count":
                evaluation_count,

            "average_score":
                average_score,

            "overall_percentage":
                overall_percentage,

            "relevance_score":
                relevance_average,

            "correctness_score":
                correctness_average,

            "clarity_score":
                clarity_average,

            "completeness_score":
                completeness_average,

            "facial_observations":
                len(facial_observations),

            "total_words":
                total_words,

            "unique_words":
                unique_words,

            "repeated_word_occurrences":
                repeated_word_occurrences,

            "repeated_unique_words":
                repeated_unique_words,

            "repetition_percentage":
                repetition_percentage,

            "top_repeated_words":
                top_repeated
        }

        print(
            "========================================"
        )

        print(
            "REPORT USING SESSION:",
            completed_session_id
        )

        print(
            "REPORT DATA:",
            report_data
        )

        print(
            "========================================"
        )

        # =====================================================
        # SHOW REPORT
        # =====================================================

        return render_template(
            "report.html",
            report=report_data
        )

    except Exception as e:

        print(
            "Report generation error:",
            e
        )

        return (
            "Unable to generate interview report.",
            500
        )
#=================================
#history
#=================================
@app.route("/history")
def history():

    if "user_id" not in session:
        return redirect("/login")

    try:

        connection = get_db_connection()
        cursor = connection.cursor()

        # =====================================================
        # GET USER'S INTERVIEW HISTORY
        # =====================================================

        cursor.execute("""
            SELECT
                s.id,
                s.job_role,
                s.domain,
                s.difficulty,
                s.interview_type,
                s.started_at,
                s.completed_at,
                s.status
            FROM interview_sessions s
            WHERE s.user_id = ?
            ORDER BY s.id DESC
        """, (
            session["user_id"],
        ))

        sessions = cursor.fetchall()

        # =====================================================
        # BUILD HISTORY DATA
        # =====================================================

        history_data = []

        for interview in sessions:

            session_id = interview[0]

            job_role = interview[1] or "Not specified"

            domain = interview[2] or "Not specified"

            difficulty = interview[3] or "Not specified"

            interview_type = interview[4] or "Not specified"

            started_at = interview[5]

            completed_at = interview[6]

            status = interview[7]

            # =================================================
            # GET EVALUATIONS FOR THIS INTERVIEW
            # =================================================

            evaluations = get_session_evaluations(
                session_id
            )

            total_score = 0

            evaluation_count = 0

            for evaluation in evaluations:

                try:

                    relevance = float(
                        evaluation[2] or 0
                    )

                    correctness = float(
                        evaluation[3] or 0
                    )

                    clarity = float(
                        evaluation[4] or 0
                    )

                    completeness = float(
                        evaluation[5] or 0
                    )

                    question_score = (
                        relevance
                        + correctness
                        + clarity
                        + completeness
                    ) / 4

                    total_score += question_score

                    evaluation_count += 1

                except Exception as e:

                    print(
                        "History evaluation error:",
                        e
                    )

            # =================================================
            # CALCULATE SCORE
            # =================================================

            if evaluation_count > 0:

                average_score = round(
                    total_score /
                    evaluation_count,
                    2
                )

                percentage = round(
                    (
                        average_score / 10
                    ) * 100,
                    2
                )

            else:

                average_score = 0

                percentage = 0

            # =================================================
            # QUESTION COUNT
            # =================================================

            questions = get_session_questions(
                session_id
            )

            responses = get_session_responses(
                session_id
            )

            # =================================================
            # ADD HISTORY ITEM
            # =================================================

            history_data.append({

                "session_id":
                    session_id,

                "job_role":
                    job_role,

                "domain":
                    domain,

                "difficulty":
                    difficulty,

                "interview_type":
                    interview_type,

                "started_at":
                    started_at,

                "completed_at":
                    completed_at,

                "status":
                    status,

                "question_count":
                    len(questions),

                "answer_count":
                    len(responses),

                "average_score":
                    average_score,

                "percentage":
                    percentage,

                "evaluation_count":
                    evaluation_count
            })

        connection.close()

        print(
            "INTERVIEW HISTORY:",
            history_data
        )

        return render_template(
            "history.html",
            history=history_data
        )

    except Exception as e:

        print(
            "History error:",
            e
        )

        return (
            "Unable to load interview history.",
            500
        )

# =========================================================
# LOGOUT
# =========================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect("/")


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )