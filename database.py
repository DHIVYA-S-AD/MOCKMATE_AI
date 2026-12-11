import sqlite3


# =========================================================
# DATABASE CONFIGURATION
# =========================================================

DB_NAME = "database.db"


# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_connection():

    conn = sqlite3.connect(
        DB_NAME
    )

    conn.row_factory = sqlite3.Row

    return conn


# =========================================================
# INITIALIZE DATABASE
# =========================================================

def init_db():

    conn = get_connection()

    cursor = conn.cursor()


    # =====================================================
    # USERS
    # =====================================================

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            name TEXT NOT NULL,

            email TEXT UNIQUE NOT NULL,

            password TEXT NOT NULL

        )
    """)


    # =====================================================
    # INTERVIEW SESSIONS
    # =====================================================

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS interview_sessions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            user_id INTEGER,

            job_role TEXT,

            domain TEXT,

            difficulty TEXT,

            interview_type TEXT,

            started_at TIMESTAMP
                DEFAULT CURRENT_TIMESTAMP,

            completed_at TIMESTAMP,

            status TEXT
                DEFAULT 'started',

            FOREIGN KEY (user_id)
                REFERENCES users(id)

        )
    """)


    # =====================================================
    # INTERVIEW QUESTIONS
    # =====================================================

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS interview_questions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            session_id INTEGER,

            question_number INTEGER,

            question TEXT,

            created_at TIMESTAMP
                DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (session_id)
                REFERENCES interview_sessions(id)

        )
    """)


    # =====================================================
    # CANDIDATE RESPONSES
    # =====================================================

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS candidate_responses (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            session_id INTEGER,

            question_id INTEGER,

            answer TEXT,

            answered_at TIMESTAMP
                DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (session_id)
                REFERENCES interview_sessions(id),

            FOREIGN KEY (question_id)
                REFERENCES interview_questions(id)

        )
    """)


    # =====================================================
    # RESPONSE EVALUATIONS
    # =====================================================

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS response_evaluations (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            response_id INTEGER,

            relevance_score REAL,

            correctness_score REAL,

            clarity_score REAL,

            completeness_score REAL,

            feedback TEXT,

            created_at TIMESTAMP
                DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (response_id)
                REFERENCES candidate_responses(id)

        )
    """)


    # =====================================================
    # FACIAL OBSERVATIONS
    # =====================================================

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS facial_observations (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            session_id INTEGER,

            face_count INTEGER,

            eye_count INTEGER,

            smile_detected INTEGER,

            observation TEXT,

            created_at TIMESTAMP
                DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (session_id)
                REFERENCES interview_sessions(id)

        )
    """)


    # =====================================================
    # SAVE DATABASE
    # =====================================================

    conn.commit()

    conn.close()


# =========================================================
# CREATE USER
# =========================================================

def create_user(
    name,
    email,
    password
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO users
        (
            name,
            email,
            password
        )
        VALUES (?, ?, ?)
    """, (
        name,
        email,
        password
    ))

    conn.commit()

    user_id = cursor.lastrowid

    conn.close()

    return user_id


# =========================================================
# GET USER BY EMAIL
# =========================================================

def get_user_by_email(email):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM users
        WHERE email = ?
    """, (
        email,
    ))

    user = cursor.fetchone()

    conn.close()

    return user


# =========================================================
# CREATE INTERVIEW SESSION
# =========================================================

def create_interview_session(
    user_id,
    job_role,
    domain,
    difficulty,
    interview_type
):

    conn = get_connection()

    cursor = conn.cursor()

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
        user_id,
        job_role,
        domain,
        difficulty,
        interview_type,
        "started"
    ))

    conn.commit()

    session_id = cursor.lastrowid

    conn.close()

    return session_id


# =========================================================
# SAVE QUESTION
# =========================================================

def save_question(
    session_id,
    question_number,
    question
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO interview_questions
        (
            session_id,
            question_number,
            question
        )
        VALUES (?, ?, ?)
    """, (
        session_id,
        question_number,
        question
    ))

    conn.commit()

    question_id = cursor.lastrowid

    conn.close()

    return question_id


# =========================================================
# SAVE RESPONSE
# =========================================================

def save_response(
    session_id,
    question_id,
    answer
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO candidate_responses
        (
            session_id,
            question_id,
            answer
        )
        VALUES (?, ?, ?)
    """, (
        session_id,
        question_id,
        answer
    ))

    conn.commit()

    response_id = cursor.lastrowid

    conn.close()

    return response_id


# =========================================================
# SAVE EVALUATION
# =========================================================

def save_evaluation(
    response_id,
    relevance_score,
    correctness_score,
    clarity_score,
    completeness_score,
    feedback
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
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
        relevance_score,
        correctness_score,
        clarity_score,
        completeness_score,
        feedback
    ))

    conn.commit()

    evaluation_id = cursor.lastrowid

    conn.close()

    return evaluation_id


# =========================================================
# SAVE FACIAL OBSERVATION
# =========================================================

def save_facial_observation(
    session_id,
    face_count,
    eye_count,
    smile_detected,
    observation
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO facial_observations
        (
            session_id,
            face_count,
            eye_count,
            smile_detected,
            observation
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        session_id,
        face_count,
        eye_count,
        1 if smile_detected else 0,
        observation
    ))

    conn.commit()

    observation_id = cursor.lastrowid

    conn.close()

    return observation_id


# =========================================================
# UPDATE SESSION AS COMPLETED
# =========================================================

def update_session_completed(
    session_id
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        UPDATE interview_sessions

        SET
            completed_at =
                CURRENT_TIMESTAMP,

            status = 'completed'

        WHERE id = ?
    """, (
        session_id,
    ))

    conn.commit()

    conn.close()


# =========================================================
# GET FACIAL OBSERVATIONS
# =========================================================

def get_facial_observations(
    session_id
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM facial_observations

        WHERE session_id = ?

        ORDER BY created_at ASC
    """, (
        session_id,
    ))

    observations = cursor.fetchall()

    conn.close()

    return observations


# =========================================================
# GET SESSION QUESTIONS
# =========================================================

def get_session_questions(
    session_id
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM interview_questions

        WHERE session_id = ?

        ORDER BY question_number ASC
    """, (
        session_id,
    ))

    questions = cursor.fetchall()

    conn.close()

    return questions


# =========================================================
# GET SESSION RESPONSES
# =========================================================

def get_session_responses(
    session_id
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM candidate_responses

        WHERE session_id = ?

        ORDER BY answered_at ASC
    """, (
        session_id,
    ))

    responses = cursor.fetchall()

    conn.close()

    return responses


# =========================================================
# GET SESSION EVALUATIONS
# =========================================================

def get_session_evaluations(
    session_id
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            ce.*,

            cr.question_id,

            cr.answer

        FROM response_evaluations ce

        JOIN candidate_responses cr

        ON ce.response_id = cr.id

        WHERE cr.session_id = ?

        ORDER BY ce.created_at ASC
    """, (
        session_id,
    ))

    evaluations = cursor.fetchall()

    conn.close()

    return evaluations


# =========================================================
# RUN DATABASE INITIALIZATION
# =========================================================

if __name__ == "__main__":

    init_db()

    print(
        "MockMate AI database initialized successfully."
    )