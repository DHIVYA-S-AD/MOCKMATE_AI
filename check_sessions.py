import sqlite3

connection = sqlite3.connect("database.db")
cursor = connection.cursor()

cursor.execute("""
    SELECT
        s.id,
        s.job_role,
        s.status,
        COUNT(DISTINCT q.id),
        COUNT(DISTINCT r.id),
        COUNT(DISTINCT e.id)
    FROM interview_sessions s

    LEFT JOIN interview_questions q
        ON s.id = q.session_id

    LEFT JOIN candidate_responses r
        ON s.id = r.session_id

    LEFT JOIN response_evaluations e
        ON e.response_id = r.id

    WHERE s.id = 54

    GROUP BY s.id
""")

row = cursor.fetchone()

print("\nSESSION 54")
print("-------------------------")
print("Session ID:", row[0])
print("Job Role:", row[1])
print("Status:", row[2])
print("Questions:", row[3])
print("Responses:", row[4])
print("Evaluations:", row[5])

connection.close()