# Layer 1: The Database (database.py)
# Using SQLite for persistent, relational storage of the LLM inferences.
    
import sqlite3

def init_db():
    """Provisions the local SQLite database schema."""
    conn = sqlite3.connect("feedback.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            review TEXT,
            label TEXT,
            score INTEGER,
            theme TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_review(review: str, label: str, score: int, theme: str):
    conn = sqlite3.connect("feedback.db")
    cursor = conn.cursor()
    # Parameterized query to prevent SQL Injection
    cursor.execute(
        "INSERT INTO reviews (review, label, score, theme) VALUES (?, ?, ?, ?)",
        (review, label, score, theme)
    )
    conn.commit()
    conn.close()