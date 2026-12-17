"""
Student ETL pipeline (Python version of the n8n workflow)

Extract : read student_enrollment_raw.csv
Transform: clean each row with OpenAI, then re-validate in Python,
           drop blank/invalid emails and duplicate emails
Filter  : keep only Fee_Paid = Yes
Load    : write students_clean.csv
"""
import csv
import json
import os
import re
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI

# ---------------- settings ----------------
INPUT_FILE = "student_enrollment_raw.csv"
OUTPUT_FILE = "students_clean.csv"
MODEL = "gpt-4o-mini"
COLUMNS = ["Student_ID", "Name", "Email", "Phone", "Course",
           "Fee_Paid", "City", "Enrolled_Date"]

PROMPT = """You are a data-cleaning tool. Clean this one student enrollment row and return ONLY a JSON object.

Raw row:
__ROW__

Rules:
1. Name: Title Case. The first letter of every word is capital and the rest are lowercase. A single-letter initial at the end is capital too. Examples: "vishnu prasad p" -> "Vishnu Prasad P", "PRIYA S" -> "Priya S".
2. Email: lowercase, no spaces. If the email is incomplete or invalid (no @, nothing before the @, nothing after the @, or a domain with no dot such as "name@gmail"), set it to "" (blank). Do NOT guess or repair it.
3. Phone: keep digits only. If it has exactly 10 digits keep it. If it has fewer or more than 10 digits, or it is empty, set it to "" (blank).
4. Course: only one of "Python", "Machine Learning", "Data Science". Map python/PYTHON to "Python", ml/ML/machine learning to "Machine Learning", data science to "Data Science".
5. Fee_Paid: "Yes" if the value is yes in any capitalisation, otherwise "No".
6. City: Title Case. If it is empty, set it to "NA".
7. Student_ID and Enrolled_Date: keep exactly as given, trimmed.

Return exactly these keys: Student_ID, Name, Email, Phone, Course, Fee_Paid, City, Enrolled_Date.
Return ONLY raw JSON. No explanation. No markdown. No code fences."""

COURSE_MAP = {
    "python": "Python",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "data science": "Data Science",
}
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# ---------------- helpers ----------------
def title_case(text):
    return " ".join(w[0].upper() + w[1:] for w in str(text or "").lower().split())


# ---------------- 1. EXTRACT ----------------
def extract(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ---------------- 2. TRANSFORM ----------------
def llm_clean(client, row):
    """Ask OpenAI to clean one row. Retries up to 3 times."""
    clean_row = {k: str(v or "").strip() for k, v in row.items()}
    prompt = PROMPT.replace("__ROW__", json.dumps(clean_row, ensure_ascii=False))
    last_error = None
    for attempt in range(1, 4):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}],
            )
            return json.loads(resp.choices[0].message.content)
        except Exception as e:  # network error, bad JSON, rate limit...
            last_error = e
            time.sleep(2 * attempt)
    raise RuntimeError(f"LLM failed for {row.get('Student_ID')}: {last_error}")


def finalize(r):
    """Re-check every rule in Python. Returns a clean dict, or None if email is bad."""
    email = str(r.get("Email", "")).strip().lower()
    if not EMAIL_RE.match(email):
        return None
    phone = re.sub(r"\D", "", str(r.get("Phone", "")))
    course = str(r.get("Course", "")).strip().lower()
    city = str(r.get("City", "")).strip()
    return {
        "Student_ID": str(r.get("Student_ID", "")).strip(),
        "Name": title_case(r.get("Name")),
        "Email": email,
        "Phone": phone if len(phone) == 10 else "",
        "Course": COURSE_MAP.get(course, title_case(course)),
        "Fee_Paid": "Yes" if str(r.get("Fee_Paid", "")).strip().lower() == "yes" else "No",
        "City": title_case(city) if city and city.upper() != "NA" else "NA",
        "Enrolled_Date": str(r.get("Enrolled_Date", "")).strip(),
    }


def transform(client, rows):
    cleaned, seen = [], set()
    blank_email = duplicates = 0
    for i, row in enumerate(rows, start=1):
        print(f"  cleaning row {i}/{len(rows)} ...", end="\r")
        final = finalize(llm_clean(client, row))
        if final is None:
            blank_email += 1          # blank / invalid email -> drop
            continue
        if final["Email"] in seen:
            duplicates += 1           # duplicate email -> drop
            continue
        seen.add(final["Email"])
        cleaned.append(final)
    print()
    return cleaned, blank_email, duplicates


# ---------------- 3. FILTER ----------------
def keep_paid(rows):
    return [r for r in rows if r["Fee_Paid"] == "Yes"]


# ---------------- 4. LOAD ----------------
def load(rows, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


# ---------------- run ----------------
def main():
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not found. Check your .env file.")
    if not os.path.exists(INPUT_FILE):
        sys.exit(f"Input file not found: {INPUT_FILE}")

    client = OpenAI()  # reads OPENAI_API_KEY from the environment

    print("EXTRACT ...")
    raw_rows = extract(INPUT_FILE)

    print("TRANSFORM (OpenAI) ...")
    cleaned, blank_email, duplicates = transform(client, raw_rows)

    print("FILTER ...")
    final_rows = keep_paid(cleaned)

    print("LOAD ...")
    load(final_rows, OUTPUT_FILE)

    print("\n========== SUMMARY ==========")
    print(f"Rows in                          : {len(raw_rows)}")
    print(f"Dropped (blank/invalid email)    : {blank_email}")
    print(f"Dropped (duplicate email)        : {duplicates}")
    print(f"After cleaning                   : {len(cleaned)}")
    print(f"Filtered out (Fee_Paid != Yes)   : {len(cleaned) - len(final_rows)}")
    print(f"Rows out                         : {len(final_rows)}")
    print(f"Saved to                         : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()