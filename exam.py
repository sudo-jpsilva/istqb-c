"""
exam.py — ISTQB Foundation Level mock exam, terminal mode.
Usage: python exam.py
"""

import chromadb
from chromadb.utils import embedding_functions
import ollama
import random
import sys

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "istqb_syllabus"
MODEL = "llama3.2:3b"

# ISTQB Foundation Level topic areas used to vary retrieval
TOPICS = [
    "fundamentals of testing and testing principles",
    "test levels unit integration system acceptance",
    "black box techniques equivalence partitioning boundary value analysis",
    "white box techniques statement branch coverage",
    "experience based testing exploratory session based",
    "static testing reviews inspections walkthroughs",
    "test management planning estimation scheduling",
    "defect management bug report lifecycle states",
    "test monitoring progress reporting metrics",
    "risk based testing product project risk",
    "test tools categories automation benefits",
    "tester mindset independence psychology of testing",
    "software development lifecycle models",
    "test objectives exit criteria test basis",
    "regression testing confirmation testing",
]

PROMPT = """You are an ISTQB Foundation Level exam question writer.
Using ONLY the syllabus excerpt below, write ONE multiple-choice question.

Syllabus excerpt:
{context}

Rules:
- The question must be answerable from the excerpt above
- Four options: A, B, C, D — only ONE is correct
- Keep each option to one sentence
- Do not include explanations or extra text
- You MUST end with the CORRECT line

Here is an example of the required format:
QUESTION: What is the main purpose of testing?
A) To prove the software has no defects
B) To find defects and reduce risk
C) To make the software run faster
D) To write better code
CORRECT: B

Now write your question in EXACTLY the same format:
QUESTION: <question>
A) <option>
B) <option>
C) <option>
D) <option>
CORRECT: <single letter A, B, C or D>"""


def parse(raw):
    q, opts, correct = None, {}, None
    for line in raw.strip().splitlines():
        line = line.strip()
        if line.upper().startswith("QUESTION:"):
            q = line.split(":", 1)[1].strip()
        elif line.upper().startswith("CORRECT:"):
            val = line.split(":", 1)[1].strip().upper()
            correct = val[0] if val else None
        elif len(line) >= 2 and line[0] in "ABCD" and line[1] == ")":
            opts[line[0]] = line[2:].strip()
    if q and len(opts) == 4 and correct in ("A", "B", "C", "D"):
        return {"question": q, "options": opts, "correct": correct}
    return None


def generate_question(collection, used_topics):
    remaining = [t for t in TOPICS if t not in used_topics]
    if not remaining:
        used_topics.clear()
        remaining = TOPICS[:]

    topic = random.choice(remaining)
    used_topics.add(topic)

    results = collection.query(query_texts=[topic], n_results=3)
    context = "\n\n---\n\n".join(results["documents"][0])

    resp = ollama.generate(
        model=MODEL,
        prompt=PROMPT.format(context=context),
        options={"temperature": 0.7},
    )
    return parse(resp["response"])


def print_separator(char="=", width=62):
    print(char * width)


def run(n):
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = embedding_functions.DefaultEmbeddingFunction()
    collection = client.get_collection(name=COLLECTION_NAME, embedding_function=ef)

    score = 0
    asked = 0
    used_topics = set()
    letters = ["A", "B", "C", "D"]

    print_separator()
    print("  ISTQB Foundation Level — Mock Exam")
    print_separator()
    print(f"  {n} questions  |  pass mark: 65%  |  press 1-4 to answer")

    for i in range(1, n + 1):
        sys.stdout.write(f"\n  Generating question {i}/{n}... ")
        sys.stdout.flush()

        q = None
        for _ in range(3):
            q = generate_question(collection, used_topics)
            if q:
                break

        if not q:
            print("(failed to generate, skipping)")
            continue

        asked += 1
        print()
        print_separator("-")
        print(f"  Question {asked}/{n}")
        print_separator("-")
        print(f"\n  {q['question']}\n")
        for j, key in enumerate(letters, 1):
            print(f"    {j}.  {key}) {q['options'][key]}")
        print()

        while True:
            ans = input("  Your answer (1-4): ").strip()
            if ans in ("1", "2", "3", "4"):
                break
            print("  Enter 1, 2, 3 or 4.")

        chosen = letters[int(ans) - 1]
        correct = q["correct"]

        if chosen == correct:
            score += 1
            print("  [CORRECT]")
        else:
            cn = letters.index(correct) + 1
            print(f"  [WRONG]  Correct: {cn}. {correct}) {q['options'][correct]}")

    if asked == 0:
        print("\nNo questions were generated. Check that ingest.py ran successfully.")
        return

    pct = round(score / asked * 100)
    print()
    print_separator()
    print(f"  Score: {score}/{asked}  ({pct}%)")
    if pct >= 65:
        print("  Result: PASS")
    else:
        need = round(asked * 0.65) + 1 - score
        print(f"  Result: FAIL  (need {need} more correct answer(s) to reach 65%)")
    print_separator()


def main():
    print("\n  ISTQB RAG Companion — Mock Exam")
    print("  " + "-" * 40)

    while True:
        try:
            n = int(input("\n  How many questions? (1-40): "))
            if 1 <= n <= 40:
                break
            print("  Enter a number between 1 and 40.")
        except ValueError:
            print("  Enter a valid number.")

    run(n)


if __name__ == "__main__":
    main()
