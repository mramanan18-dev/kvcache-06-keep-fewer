"""EdgeLayer K6 · The kvpress snippet from the post, with a small report to try it on.

    pip install kvpress
    pip install -U fire        # only on Python 3.13+, where kvpress 0.5.5 can't be imported without it
    python kvpress_snippet.py

Pass your own text with:  python kvpress_snippet.py report.txt "Question 1" "Question 2"
This checks answer quality only. For real memory savings, use the original KVzip repo.
"""
import sys
from transformers import pipeline
from kvpress import KVzipPress

if len(sys.argv) > 2:
    report, questions = open(sys.argv[1], encoding="utf-8").read(), sys.argv[2:]
else:
    filler = "The team reviewed the plans and agreed on the next steps. No major problems were reported. " * 6
    parts = [f"Section {i + 1}. {filler}" for i in range(30)]
    parts[7] += "The Pune warehouse opened on 14 March."
    parts[21] += "The new delivery contract was signed with Falcon Logistics."
    report = "\n\n".join(parts)
    questions = ["On what date did the Pune warehouse open?", "Which company was the new delivery contract signed with?"]

pipe = pipeline("kv-press-text-generation", model="Qwen/Qwen3-0.6B",
                device_map="auto", dtype="auto")

questions = ["\n" + q for q in questions]
full = pipe(report, questions=questions)["answers"]
press = KVzipPress(compression_ratio=0.7)      # drop 70%, keep 30%
kvzip = pipe(report, questions=questions, press=press)["answers"]

for q, a, b in zip(questions, full, kvzip):
    print(f"\n{q.strip()}\n  full cache : {a}\n  KVzip, 30% : {b}")
