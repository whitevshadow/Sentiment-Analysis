import subprocess
import sys
import os

BASE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    "01_Knowledge_Based_Approach.py",
    "02_VADER_in_Detail.py",
    "03_TextBlob_in_Detail.py",
    "04_VADER_NaiveBayes_LSTM.py",
    "05_SentenceBERT.py",
    "06_LLM_Sentiment_Analysis.py",
    "07_Case_Study.py",
]

passed = 0
failed = 0

for script in SCRIPTS:
    path = os.path.join(BASE, "Tools", script)
    cwd = os.path.join(BASE, "Tools") if script == "07_Case_Study.py" else BASE
    print(f"\n{'='*60}")
    print(f" Running: {script}")
    print(f"{'='*60}")
    result = subprocess.run([sys.executable, path], cwd=cwd,
                          capture_output=False, text=True)
    if result.returncode == 0:
        print(f"  => PASS")
        passed += 1
    else:
        print(f"  => FAIL (exit code {result.returncode})")
        failed += 1

print(f"\n{'='*60}")
print(f" Done: {passed} passed, {failed} failed")