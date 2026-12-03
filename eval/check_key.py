"""
Which Groq key does the APP really use? (never prints the key itself)

    python check_key.py

Compares: a key already set in the terminal, the key inside .env files, and the key the app
ends up with, then makes one tiny chat call exactly like the app does.
"""
import os
import re
from pathlib import Path

before = os.environ.get("GROQ_API_KEY")          # set in the terminal BEFORE any .env is loaded


def fp(k):
    return "none" if not k else f"len={len(k)}, starts {k[:4]!r}, ends {k[-4:]!r}"


print("1) key already set in this terminal :", fp(before))

print("\n2) every .env file in the project (the app reads the FIRST one found searching upward from src/):")
root = Path(".").resolve()
found = [p for p in root.rglob(".env*") if "venv" not in p.parts and p.is_file()]
for p in found:
    m = re.search(r"^\s*GROQ_API_KEY\s*=\s*(.*)$", p.read_text(encoding="utf-8", errors="ignore"), re.M)
    print("   ", p.relative_to(root), "->", fp(m.group(1).strip().strip('"').strip("'")) if m else "no GROQ_API_KEY line")
d = (root / "src")
first = next((q / ".env" for q in [d, *d.parents] if (q / ".env").exists()), None)
print("   first one the app would use       :", first)

import backend.src.config as config                     # loads .env the same way the app does   # noqa: E402

after = os.environ.get("GROQ_API_KEY")
print("\n3) key the app ends up using         :", fp(after))
env_key = None
if first:
    m = re.search(r"^\s*GROQ_API_KEY\s*=\s*(.*)$", first.read_text(encoding="utf-8", errors="ignore"), re.M)
    env_key = m.group(1).strip().strip('"').strip("'") if m else None
if before and env_key and before != env_key:
    print("   !! the terminal's own key differs from the .env key, and the terminal's WINS.")
    print("      Fix: Remove-Item Env:GROQ_API_KEY   (then run this script again)")

print("\n4) one tiny chat call with model", config.GROQ_MODEL)
from groq import Groq                            # noqa: E402

try:
    r = Groq(api_key=after).chat.completions.create(
        model=config.GROQ_MODEL, messages=[{"role": "user", "content": "Reply with the single word: ok"}]
    )
    print("   SUCCESS:", (r.choices[0].message.content or "").strip()[:40])
except Exception as e:
    print("   FAILED :", type(e).__name__, str(e)[:160])