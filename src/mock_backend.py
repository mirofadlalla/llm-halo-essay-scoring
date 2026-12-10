"""
mock_backend.py -- Offline stand-in for the model, used ONLY for tests and for trying the demo
without an API key (`demo.py --backend mock`). Its scores are a crude length/diversity heuristic and
carry NO scientific meaning; it exists to exercise parsing, quote validation and the interfaces.
"""
import json
import re


class MockChat:
    def __init__(self, fabricate=False, broken=False):
        self.fabricate, self.broken = fabricate, broken     # fabricate: add a quote not in the essay

    def __call__(self, msgs, attempt=0):
        if self.broken:
            return "I cannot answer in JSON."
        essay = re.search(r"<essay>\n(.*)\n</essay>", msgs[-1]["content"], flags=re.S).group(1)
        words = re.findall(r"[A-Za-z']+", essay)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", essay) if len(s.split()) >= 5]
        div = len(set(w.lower() for w in words)) / max(len(words), 1)
        base = min(5.0, max(1.0, 1.0 + len(words) / 150 + 2 * div))
        out = {}
        for i, c in enumerate(["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]):
            quote = " ".join(sents[i % len(sents)].split()[:18]) if sents else essay[:80]
            ev = [quote] + (["This sentence is not in the essay at all."] if self.fabricate and i == 0 else [])
            out[c] = {"evidence": ev, "justification": f"Mock justification for {c}.",
                      "score": round(min(5.0, max(1.0, base - 0.25 * (i % 3))) * 2) / 2, "confidence": 0.5}
        return json.dumps(out)
