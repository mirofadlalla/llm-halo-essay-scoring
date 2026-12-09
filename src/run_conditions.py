#!/usr/bin/env python3
"""
run_conditions.py -- Run (or just collect) conditions A, B, R, C on the FROZEN test sample.

  A  one call, six criteria, fixed order, temperature 0        (first 300 essays)
  B  one call, criteria in a seeded random order per essay      (first 100)
  R  repeat of A at temperature 0.7 (noise / test-retest)       (first 100)
  C  six separate calls, one per criterion, temperature 0       (first  80)

Pre-registered protocol (PREREGISTRATION.md): process in the frozen order A -> B,R -> C.
When the daily quota is hit the script stops cleanly; resume the next day with the SAME
command: finished calls are read from ./cache and cost nothing.
Failed parses are retried up to 2 times (same prompt); persistent failures are counted.

Examples (from the repo root, or from src/):
  python src/run_conditions.py --status                    # progress, NO API calls
  python src/run_conditions.py --conditions A --limit 3    # smoke test on 3 essays
  python src/run_conditions.py                             # A, B, R, C in order
  python src/run_conditions.py --collect                   # write results/scores_*.csv from cache only
Colab:   main(["--conditions", "A", "--limit", "3"])        (key from env GROQ_API_KEY or Colab Secrets)
"""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import deque

import numpy as np
import pandas as pd

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # notebook cell
    HERE = os.getcwd()
sys.path.insert(0, HERE)
import prompts as P  # noqa: E402

ROOT = os.path.dirname(HERE) if os.path.basename(HERE) == "src" else HERE
MODEL = "qwen/qwen3.8-27b"
SEED_B = 2026                                   # seeds the per-essay criteria order in B
TEMP = {"A": 0, "B": 0, "C": 0, "R": 0.7}
MAX_TOKENS = 200                                # identical for all conditions
MAX_ATTEMPTS = 3                                # first try + 2 retries (pre-registered)
CRITERIA = P.CRITERIA


class QuotaExhausted(Exception):
    pass


class Throttle:
    """Keep tokens-per-minute under the provider limit (free tier: 8K TPM)."""

    def __init__(self, tpm):
        self.tpm, self.log = tpm, deque()

    def wait(self, est):
        while True:
            now = time.time()
            while self.log and now - self.log[0][0] > 60:
                self.log.popleft()
            if not self.log or sum(t for _, t in self.log) + est <= self.tpm:
                return
            time.sleep(max(60 - (now - self.log[0][0]) + 0.5, 0.5))

    def add(self, tokens):
        self.log.append((time.time(), tokens))


def get_client():
    from groq import Groq

    if not os.environ.get("GROQ_API_KEY"):
        try:  # Colab Secrets
            from google.colab import userdata
            os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
        except Exception:
            raise SystemExit("Set GROQ_API_KEY (env var or Colab Secrets).")
    return Groq()


def cache_path(root, messages, kw, attempt):
    key = json.dumps([MODEL, messages, kw, attempt], sort_keys=True)
    return os.path.join(root, "cache", hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")


def cached_or_call(root, client, throttle, messages, kw, attempt):
    """Return the cached reply, or call the API (client=None -> cache only, returns None if missing)."""
    path = cache_path(root, messages, kw, attempt)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    if client is None:
        return None
    import groq

    est = sum(len(m["content"]) for m in messages) / 3.8 + 40
    for retry in range(8):
        throttle.wait(est)
        try:
            raw = client.chat.completions.with_raw_response.create(
                model=MODEL, messages=messages, **kw)
            resp = raw.parse()
            tokens = resp.usage.total_tokens if resp.usage else int(est)
            throttle.add(tokens)
            rec = {"model": MODEL, "content": resp.choices[0].message.content, "usage": tokens,
                   "remaining_requests": raw.headers.get("x-ratelimit-remaining-requests"),
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump(rec, f)
            return rec
        except groq.RateLimitError as e:
            headers = getattr(getattr(e, "response", None), "headers", {}) or {}
            msg = str(e)
            if any(k in msg for k in ("TPD", "RPD", "per day")):      # daily limit: stop, resume later
                raise QuotaExhausted(msg[:300])
            wait = max(5 * (retry + 1), float(headers.get("retry-after", 0)) + 1)
            if wait > 900:
                raise QuotaExhausted(f"retry-after {wait:.0f}s -> quota reached. {msg[:200]}")
            print(f"  429 ({msg[:150]}) -> sleeping {wait:.0f}s")
            time.sleep(wait)
        except (groq.APIConnectionError, groq.InternalServerError) as e:
            print(f"  transient error ({type(e).__name__}); retrying")
            time.sleep(5 * (retry + 1))
    raise RuntimeError("Too many retries for one call.")


def jobs_for(cond, idx, essay):
    """[(label, messages, expected_keys)] for one essay in one condition."""
    if cond in ("A", "R"):
        return [(None, P.joint_messages(essay, CRITERIA), CRITERIA)]
    if cond == "B":
        order = [str(c) for c in np.random.RandomState(SEED_B + idx).permutation(CRITERIA)]
        return [(None, P.joint_messages(essay, order), order)]
    return [(c, P.single_messages(essay, c), [c]) for c in CRITERIA]   # C


def get_scores(root, client, throttle, cond, idx, essay):
    """Scores for one essay/condition with the pre-registered retry rule.
    status: ok | parse_fail | missing (missing = not in cache and no API allowed)."""
    kw = dict(temperature=TEMP[cond], max_completion_tokens=MAX_TOKENS)
    scores, tokens, attempts, times, status, order_used = {}, 0, 0, [], "ok", None
    for label, msgs, keys in jobs_for(cond, idx, essay):
        if cond == "B":
            order_used = "|".join(keys)
        got = None
        for attempt in range(MAX_ATTEMPTS):
            rec = cached_or_call(root, client, throttle, msgs, kw, attempt)
            if rec is None:
                status = "missing"
                break
            tokens += rec.get("usage") or 0
            times.append(rec.get("time"))
            attempts = max(attempts, attempt + 1)
            got = P.parse(rec["content"], keys)
            if got:
                break
        if status == "missing":
            break
        if got is None:
            status = "parse_fail"
            break
        scores.update(got)
    return {"status": status, "scores": scores, "tokens": tokens, "attempts": attempts,
            "times": [t for t in times if t], "order_used": order_used}


def load_inputs(root, data_dir):
    with open(os.path.join(root, "data", "test_sample_ids.json")) as f:
        sample = json.load(f)
    p = os.path.join(data_dir, "ELLIPSE_Final_github_test.csv")
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found. Run make_sample.py first (it extracts the test csv).")
    df = pd.read_csv(p, usecols=["text_id_kaggle", "full_text"])
    essays = dict(zip(df["text_id_kaggle"].astype(str), df["full_text"]))
    return sample["order"], sample["subsets_are_prefixes_of_order"], essays


def collect(root, cond, order, n, essays, write=True):
    """Build the tidy table for one condition from the cache only (no API calls)."""
    rows = []
    for idx, tid in enumerate(order[:n]):
        r = get_scores(root, None, None, cond, idx, essays[tid])
        row = {"text_id_kaggle": tid, "idx": idx, "cond": cond, "status": r["status"],
               "attempts": r["attempts"], "tokens": r["tokens"], "criteria_order": r["order_used"],
               "last_call_time": max(r["times"]) if r["times"] else None}
        row.update({c: r["scores"].get(c, np.nan) for c in CRITERIA})
        rows.append(row)
    df = pd.DataFrame(rows)
    if write:
        os.makedirs(os.path.join(root, "results"), exist_ok=True)
        df.to_csv(os.path.join(root, "results", f"scores_{cond}.csv"), index=False)
    return df


def print_status(df, cond, target):
    vc = df["status"].value_counts()
    done = df[df["status"] != "missing"]
    print(f"[{cond}] target {target:>3} | ok {vc.get('ok', 0):>3} | parse_fail {vc.get('parse_fail', 0)} "
          f"| missing {vc.get('missing', 0):>3} | tokens {int(done['tokens'].sum()):>7}"
          + (f" (~{done['tokens'].mean():.0f}/essay)" if len(done) else "")
          + (f" | last call {done['last_call_time'].max()}" if len(done) else ""))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["A", "B", "R", "C"], choices=["A", "B", "R", "C"])
    ap.add_argument("--limit", type=int, help="only the first N essays of each condition (smoke test)")
    ap.add_argument("--status", action="store_true", help="show progress from the cache, no API calls")
    ap.add_argument("--collect", action="store_true", help="write results/scores_<cond>.csv from the cache")
    ap.add_argument("--data-dir", default="/content/ELLIPSE-Corpus")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--tpm", type=int, default=7000, help="tokens/minute budget (free tier 8K)")
    args, _ = ap.parse_known_args(sys.argv[1:] if argv is None else argv)

    order, subsets, essays = load_inputs(args.root, args.data_dir)
    size = lambda c: min(subsets[c], args.limit or 10**9)  # noqa: E731

    if not (args.status or args.collect):
        client, throttle = get_client(), Throttle(args.tpm)
        import groq
        try:
            for cond in args.conditions:
                for idx, tid in enumerate(order[:size(cond)]):
                    r = get_scores(args.root, client, throttle, cond, idx, essays[tid])
                    if (idx + 1) % 25 == 0 or idx + 1 == size(cond):
                        print(f"[{cond}] {idx + 1}/{size(cond)} essays processed")
                    if r["status"] == "parse_fail":
                        print(f"  parse failure after {MAX_ATTEMPTS} attempts: essay {tid} ({cond})")
        except QuotaExhausted as e:
            print(f"\nSTOPPED: {e}\nResume tomorrow with the SAME command (the cache keeps all progress).")
        except (groq.NotFoundError, groq.PermissionDeniedError) as e:
            print(f"\nSTOPPED: model not available -> {e}\n"
                  f"Record this as a deviation (PREREGISTRATION.md section 9) before switching models.")

    print("\n=== STATUS (from cache) ===")
    for cond in args.conditions:
        df = collect(args.root, cond, order, size(cond), essays, write=not args.status)
        print_status(df, cond, size(cond))


if __name__ == "__main__":
    main()
