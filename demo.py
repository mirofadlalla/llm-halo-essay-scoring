#!/usr/bin/env python3
"""
demo.py -- Score a NEW essay on the six ELLIPSE criteria (score, confidence, verbatim evidence, justification).

    python demo.py --file essay.txt                 # command line
    echo "My essay ..." | python demo.py             # from stdin
    python demo.py --text "My essay ..." --json     # machine-readable
    python demo.py --serve 8000                     # tiny web page at http://localhost:8000 (paste text, click Score)
    python demo.py --file essay.txt --backend mock  # offline smoke test, NO scientific meaning

Backend `groq` (default) uses the study model qwen/qwen3.8-27b; GROQ_API_KEY from the environment or Colab Secrets.
Results are cached, so re-scoring the same text costs nothing. Colab:  main(["--serve", "8000"]) or main(["--file", "essay.txt"]).
"""
import argparse
import html
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, os.path.join(HERE, "src"))
import evidence_scorer as E  # noqa: E402


def make_chat(backend):
    if backend == "mock":
        from mock_backend import MockChat
        return MockChat()
    return E.groq_chat(HERE)


def format_report(res):
    if res["status"] != "ok":
        return f"Could not score this essay ({res['status']} after {res['attempts']} attempts)."
    lines = []
    if res["flags"]:
        lines.append("FLAGS: " + ", ".join(res["flags"]) + "  (heuristic warnings; scores are not altered)\n")
    for c in E.CRITERIA:
        r = res["criteria"][c]
        lines.append(f"{c:<12} {r['score']:.1f}   (confidence {r['confidence']:.2f})")
        for q, ok in zip(r["evidence"], r["quote_valid"]):
            lines.append(f"    {'[found]    ' if ok else '[NOT FOUND]'} \"{q}\"")
        lines.append(f"    -> {r['justification']}")
    qc = res["quote_check"]
    if qc["n_quotes"]:
        lines.append(f"\nQuotes found verbatim in the essay: {qc['n_valid']}/{qc['n_quotes']}")
    scores = [res["criteria"][c]["score"] for c in E.CRITERIA]
    lines.append(f"Mean of the six criteria: {sum(scores) / 6:.2f}")
    return "\n".join(lines)


PAGE = """<!doctype html><meta charset=utf-8><title>ELLIPSE essay scorer</title>
<style>body{font:15px/1.5 system-ui;max-width:860px;margin:2rem auto;padding:0 1rem}textarea{width:100%;height:14rem}
pre{background:#f4f4f4;padding:1rem;white-space:pre-wrap}button{padding:.5rem 1.2rem;font-size:1rem}</style>
<h2>ELLIPSE criterion-level essay scorer</h2>
<form method=post><textarea name=essay placeholder="Paste an essay here...">@@ESSAY@@</textarea><p><button>Score</button></p></form>@@RESULT@@"""


def serve(port, chat):
    class H(BaseHTTPRequestHandler):
        def _send(self, essay="", result=""):
            body = (PAGE.replace("@@ESSAY@@", html.escape(essay))
                    .replace("@@RESULT@@", f"<pre>{html.escape(result)}</pre>" if result else "")).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send()

        def do_POST(self):
            from urllib.parse import parse_qs
            data = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8", "replace")
            essay = parse_qs(data).get("essay", [""])[0].strip()
            self._send(essay, format_report(E.score_essay(essay, chat)) if essay else "Please paste an essay.")

        def log_message(self, *a):
            pass
    print(f"Serving on http://localhost:{port}  (Ctrl+C to stop)")
    HTTPServer(("127.0.0.1", port), H).serve_forever()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--text")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--serve", type=int, metavar="PORT")
    ap.add_argument("--backend", choices=["groq", "mock"], default="groq")
    args, _ = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    chat = make_chat(args.backend)
    if args.serve:
        return serve(args.serve, chat)
    if args.file:
        essay = open(args.file, encoding="utf-8").read()
    elif args.text:
        essay = args.text
    elif not sys.stdin.isatty():
        essay = sys.stdin.read()
    else:
        raise SystemExit("Give an essay with --file, --text, stdin or --serve.")
    res = E.score_essay(essay.strip(), chat)
    print(json.dumps(res, indent=1, ensure_ascii=False) if args.json else format_report(res))


if __name__ == "__main__":
    main()
