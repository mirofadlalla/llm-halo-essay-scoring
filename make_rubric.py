#!/usr/bin/env python3
"""
make_rubric.py -- Encode the official ELLIPSE scoring rubric as machine-readable JSON.

Reads rubric/ELL_Rubrics.docx (the rubric file shipped in the ELLIPSE corpus repository,
Crossley et al., 2023) and writes rubric/rubric.json. Text is copied from the document;
only whitespace is normalised (e.g. "capitalizatio n" -> "capitalization" is NOT guessed:
a small, explicit repair table below fixes the line-break artefacts of the .docx).

    python make_rubric.py
"""
import json
import os
import re

import docx  # python-docx

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "rubric", "ELL_Rubrics.docx")
OUT = os.path.join(HERE, "rubric", "rubric.json")

CRITERIA = ["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]
# line-break artefacts in the source .docx (verified by eye against the document)
REPAIRS = {"capitalizatio n": "capitalization", "inappropri ately": "inappropriately",
           "utilizatio n": "utilization"}


def clean(t):
    t = re.sub(r"\s+", " ", t).strip()
    for bad, good in REPAIRS.items():
        t = t.replace(bad, good)
    return t


def main():
    d = docx.Document(SRC)
    table = d.tables[0]
    rows = [[clean(c.text) for c in r.cells] for r in table.rows]
    header = rows[1]                      # | '' | Overall | Cohesion | Syntax | ...
    col = {name: header.index(name) for name in CRITERIA}
    levels = {}
    for r in rows[2:]:
        lvl = int(r[0])
        levels[lvl] = r
    rubric = {
        "source": "ELLIPSE corpus rubric (ELL_Rubrics.docx), Crossley et al. (2023); "
                  "https://github.com/scrosseye/ELLIPSE-Corpus",
        "scale": {"min": 1.0, "max": 5.0, "step": 0.5,
                  "note": "Descriptors are given for the integer levels 1-5; a half point (e.g. 3.5) "
                          "means the essay falls between two adjacent descriptors."},
        "criteria": {},
        "key_terms": {},
    }
    for name in CRITERIA:
        rubric["criteria"][name] = {
            "levels": {str(l): levels[l][col[name]] for l in (5, 4, 3, 2, 1)}}
    # key terms block (paragraphs after the table)
    for p in d.paragraphs:
        t = clean(p.text)
        m = re.match(r"^(Phrase|Grammar|Syntax|Cohesive device|Chunks|Lexical bundles|Idioms)\s*:\s*(.+)$", t)
        if m:
            rubric["key_terms"][m.group(1)] = m.group(2)
        elif t.startswith("Chunks:") or "Collocations" in t:
            pass
    # the source puts "Lexical bundles" and "Collocations" in one paragraph
    for p in d.paragraphs:
        t = clean(p.text)
        m = re.search(r"Collocations\s*:\s*(.+)$", t)
        if m:
            rubric["key_terms"]["Collocations"] = m.group(1)
            rubric["key_terms"]["Lexical bundles"] = re.sub(r"\s*Collocations.*$", "", rubric["key_terms"].get("Lexical bundles", ""))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rubric, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"Wrote {OUT}: {len(rubric['criteria'])} criteria x 5 levels, {len(rubric['key_terms'])} key terms")


if __name__ == "__main__":
    main()
