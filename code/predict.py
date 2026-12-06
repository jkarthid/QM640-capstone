# -*- coding: utf-8 -*-
"""
Early-warning scoring tool (deployment component).

Scores a start-of-term student list (UCI column format, no grades needed) with
the trained model in models/early_warning.joblib and writes:
    <out>.csv   one row per student: risk probability, tier, predicted grade, flags
    <out>.html  a sortable dashboard for teachers and counsellors

Usage (from the repository root):
    python code/predict.py data/sample_new_students.csv results/risk_report
"""
import argparse
import html
import os
import sys
from datetime import date

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import build_features, risk_reasons  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def score(students: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    X = build_features(students)
    prob = bundle["classifier"].predict_proba(X)[:, 1]
    grade = bundle["regressor"].predict(X).clip(0, 20)
    hi, med = bundle["tiers"]["high"], bundle["tiers"]["medium"]
    out = pd.DataFrame({
        "student_ref": students.get("student_ref", pd.Series(range(1, len(students) + 1))).values,
        "school": students["school"].values,
        "course": students["course"].values,
        "risk_probability": prob.round(3),
        "risk_tier": pd.cut(prob, [-0.01, med, hi, 1.0], labels=["Low", "Medium", "High"]).astype(str),
        "predicted_final_grade": grade.round(1),
        "flags": students.apply(risk_reasons, axis=1).values,
    })
    return out.sort_values("risk_probability", ascending=False).reset_index(drop=True)


def write_dashboard(report: pd.DataFrame, path: str, model_name: str, auc: float) -> None:
    counts = report["risk_tier"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
    colours = {"High": "#B5473A", "Medium": "#D08A2E", "Low": "#4E8A5B"}
    rows = "\n".join(
        f"<tr><td>{r.student_ref}</td><td>{html.escape(str(r.school))}</td>"
        f"<td>{html.escape(str(r.course))}</td>"
        f"<td><span class='tag' style='background:{colours[r.risk_tier]}'>{r.risk_tier}</span></td>"
        f"<td>{r.risk_probability:.2f}</td><td>{r.predicted_final_grade:.1f}</td>"
        f"<td>{html.escape(r.flags)}</td></tr>" for r in report.itertuples())
    cards = "".join(f"<div class='card' style='border-color:{colours[t]}'><b>{counts[t]}</b>"
                    f"<span>{t} risk</span></div>" for t in counts.index)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student Early-Warning Report</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:24px;color:#222;background:#fff}}
h1{{font-size:22px;margin:0 0 4px}} p.sub{{color:#555;margin:0 0 16px}}
.cards{{display:flex;gap:12px;margin-bottom:16px;flex-wrap:wrap}}
.card{{border-left:6px solid;padding:8px 16px;background:#f6f6f6;min-width:120px}}
.card b{{display:block;font-size:24px}} table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{border-bottom:1px solid #ddd;padding:6px 8px;text-align:left;vertical-align:top}}
th{{background:#eef3f8;cursor:pointer}} .tag{{color:#fff;padding:2px 8px;border-radius:10px}}
</style></head><body>
<h1>Student Early-Warning Report</h1>
<p class="sub">Generated {date.today():%B %d, %Y} &middot; model: {html.escape(model_name)}
(test AUC {auc:.2f}) &middot; risk = probability of a final grade below 10/20.
Scores support, and do not replace, teacher judgement.</p>
<div class="cards">{cards}</div>
<table id="t"><thead><tr><th>Ref</th><th>School</th><th>Course</th><th>Tier</th>
<th>Risk probability</th><th>Predicted grade</th><th>Flags for review</th></tr></thead>
<tbody>{rows}</tbody></table>
<script>
document.querySelectorAll('th').forEach((th,i)=>th.onclick=()=>{{
 const b=document.querySelector('#t tbody'),r=[...b.rows],asc=th.dataset.asc!=='1';
 r.sort((x,y)=>{{const a=x.cells[i].innerText,c=y.cells[i].innerText,n=parseFloat(a)-parseFloat(c);
 return (isNaN(n)?a.localeCompare(c):n)*(asc?1:-1)}});th.dataset.asc=asc?'1':'0';r.forEach(x=>b.appendChild(x))}});
</script></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_csv")
    ap.add_argument("output_prefix")
    ap.add_argument("--model", default=os.path.join(BASE, "models", "early_warning.joblib"))
    a = ap.parse_args()
    bundle = joblib.load(a.model)
    students = pd.read_csv(a.input_csv)
    report = score(students, bundle)
    os.makedirs(os.path.dirname(os.path.abspath(a.output_prefix)), exist_ok=True)
    report.to_csv(a.output_prefix + ".csv", index=False)
    write_dashboard(report, a.output_prefix + ".html", bundle["classifier_name"], bundle["test_auc"])
    print(report["risk_tier"].value_counts().to_string())
    print(f"Wrote {a.output_prefix}.csv and {a.output_prefix}.html")


if __name__ == "__main__":
    main()
