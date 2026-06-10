from dataclasses import dataclass
from html import escape

from file_reader import format_rubric, load_report_text, load_rubric
from llm import load_llm
from config import OUTPUT_PATH, RUBRIC_PATH, SUBMISSION_PATH

import os
import re
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet

print("Starting evaluation...")


@dataclass
class EvaluationResult:
    text: str
    pdf_path: str


def _clamp_mark(value, max_marks):
    return max(0, min(int(value), int(max_marks)))


def _parse_awarded_marks(text, max_marks):
    patterns = [
        r"Marks Awarded\s*:\s*(\d+)\s*/\s*(\d+)",
        r"Marks Awarded\s*:\s*(\d+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)

        if match:
            return _clamp_mark(match.group(1), max_marks)

    return 0


def _select_relevant_sections(criteria, docs, limit=3, max_chars_per_section=1200):
    query_words = set(
        re.findall(
            r"[a-zA-Z]{4,}",
            f"{criteria['criterion']} {criteria['description']}".lower(),
        )
    )

    scored_sections = []

    for position, doc in enumerate(docs):
        text = " ".join(doc.page_content.split())
        if not text:
            continue

        text_words = set(re.findall(r"[a-zA-Z]{4,}", text.lower()))
        score = len(query_words & text_words)

        page = doc.metadata.get("page")
        page_label = f"Page {page + 1}" if isinstance(page, int) else "Page unknown"
        scored_sections.append(
            (score, position, f"[{page_label}] {text[:max_chars_per_section]}")
        )

    if not scored_sections:
        return "No readable text was extracted from the report."

    top_sections = sorted(
        scored_sections,
        key=lambda item: (item[0], -item[1]),
        reverse=True,
    )[:limit]

    # Keep the selected excerpts in report order so the examiner sees a sane flow.
    top_sections = sorted(top_sections, key=lambda item: item[1])
    return "\n\n".join(section for _, _, section in top_sections)


def _normalize_feedback(text, criteria, awarded):
    criterion = criteria["criterion"]
    max_marks = criteria["max_marks"]

    evidence_match = re.search(
        r"Evidence\s*:\s*(.*?)(?:\n\s*Justification\s*:|\Z)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    justification_match = re.search(
        r"Justification\s*:\s*(.*)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    evidence = evidence_match.group(1).strip() if evidence_match else ""
    justification = justification_match.group(1).strip() if justification_match else ""

    if not evidence:
        evidence = "No specific supporting evidence was identified in the selected report excerpts."

    if not justification:
        justification = "The mark is based on the uploaded rubric description and the available report evidence."

    return "\n".join(
        [
            f"Criterion: {criterion}",
            f"Maximum Marks: {max_marks}",
            f"Marks Awarded: {awarded}/{max_marks}",
            f"Evidence: {evidence}",
            f"Justification: {justification}",
        ]
    )


def calculate_total(criteria_results):
    return sum(item["awarded"] for item in criteria_results)


def _build_summary(criteria_results):
    strengths = []
    weaknesses = []
    suggestions = []

    for item in criteria_results:
        ratio = item["awarded"] / item["max_marks"]

        if ratio >= 0.7:
            strengths.append(item["criterion"])
        elif ratio < 0.5:
            weaknesses.append(item["criterion"])

        if ratio < 0.7:
            suggestions.append(
                f"Improve {item['criterion']} according to the uploaded rubric description."
            )

    if not strengths:
        strengths.append("No rubric criterion was strongly demonstrated.")

    if not weaknesses:
        weaknesses.append("No major weakness was detected from the awarded marks.")

    if not suggestions:
        suggestions.append("Maintain the current quality across all rubric criteria.")

    return "\n".join(
        [
            "Strengths",
            ", ".join(strengths),
            "",
            "Weaknesses",
            ", ".join(weaknesses),
            "",
            "Suggestions",
            "\n".join(f"- {suggestion}" for suggestion in suggestions),
        ]
    )


def save_pdf(text, filename):

    styles = getSampleStyleSheet()

    story = []

    for line in text.split("\n"):
        story.append(
            Paragraph(escape(line), styles["Normal"])
        )
        story.append(Spacer(1, 5))

    pdf = SimpleDocTemplate(filename)

    pdf.build(story)


def evaluate_project(report_path=None, rubric_path=None):
    report_path = report_path or SUBMISSION_PATH
    rubric_path = rubric_path or RUBRIC_PATH

    print("Loading rubric...")

    criteria = load_rubric(rubric_path, latest_only=not os.path.isfile(rubric_path))
    rubric_text = format_rubric(criteria)

    print("Loading project report...")

    submission_text, submission_docs = load_report_text(
        report_path,
        latest_only=not os.path.isfile(report_path),
    )

    if not submission_text.strip():
        raise ValueError("No readable text could be extracted from the uploaded PDF.")

    print("\n========== RUBRIC ==========\n")
    print(rubric_text[:2000])

    print("\n========== REPORT ==========\n")
    print(submission_text[:2000])

    print("\nAI is evaluating the report...")

    llm = load_llm()
    criteria_results = []
    rendered_sections = []

    for item in criteria:
        excerpts = _select_relevant_sections(item, submission_docs)

        prompt = f"""
You are a strict university examiner evaluating a student project report.

Use ONLY this one rubric criterion. Do not add or rename criteria.

Criterion: {item['criterion']}
Description: {item['description']}
Maximum Marks: {item['max_marks']}

Rules:
- Award an integer mark from 0 to {item['max_marks']}.
- Base the mark only on the uploaded report excerpts below.
- If the excerpts do not contain evidence for this criterion, award low marks and say evidence is missing.
- Do not use your own rubric or outside assumptions.
- Do not mention any criterion except "{item['criterion']}".

Output exactly this format:
Marks Awarded: <integer>/{item['max_marks']}
Evidence: <specific report evidence or missing evidence>
Justification: <brief reason tied to the rubric description>

REPORT EXCERPTS:
{excerpts}
"""

        print(f"\n========== PROMPT: {item['criterion']} ==========\n")
        print(prompt[:2500])

        raw_feedback = llm.invoke(prompt)
        awarded = _parse_awarded_marks(raw_feedback, item["max_marks"])
        rendered = _normalize_feedback(raw_feedback, item, awarded)

        criteria_results.append(
            {
                "criterion": item["criterion"],
                "awarded": awarded,
                "max_marks": item["max_marks"],
            }
        )
        rendered_sections.append(rendered)

    total = calculate_total(criteria_results)
    max_total = sum(item["max_marks"] for item in criteria)
    summary = _build_summary(criteria_results)

    result = (
        "\n\n".join(rendered_sections)
        + "\n\n"
        + summary
        + f"\n\nTotal Marks Awarded: {total}/{max_total}"
    )

    os.makedirs(
        OUTPUT_PATH,
        exist_ok=True
    )

    report_base = os.path.splitext(os.path.basename(report_path))[0]

    pdf_path = os.path.join(
        OUTPUT_PATH,
        f"{report_base}_evaluation.pdf"
    )

    save_pdf(
        result,
        pdf_path
    )

    print(
        f"Evaluation saved to {pdf_path}"
    )

    print("Evaluation finished.")

    return EvaluationResult(text=result, pdf_path=pdf_path)
