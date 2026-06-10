import streamlit as st
import os

from evaluator import evaluate_project
from config import RUBRIC_PATH, SUBMISSION_PATH, OUTPUT_PATH

st.title("AI Project Report Evaluation System")

os.makedirs(RUBRIC_PATH, exist_ok=True)
os.makedirs(SUBMISSION_PATH, exist_ok=True)
os.makedirs(OUTPUT_PATH, exist_ok=True)

rubric = st.file_uploader("Upload Rubric CSV", type="csv")
report = st.file_uploader("Upload Project Report", type="pdf")

if rubric is not None:
    rubric_path = os.path.join(RUBRIC_PATH, rubric.name)

    with open(rubric_path, "wb") as f:
        f.write(rubric.getbuffer())

    st.success("Rubric Uploaded")

if report is not None:
    report_path = os.path.join(SUBMISSION_PATH, report.name)

    with open(report_path, "wb") as f:
        f.write(report.getbuffer())

    st.success("Report Uploaded")

if st.button("Evaluate Report"):

    if rubric is None or report is None:
        st.error("Please upload both rubric and project report.")
    else:

        with st.spinner("AI Evaluating..."):
            evaluation = evaluate_project(
                report_path=report_path,
                rubric_path=rubric_path,
            )
            result = evaluation.text

        st.subheader("Evaluation Result")
        st.write(result)

        output_path = evaluation.pdf_path
        evaluation_filename = os.path.basename(output_path)

        st.success(f"Evaluation saved as {evaluation_filename}")

        with open(output_path, "rb") as file:
            st.download_button(
                label="Download Evaluation PDF",
                data=file,
                file_name=evaluation_filename,
                mime="application/pdf"
            )
