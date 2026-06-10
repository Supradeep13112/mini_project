import os

import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP


REQUIRED_RUBRIC_COLUMNS = {"criterion", "description", "max_marks"}


def _latest_file(folder, extension):
    files = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(extension)
    ]

    if not files:
        return None

    return max(files, key=os.path.getmtime)


def _resolve_input_path(path_or_folder, extension, latest_only=False):
    if os.path.isfile(path_or_folder):
        return path_or_folder

    if not os.path.isdir(path_or_folder):
        raise FileNotFoundError(f"Path not found: {path_or_folder}")

    if latest_only:
        path = _latest_file(path_or_folder, extension)
        if path:
            return path
        raise FileNotFoundError(f"No {extension} files found in {path_or_folder}")

    files = [
        os.path.join(path_or_folder, f)
        for f in os.listdir(path_or_folder)
        if f.lower().endswith(extension)
    ]

    if not files:
        raise FileNotFoundError(f"No {extension} files found in {path_or_folder}")

    return sorted(files)[0]


def load_rubric(path_or_folder, latest_only=False):
    csv_path = _resolve_input_path(path_or_folder, ".csv", latest_only)

    df = pd.read_csv(csv_path)
    df.columns = [str(column).strip().lower() for column in df.columns]

    missing_columns = REQUIRED_RUBRIC_COLUMNS - set(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Rubric CSV is missing required columns: {missing}")

    criteria = []

    for index, row in df.iterrows():
        criterion = str(row["criterion"]).strip()
        description = str(row["description"]).strip()

        try:
            max_marks = int(float(row["max_marks"]))
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid max_marks for rubric row {index + 1}: {row['max_marks']}"
            )

        if not criterion:
            raise ValueError(f"Rubric row {index + 1} has an empty criterion.")

        if max_marks <= 0:
            raise ValueError(
                f"Rubric row {index + 1} must have positive max_marks."
            )

        criteria.append(
            {
                "criterion": criterion,
                "description": description,
                "max_marks": max_marks,
            }
        )

    if not criteria:
        raise ValueError("Rubric CSV does not contain any criteria.")

    print(f"Rubric loaded successfully: {csv_path}")
    return criteria


def format_rubric(criteria):
    lines = []

    for item in criteria:
        lines.append(
            "\n".join(
                [
                    f"Criterion: {item['criterion']}",
                    f"Description: {item['description']}",
                    f"Maximum Marks: {item['max_marks']}",
                ]
            )
        )

    return "\n\n".join(lines)


def load_rubric_csv(path_or_folder, latest_only=False):
    return format_rubric(load_rubric(path_or_folder, latest_only))


def load_documents(path_or_folder, latest_only=False):
    pdf_path = _resolve_input_path(path_or_folder, ".pdf", latest_only)

    print(f"Loading report: {pdf_path}...")

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    split_docs = splitter.split_documents(docs)

    print(f"Total report chunks created: {len(split_docs)}")
    return split_docs


def load_report_text(path_or_folder, latest_only=False):
    docs = load_documents(path_or_folder, latest_only)
    pages = []

    for doc in docs:
        page = doc.metadata.get("page")
        page_label = f"Page {page + 1}" if isinstance(page, int) else "Page unknown"
        text = " ".join(doc.page_content.split())

        if text:
            pages.append(f"[{page_label}] {text}")

    return "\n\n".join(pages), docs
