import argparse
import csv
import os
import re
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import httpx
from dotenv import load_dotenv
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

client = httpx.Client(verify=False)
TICKET_ID_PATTERN = re.compile(r"^LKR-\d+$")
VERSION_WITH_KEYWORD_PATTERN = re.compile(
    r"\b(?:version|ver|v)\s*[:=]?\s*(\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)
VERSION_ONLY_PATTERN = re.compile(r"^\s*v?(\d+(?:\.\d+)*)\s*$", re.IGNORECASE)
HISTORICAL_STATUSES = {"resolved", "closed", "done", "fixed", "completed"}


def _clean(value: str | None) -> str:
    return (value or "").strip()


def _first_value(row: dict, keys: List[str]) -> str:
    for key in keys:
        if key in row:
            value = _clean(row.get(key))
            if value:
                return value
    return ""


def _normalize_version(value: str) -> str:
    return _clean(value).lower().lstrip("v")


def is_historical_case(case_status: str) -> bool:
    return _clean(case_status).lower() in HISTORICAL_STATUSES


def _split_markdown_row(line: str) -> List[str]:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return []
    return [cell.strip() for cell in stripped.strip("|").split("|")]


def _build_case_document(row: dict, source_file: Path) -> Optional[Document]:
    ticket_id = _first_value(row, ["Ticket ID", "Case Number"])
    if not ticket_id or not TICKET_ID_PATTERN.match(ticket_id):
        return None

    description = _first_value(row, ["Case Description", "Ticket Description"])
    case_status = _first_value(row, ["Case Status", "Ticket Status"])

    version_raw = _first_value(row, ["Product Version Number", "Version"])
    if not version_raw and description:
        inferred = None
        match = VERSION_WITH_KEYWORD_PATTERN.search(description)
        if not match:
            match = VERSION_ONLY_PATTERN.match(description)
        if match:
            inferred = _normalize_version(match.group(1))
        version_raw = inferred or ""
    version = _normalize_version(version_raw)

    page_content = "\n".join(
        [
            f"Ticket ID: {ticket_id}",
            f"Version: {version or 'Unknown'}",
            f"Description: {description}",
            f"Case Status: {case_status}",
        ]
    )

    return Document(
        page_content=page_content,
        metadata={
            "ticket_id": ticket_id,
            "version": version,
            "description": description,
            "case_status": case_status,
            "source": str(source_file),
        },
    )


def load_case_documents(cases_file: Path) -> List[Document]:
    if not cases_file.exists():
        raise FileNotFoundError(f"Historical cases file not found: {cases_file}")

    documents: List[Document] = []

    with cases_file.open("r", encoding="utf-8", newline="") as input_file:
        lines = [line.rstrip("\n") for line in input_file]

    first_content_line = next((line.strip() for line in lines if line.strip()), "")

    if first_content_line.startswith("|"):
        header_line_index = next(
            (index for index, line in enumerate(lines) if line.strip().startswith("|")),
            None,
        )
        if header_line_index is None:
            raise ValueError(f"Unable to parse markdown table in: {cases_file}")

        header_cells = _split_markdown_row(lines[header_line_index])
        data_start = header_line_index + 2

        for line in lines[data_start:]:
            cells = _split_markdown_row(line)
            if not cells or len(cells) != len(header_cells):
                continue

            row = {header_cells[i]: cells[i] for i in range(len(header_cells))}
            doc = _build_case_document(row, cases_file)
            if doc is not None:
                documents.append(doc)
    else:
        with cases_file.open("r", encoding="utf-8", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                doc = _build_case_document(row, cases_file)
                if doc is not None:
                    documents.append(doc)

    if not documents:
        raise ValueError(f"No ticket records found in historical cases file: {cases_file}")

    return documents


def build_vector_store(documents: List[Document], index_path: Path | None = None) -> FAISS:
    embeddings = OpenAIEmbeddings(
        base_url="https://genailab.tcs.in/",
        model="azure/genailab-maas-text-embedding-3-large",
        http_client=client,
    )
    vector_store = FAISS.from_documents(documents, embeddings)

    if index_path is not None:
        index_path.mkdir(parents=True, exist_ok=True)
        vector_store.save_local(str(index_path))

    return vector_store


def load_or_create_vector_store(cases_file: Path, index_path: Path | None = None) -> FAISS:
    embeddings = OpenAIEmbeddings(
        base_url="https://genailab.tcs.in/",
        model="azure/genailab-maas-text-embedding-3-large",
        http_client=client,
    )

    if index_path is not None and index_path.exists():
        return FAISS.load_local(
            folder_path=str(index_path),
            embeddings=embeddings,
            allow_dangerous_deserialization=True,
        )

    case_docs = load_case_documents(cases_file)
    return build_vector_store(case_docs, index_path=index_path)


def create_rag_chain():
    llm = ChatOpenAI(
        base_url="https://genailab.tcs.in/",
        model="azure/genailab-maas-gpt-4.1-mini",
        http_client=client,
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    prompt = ChatPromptTemplate.from_template(
        """
You are a technical support assistant.
The input is a technical issue description and all provided context cases are already resolved historical cases.
Generate guidance using only the provided cases.
Do not use any open or unresolved case as evidence.
If context is insufficient, state that clearly and provide safe generic checks.

Resolved historical cases:
{context}

Technical issue description:
{input}

Respond with:
1) A short diagnosis pattern based on matching cases.
2) Actionable next troubleshooting steps.
3) Escalation trigger if issue persists.
""".strip()
    )

    return create_stuff_documents_chain(llm, prompt)


def retrieve_similar_cases(vector_store: FAISS, query: str, top_k: int) -> List[Document]:
    candidates = vector_store.similarity_search(query, k=500)

    unique_by_ticket: dict[str, Document] = {}
    for doc in candidates:
        ticket_id = str(doc.metadata.get("ticket_id", ""))
        if ticket_id and ticket_id not in unique_by_ticket:
            unique_by_ticket[ticket_id] = doc

    return list(unique_by_ticket.values())[:top_k]


def split_open_vs_historical(documents: List[Document]) -> Tuple[List[Document], List[Document]]:
    historical: List[Document] = []
    open_cases: List[Document] = []

    for doc in documents:
        if is_historical_case(str(doc.metadata.get("case_status", ""))):
            historical.append(doc)
        else:
            open_cases.append(doc)

    return historical, open_cases


def format_similar_cases(documents: List[Document]) -> str:
    if not documents:
        return "No similar historical cases found."

    lines = ["Similar historical cases:"]
    for index, doc in enumerate(documents, start=1):
        meta = doc.metadata
        description = _clean(meta.get("description", ""))
        if len(description) > 220:
            description = f"{description[:217]}..."

        case_type = "Historical" if is_historical_case(str(meta.get("case_status", ""))) else "Open"

        lines.append(
            (
                f"{index}. Ticket ID: {meta.get('ticket_id', 'N/A')} | "
                f"Version: {meta.get('version', 'Unknown') or 'Unknown'} | "
                f"Status: {meta.get('case_status', 'N/A')} ({case_type})"
            )
        )
        lines.append(f"   Description: {description or 'Not available'}")

    return "\n".join(lines)


def _chain_output_to_text(result) -> str:
    if isinstance(result, str):
        return result
    content = getattr(result, "content", None)
    if isinstance(content, str):
        return content
    return str(result)


def interactive_chat(vector_store: FAISS, llm_case_chain, top_k: int):
    print("Tech support RAG assistant ready. Input a technical issue description. Type 'exit' to quit.\n")
    while True:
        query = input("Issue description: ").strip()
        if query.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if not query:
            continue

        matched_docs = retrieve_similar_cases(
            vector_store=vector_store,
            query=query,
            top_k=max(1, top_k),
        )
        historical_docs, open_docs = split_open_vs_historical(matched_docs)

        llm_answer = (
            "No resolved historical cases found for this version. "
            "Resolution recommendation is unavailable because guidance must come only from resolved cases."
        )

        if historical_docs:
            llm_result = llm_case_chain.invoke({"input": query, "context": historical_docs})
            llm_answer = _chain_output_to_text(llm_result)

        print()
        print(
            f"Case split: {len(historical_docs)} historical, {len(open_docs)} open "
            f"(showing up to {max(1, top_k)} total matches)."
        )
        print(format_similar_cases(matched_docs))
        print(f"\nRecommended response (resolved historical cases only):\n{llm_answer}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MVP Tech Support RAG App using LangChain + ChatOpenAI")
    parser.add_argument(
        "--cases-file",
        type=Path,
        default=Path("data") / "customer_support_tickets.csv",
        help="Historical cases file in CSV or markdown-table format",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path(".faiss_cases_index"),
        help="Directory for FAISS index persistence",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of similar cases to retrieve for each issue",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Force rebuild of index from the historical cases file",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY is not set. Add it to your environment or .env file.")

    cases_file: Path = args.cases_file
    index_dir: Path = args.index_dir

    if not cases_file.exists():
        raise FileNotFoundError(f"Historical cases file not found: {cases_file}")

    if args.rebuild_index and index_dir.exists():
        shutil.rmtree(index_dir)

    vector_store = load_or_create_vector_store(cases_file=cases_file, index_path=index_dir)
    case_chain = create_rag_chain()
    interactive_chat(vector_store=vector_store, llm_case_chain=case_chain, top_k=max(1, args.top_k))


if __name__ == "__main__":
    main()
