import streamlit as st
import hashlib
import tempfile
from pathlib import Path
from src.collection import prepare_collection
from src.processing.document import Document
from src.processing.document_classifier import DocumentClassifier
from src.processing.duplicate_detector import DuplicateDetector
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.html_loader import load_html
from src.ingestion.json_loader import load_json

from src.ingestion.ingestion_manager import (
    load_collection
)

from src.processing.document_processor import (
    process_document
)

from src.scholarlens import ScholarLens


st.set_page_config(
    page_title="ScholarLens",
    page_icon="📚",
    layout="wide"
)


def initialize_system():
    documents, chunks, duplicates = prepare_collection()
    system = ScholarLens()
    system.fit(chunks)
    return system, documents, chunks, duplicates


st.title("📚 ScholarLens")

st.caption(
    "Intelligent Multi-Document "
    "Scientific Literature Investigation"
)


with st.spinner(
    "Loading models and indexing documents..."
):

    if "collection" not in st.session_state:
        st.session_state.collection = initialize_system()
    system, documents, chunks, duplicates = st.session_state.collection


with st.sidebar:

    st.header("Investigation settings")

    strategy = st.selectbox(
        "Retrieval strategy",
        [
            "auto",
            "bm25",
            "semantic",
            "hybrid",
            "temporal_hybrid",
            "graph",
            "multi_step_hybrid"
        ]
    )

    top_k = st.slider(
        "Retrieval depth",
        min_value=1,
        max_value=15,
        value=5
    )

    max_claims = st.slider(
        "Maximum candidate claims",
        min_value=1,
        max_value=8,
        value=3
    )

    st.divider()

    st.header("Upload documents")
    uploads = st.file_uploader("PDF, HTML, JSON or TXT", type=["pdf", "html", "json", "txt"], accept_multiple_files=True)
    if st.button("Add to index"):
        for upload in uploads or []:
            raw = upload.getvalue()
            doc_id = "upload_" + hashlib.sha256(raw).hexdigest()[:20]
            if doc_id in documents:
                st.warning(f"Already indexed: {upload.name}")
                continue
            try:
                suffix = Path(upload.name).suffix.lower()
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / ("document" + suffix)
                    path.write_bytes(raw)
                    if suffix == ".pdf": doc = load_pdf(path, doc_id, upload.name)
                    elif suffix == ".html": doc = load_html(path, doc_id, upload.name)
                    elif suffix == ".json": doc = load_json(path, doc_id)
                    else: doc = Document(doc_id, upload.name, raw.decode("utf-8"), "upload", "", document_type="txt")
                doc.category = DocumentClassifier().classify(doc)["category"]
                duplicate = DuplicateDetector().detect([*documents.values(), doc])
                if any(d["document"] == doc_id for d in duplicate["exact_duplicates"]):
                    st.warning("Exact duplicate skipped")
                    continue
                if any(d["document"] == doc_id for d in duplicate["near_duplicates"]):
                    st.warning("Potential near duplicate: retained for review")
                new_chunks = process_document(doc, 150, 30)["chunks"]
                if not new_chunks: raise ValueError("No extractable text")
                system.retrieval_engine.add(new_chunks)
                documents[doc_id] = doc
                chunks.extend(new_chunks)
                st.session_state.pop("response", None)
                st.success(f"Added {len(new_chunks)} chunks from {upload.name}")
            except Exception as exc:
                st.error(str(exc))
    st.caption("Uploads are session-local; existing embeddings and graph edges are retained.")
    st.write("Initial duplicate flags", duplicates)
    st.divider()

    st.header("Indexed collection")

    st.metric(
        "Documents",
        len(documents)
    )

    st.metric(
        "Document chunks",
        len(chunks)
    )

    statistics = (
        system.retrieval_engine
        .knowledge_graph
        .get_statistics()
    )

    st.metric(
        "Graph entities",
        statistics["total_entities"]
    )

    st.metric(
        "Graph relationships",
        statistics["total_relationships"]
    )

    st.caption(
        "Graph relationships are extracted "
        "connections, not verified facts."
    )


query = st.text_area(
    "Research question",
    placeholder=(
        "Compare BERT and GPT "
        "in terms of architecture..."
    )
)


if st.button(
    "Investigate",
    type="primary"
):

    if not query.strip():

        st.warning(
            "Please enter a research question."
        )

    else:

        with st.spinner(
            "Retrieving and verifying evidence..."
        ):

            response = system.investigate(
                query,
                top_k=top_k,
                strategy=strategy,
                max_claims=max_claims
            )

        st.session_state["response"] = response


if st.button("Compare BM25, semantic and hybrid") and query.strip():
    comparison = []
    for method in ("bm25", "semantic", "hybrid"):
        result = system.retrieval_engine.search(query, top_k=top_k, strategy=method)
        for rank, item in enumerate(result["results"], 1):
            comparison.append(dict(strategy=method, rank=rank, title=item["title"], chunk=item["chunk_id"], latency_ms=round(result["latency_ms"], 2)))
    st.session_state["comparison"] = comparison
if "comparison" in st.session_state:
    st.dataframe(st.session_state["comparison"])

response = st.session_state.get(
    "response"
)


if response:

    answer = response["answer"]

    st.subheader(response["query"])

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Query intent",
        response["intent"]
    )

    col2.metric(
        "Retrieval strategy",
        response["actual_strategy"]
    )

    col3.metric(
        "Evidence chunks",
        len(response["retrieved_evidence"])
    )

    col4.metric(
        "Response time",
        f'{response["total_latency_ms"]/1000:.2f} s'
    )

    answer_tab, evidence_tab, reasoning_tab, verification_tab = (
        st.tabs([
            "Research findings",
            "Retrieved evidence",
            "Reasoning trace",
            "Verification"
        ])
    )

    with answer_tab:

        if answer["abstained"]:

            st.warning(
                "Insufficient evidence to provide "
                "a supported answer."
            )

        st.subheader("Supported findings")

        if not answer["supported_facts"]:

            st.info(
                "No supported findings identified."
            )

        for finding in answer["supported_facts"]:

            st.write(finding["claim"])

            for citation in finding["citations"]:

                with st.expander(
                    f'Source: {citation["chunk_id"]}'
                ):

                    st.write(citation["title"])

                    st.write(citation["text"])

                    st.caption(
                        citation.get(
                            "verification_method",
                            "nli"
                        )
                    )

        st.subheader("Conflicting evidence")

        for conflict in answer["conflicting_evidence"]:

            st.warning(conflict["claim"])

            with st.expander(
                "Inspect conflicting sources"
            ):

                st.write(conflict)

        if not answer["conflicting_evidence"]:

            st.caption(
                "No conflicting evidence detected."
            )

        st.subheader("Contradicted claims")

        for claim in answer["contradicted_claims"]:

            st.write(claim["claim"])

        st.subheader("Inferences")

        if not answer["inferences"]:

            st.caption(
                "No verified inferences generated."
            )

        for inference in answer["inferences"]:

            st.write(inference)

        st.subheader("Missing information")

        for missing in answer["missing_information"]:

            st.write(missing["claim"])

            st.caption(missing["reason"])

        st.subheader("Uncertainty and limitations")

        for uncertainty in answer["uncertainty"]:

            st.write("- " + uncertainty)

    with evidence_tab:

        for rank, evidence in enumerate(
            response["retrieved_evidence"],
            start=1
        ):

            with st.expander(
                f'{rank}. {evidence["title"]}'
            ):

                st.write(
                    "Chunk:", evidence["chunk_id"]
                )

                st.write(
                    "Year:", evidence.get("year")
                )

                st.write(
                    "Retrieval score:",
                    round(evidence["score"], 6)
                )

                st.write(evidence["text"])
                if evidence.get("source_url"): st.write(evidence["source_url"])

                if evidence.get("relationships"):

                    st.write(
                        evidence["relationships"]
                    )

    with reasoning_tab:

        trace = answer.get(
            "reasoning_trace"
        )

        if trace:

            st.write(
                "Subqueries:",
                trace["subqueries"]
            )

            st.metric(
                "Unique retrieved documents",
                trace["unique_documents"]
            )

            st.json(trace["steps"])

        else:

            st.info(
                "No multi-step reasoning trace "
                "for this query."
            )

    with verification_tab:

        for result in response["verified_claims"]:

            with st.expander(
                result["status"].upper()
            ):

                st.write(result["claim"])

                st.write(
                    "Additional retrieval:",
                    result.get(
                        "additional_retrieval"
                    )
                )

                st.write(
                    "Supporting documents:",
                    result.get(
                        "supporting_document_count", 0
                    )
                )

                st.write(
                    "Cross-document support:",
                    result.get(
                        "cross_document_support", False
                    )
                )

                st.json(result)