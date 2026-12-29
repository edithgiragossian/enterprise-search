"""Local Streamlit interface for Enterprise Search & RAG."""
import streamlit as st
import frontend_client as api

st.set_page_config(page_title="Enterprise Search", page_icon="🔎", layout="wide",
                   initial_sidebar_state="expanded")

# Static styling only: user questions, document titles, passages and model
# outputs always go through plain-text components, never HTML or Markdown.
st.markdown("""
<style>
    .block-container {max-width: 1120px; padding-top: 2.5rem; padding-bottom: 3rem;}
    div[data-testid="stText"] {white-space: pre-wrap !important; overflow-wrap: anywhere;}
    div[data-testid="stText"] pre {white-space: pre-wrap !important; overflow-wrap: anywhere; font-family: inherit;}
    div[data-testid="stMetric"] {border: 1px solid rgba(125,140,160,.22); border-radius: 12px; padding: 14px;}
</style>
""", unsafe_allow_html=True)


def timing(data):
    return f"{data['latency_ms'].get('api_total', 0)/1000:.2f} s"


def render_source(item, number, show_ref=False):
    # The expander label is constructed from a trusted numeric UI index only.
    status = " · cited" if item["cited"] else ""
    with st.expander(f"Source {number}{status}", expanded=number == 1):
        st.text(item["title"])
        st.caption("Document metadata")
        st.text(f"Source: {item['source']}\nDocument ID: {item['document_id']}\n"
                f"Chunk ID: {item['chunk_id']}\n"
                f"Types: {', '.join(item['document_types']) or 'Unclassified'}\n"
                f"Characters: {item['character_start']}–{item['character_end']}\n"
                f"Reranker score: {item['reranker_score']:.3f}")
        if show_ref:
            st.text(f"Citation reference: {item['reference']}")
        st.divider()
        st.text(item["text"])


def render_search(data):
    st.subheader("Search results")
    a, b = st.columns(2)
    a.metric("Matching passages", data["result_count"])
    b.metric("Processing time", timing(data))
    if not data["results"]:
        st.info("No matching passages. Try a broader query or remove the filters.")
    for number, item in enumerate(data["results"], 1):
        render_source(item, number)


def render_answer(data):
    st.subheader("AI answer")
    if data["insufficient_evidence"]:
        st.warning("The model reported insufficient evidence. Review the sources or refine your question.")
    elif not data["claims"]:
        st.warning("No structured claims were produced. Review the answer cautiously.")
    with st.container(border=True):
        st.text(data["answer"])
    a, b, c = st.columns(3)
    a.metric("Claims", len(data["claims"]))
    b.metric("Evidence passages", len(data["sources"]))
    c.metric("Processing time", timing(data))
    st.caption("Citations identify retrieved evidence. An exact excerpt does not establish factual accuracy.")
    answer_tab, sources_tab = st.tabs(["Claims & citation review", "Source passages"])
    with answer_tab:
        if not data["claims"]:
            st.info("There are no structured claims to review.")
        reviews = {x["claim_index"]: x["citations"] for x in data["citation_review"]}
        for index, claim in enumerate(data["claims"], 1):
            with st.container(border=True):
                st.markdown(f"**Claim {index}**")
                st.text(claim["text"])
                st.text("References: " + (", ".join(claim["references"]) or "None"))
                for count, review in enumerate(reviews.get(index - 1, []), 1):
                    with st.expander(f"Evidence excerpt {count}"):
                        st.text(f"Reference: {review['reference']}\nAssessment: {review['assessment']}")
                        if review["absent_passage_quantity_tokens"]:
                            st.warning("Some quantity tokens are absent from the cited passage.")
                            st.text(", ".join(review["absent_passage_quantity_tokens"]))
                        if not review["excerpts"]:
                            st.info("No exact excerpt selected.")
                        for span in review["excerpts"]:
                            st.text(f"Passage characters {span['start']}–{span['end']}")
                            st.text(span["text"])
                            if span["missing_quantity_tokens"]:
                                st.text("Quantity tokens absent from excerpt: " + ", ".join(span["missing_quantity_tokens"]))
    with sources_tab:
        if not data["sources"]:
            st.info("No evidence was selected.")
        for number, source in enumerate(data["sources"], 1):
            render_source(source, number, True)


def render_monitoring():
    st.subheader("System monitoring")
    st.caption("Live process-local measurements. Counts reset when the API restarts; request contents are not collected.")
    st.button("Refresh snapshot", key="refresh_metrics")
    try:
        snap = api.monitoring()
    except api.FrontendError as exc:
        st.error(str(exc))
        return
    rows = snap["routes"]
    completed = sum(r["completed"] for r in rows.values())
    success = sum(r["outcomes"]["success"] for r in rows.values())
    errors = sum(r["outcomes"]["server_error"] for r in rows.values())
    a, b, c, d = st.columns(4)
    a.metric("Completed requests", completed)
    b.metric("Successful requests", success)
    c.metric("Server errors", errors)
    d.metric("Engine", "Busy" if snap["engine_busy"] else "Ready")
    a, b, c = st.columns(3)
    a.metric("Uptime", f"{snap['uptime_seconds']/60:.1f} min")
    b.metric("Peak backend memory", f"{snap['peak_rss_mib']/1024:.2f} GiB" if snap["peak_rss_mib"] is not None else "Unavailable")
    c.metric("Active HTTP requests", snap["active_requests"])
    def compact_table(headers, values):
        # Native text widgets avoid loading dataframe/Arrow serializers
        # for these small bounded tables, including in Streamlit AppTest.
        for column, heading in zip(st.columns(len(headers)), headers):
            column.caption(heading)
        for record in values:
            for column, value in zip(st.columns(len(headers)), record):
                column.text(str(value))

    st.markdown("**Request outcomes**")
    compact_table(
        ["Mode", "Completed", "Success", "Client errors", "Unavailable", "Server errors", "Other / aborted"],
        [(name, r["completed"], r["outcomes"]["success"], r["outcomes"]["client_error"],
          r["outcomes"]["unavailable"], r["outcomes"]["server_error"], r["outcomes"]["other"] + r["outcomes"]["aborted"])
         for name, r in (("Search", rows["/v1/search"]), ("AI answer", rows["/v1/answer"]))],
    )
    def ms(x):
        return "—" if x is None else f"{x/1000:.3f} s"
    st.markdown("**Successful request latency**")
    compact_table(
        ["Mode", "Lifetime mean", "Recent median", "Recent p95", "Recent samples"],
        [(name, ms(r["successful_latency_ms"]["mean"]), ms(r["successful_latency_ms"]["recent_p50"]),
          ms(r["successful_latency_ms"]["recent_p95"]), r["successful_latency_ms"]["recent_sample_count"])
         for name, r in (("Search", rows["/v1/search"]), ("AI answer", rows["/v1/answer"]))],
    )
    st.caption(f"Recent percentiles use up to {snap['latency_window']} successful requests per route; small samples are exploratory.")
    answer = rows["/v1/answer"]
    st.markdown("**Answer diagnostics**")
    a, b = st.columns(2)
    a.metric("Insufficient evidence reported", answer["insufficient_evidence"])
    b.metric("Generation skipped", answer["generation_skipped"])
    st.caption("Model diagnostics are not an assessment of factual accuracy.")
    st.markdown("**Recent requests**")
    if snap["recent_requests"]:
        records = snap["recent_requests"][:10]
        st.caption(f"Showing {len(records)} of {len(snap['recent_requests'])} recent records.")
        for index, event in enumerate(records, 1):
            mode_name = "Search" if event["route"] == "/v1/search" else "AI answer"
            status = str(event["status"]) if event["status"] is not None else "Aborted"
            with st.expander(f"{index}. {mode_name} · {status} · {event['elapsed_ms']:.1f} ms"):
                st.text(f"Request ID: {event['request_id']}\nOutcome: {event['outcome']}\nCompleted (UTC): {event['completed_at']}")
    else:
        st.info("No search or answer requests since startup.")


st.sidebar.title("Enterprise Search")
st.sidebar.caption("Local retrieval & generation")
try:
    connection = api.health()
except api.FrontendError:
    connection = None
if connection:
    if connection["busy"]:
        st.sidebar.warning("AI engine busy")
    else:
        st.sidebar.success("Local API connected")
    st.sidebar.text(f"API v{connection['version']}")
else:
    st.sidebar.error("API offline or starting")
    st.sidebar.caption("Check the application Terminal.")
st.sidebar.divider()
st.sidebar.markdown("**Mode**")
mode = st.sidebar.radio("Mode", ["AI answer", "Document search", "System monitoring"], label_visibility="collapsed", key="mode")
if mode == "AI answer":
    st.sidebar.caption("Generate a structured answer grounded in retrieved enterprise passages.")
elif mode == "Document search":
    st.sidebar.caption("Retrieve ranked enterprise passages without generating an answer.")
else:
    st.sidebar.caption("Review runtime health, request outcomes and latency.")
st.sidebar.divider()
st.sidebar.caption("Local processing · no paid inference API")
st.sidebar.caption("Development interface; citations require review.")

st.title("Enterprise Search & RAG")
st.caption("Find information across your enterprise corpus and review the evidence behind each answer.")
if mode == "System monitoring":
    render_monitoring()
    st.stop()

with st.form("query_form", clear_on_submit=False):
    question = st.text_area("Question or search query", placeholder="e.g. What are the model deployment requirements?",
                            max_chars=4000, height=100, key="query")
    with st.expander("Document filters"):
        col1, col2 = st.columns(2)
        document_type = col1.text_input("Document type (optional)", max_chars=300, key="document_type")
        document_id = col2.text_input("Document ID (optional)", max_chars=300, key="document_id")
    top_k = st.slider("Number of results", 1, 20, 5, key="top_k") if mode == "Document search" else 5
    submitted = st.form_submit_button("Generate answer" if mode == "AI answer" else "Search documents",
                                      type="primary", disabled=connection is None or connection["busy"])

if submitted:
    st.session_state.pop("result", None)
    try:
        q = api.query(question)
        with st.spinner("Retrieving evidence and generating an answer…" if mode == "AI answer" else "Ranking documents…"):
            data = (api.answer(q, document_type, document_id) if mode == "AI answer"
                    else api.search(q, top_k, document_type, document_id))
        st.session_state["result"] = {"mode": mode, "query": q, "data": data}
    except api.FrontendError as exc:
        st.error(str(exc))

saved = st.session_state.get("result")
if saved and saved["mode"] == mode:
    st.divider()
    st.caption("Results for")
    st.text(saved["query"])
    if mode == "AI answer":
        render_answer(saved["data"])
    else:
        render_search(saved["data"])
elif not submitted:
    st.info("Enter a question to generate an answer, or switch to Document search to inspect ranked passages.")
