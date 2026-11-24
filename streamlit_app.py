"""Interactive review, evaluation, and candidate training for BANKING77."""
import json
import os

import altair as alt
import pandas as pd
import streamlit as st

from workflow import launch, project_path, store_for

PROJECT = project_path()
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / "mpl"))

from evaluate import add_scores, read_json, read_spark_json, select_queue

ACTIONS = {"confirm": "Confirmed", "escalate": "Escalated", "propose": "Awaiting approval",
           "approve": "Approved", "reject": "Rejected", "pending": "Unreviewed"}

st.set_page_config(page_title="Banking support review", layout="wide")
st.markdown("""
<style>
    .block-container {max-width: 82rem; padding-top: 2.4rem;}
    [data-testid="stMetric"] {background: #eef3f6; border: 1px solid #dce6ed;
        border-radius: 0.55rem; padding: 0.85rem 1rem;}
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top: 1rem;}
</style>
""", unsafe_allow_html=True)


def launch_button(label, kind, actor, available=True):
    if st.button(label, type="primary", disabled=not actor.strip() or not available):
        try:
            job_id = launch(PROJECT, kind, actor)
        except (ValueError, OSError) as error:
            st.error(str(error))
        else:
            st.success(f"Queued job {job_id}. Follow its status in Spark runs.")


def intent_name(raw):
    return raw.replace("_", " ").replace("?", "").capitalize()


def history_table(history, names):
    return pd.DataFrame([
        {"Action": ACTIONS[row["action"]], "Operator": row["actor"], "Ticket": row["message_id"],
         "Intent": names[row["corrected_label"]] if row["corrected_label"] is not None else "",
         "Reason": row["reason"], "Model": row["model_version"], "Time (UTC)": row["created_at"]}
        for row in history
    ])


def record_decision(store, event, actor, choices, names):
    with st.form(f"decision-{event['event_id']}-{event['status']}"):
        choice = st.selectbox("Decision", list(choices), format_func=choices.get)
        corrected = None
        if "propose" in choices:
            corrected = st.selectbox("Corrected intent for a suggestion",
                                     [i for i in range(77) if i != event["predicted_label"]],
                                     index=None, format_func=names.__getitem__)
        reason = st.text_area("Reason for decision")
        submitted = st.form_submit_button("Save decision", type="primary", disabled=not actor.strip())
    if submitted:
        try:
            store.record(event["event_id"], choice, actor, reason, corrected)
        except ValueError as error:
            st.error(str(error))
        else:
            st.rerun()


def review_page(store, policy, names, actor, role):
    st.title("Review queue")
    st.caption("Inspect BANKING77-style demo tickets and record a routing decision.")
    jobs = store.jobs("replay")
    active = any(job["status"] in {"queued", "running"} for job in jobs)
    complete = {job["id"]: job for job in jobs if job["status"] == "completed"}
    if not complete:
        st.info("Start a demo replay to populate the queue.")
        launch_button("Run demo replay", "replay", actor, available=not active)
        if active:
            st.button("Refresh batches")
        return
    header, action = st.columns([3, 1], vertical_alignment="bottom")
    with header:
        batch = st.selectbox("Scored batch", list(complete), format_func=lambda item:
                             f"{item} · {complete[item]['created_at'][:16].replace('T', ' ')} UTC")
    with action:
        launch_button("Run demo replay", "replay", actor, available=not active)
    predictions = pd.read_parquet(PROJECT / "runs" / batch / "predictions")
    frame = add_scores(predictions, policy)
    queue = select_queue(frame, policy, "Security-aware", policy["review_budget"], policy["seeds"][0])
    frame = frame.merge(queue[["event_id", "queue_position", "queue_reason"]], on="event_id", how="left")
    frame["status"] = frame["event_id"].map(store.batch_states(batch))
    frame["intent"] = frame["predicted_label"].map(dict(enumerate(names)))
    frame = frame.sort_values(["queue_position", "event_id"], na_position="last")
    total, queued, awaiting = st.columns(3)
    total.metric("Scored tickets", len(frame))
    queued.metric("Review slots", len(queue))
    awaiting.metric("Awaiting approval", int(frame["status"].eq("propose").sum()))

    view, filters = st.columns([1, 2], vertical_alignment="bottom")
    with view:
        mode = st.radio("Ticket view", ["Selected for review", "All tickets"],
                        horizontal=True, key=f"mode-{batch}")
    with filters:
        intent, status = st.columns(2)
        with intent:
            accepted = st.multiselect("Predicted intents", sorted(names))
        with status:
            states = st.multiselect("Review status", list(ACTIONS), format_func=ACTIONS.get)
    visible = frame if mode == "All tickets" else frame.loc[frame["queue_position"].notna()]
    if accepted:
        visible = visible.loc[visible["intent"].isin(accepted)]
    if states:
        visible = visible.loc[visible["status"].isin(states)]
    if visible.empty:
        st.info("No tickets match these filters.")
        return
    table = visible.assign(
        confidence=(visible["confidence"] * 100).map("{:.1f}%".format),
        status=visible["status"].map(ACTIONS),
        queue_position=visible["queue_position"].astype("Int64"),
    )
    st.dataframe(
        table[["queue_position", "message_id", "text", "intent", "confidence", "status"]].rename(
            columns={"queue_position": "Rank", "message_id": "Ticket", "text": "Message",
                     "intent": "Predicted intent", "confidence": "Top score", "status": "Status"}),
        hide_index=True, width="stretch", height=min(302, len(visible) * 36 + 38),
    )
    choices = {row["event_id"]: row for row in visible.to_dict("records")}
    event_id = st.selectbox("Open ticket", list(choices), format_func=lambda key:
                            f"{choices[key]['message_id']} · {choices[key]['text'][:78]}")
    event = choices[event_id]
    details, decision = st.columns([3, 2], gap="large")
    with details:
        st.subheader("Ticket details")
        st.text(event["text"])
        st.caption(f"{event['message_id']} · {event['model_version']} · {ACTIONS[event['status']]}")
        reason = event["queue_reason"]
        if isinstance(reason, str):
            st.write(f"Queue rank **{int(event['queue_position'])}** · {reason}")
        elif event["eligible"]:
            st.caption("The ticket was eligible and fell below the review cutoff.")
        else:
            st.caption("The classifier already routed this ticket to a priority intent.")
        alternatives = pd.DataFrame({
            "Intent": [names[index] for index in event["top_labels"]],
            "Model score": [f"{value:.1%}" for value in event["top_probabilities"]],
            "Priority": [int(index) in policy["priority_labels"] for index in event["top_labels"]],
        })
        st.dataframe(alternatives, hide_index=True, width="stretch", height=142)
        st.caption(f"Probability across all priority intents {event['priority_mass']:.1%}")
    with decision:
        st.subheader("Routing decision")
        current = event["status"]
        history = store.decisions(event_id)
        if current == "propose":
            st.write(f"Suggested intent **{names[history[0]['corrected_label']]}**")
            st.caption(f"Proposed by {history[0]['actor']} · {history[0]['reason']}")
        if role == "Approver" and current == "propose":
            record_decision(store, event, actor, {"approve": "Approve", "reject": "Reject"}, names)
        elif role == "Reviewer" and current in {"pending", "reject", "escalate"}:
            choices = {"confirm": "Confirm predicted route", "escalate": "Flag for escalation",
                       "propose": "Suggest corrected intent"}
            if current == "escalate":
                choices = {"propose": choices["propose"]}
            record_decision(store, event, actor, choices, names)
        else:
            st.caption("Select the appropriate demo role to record the next available decision.")
    if history:
        with st.expander("Ticket decision history"):
            st.dataframe(history_table(history, names), hide_index=True, width="stretch")


def evaluation_page():
    st.title("Queue evaluation")
    st.caption("Frozen model and review policies evaluated against benchmark intent labels.")
    metrics = PROJECT / "metrics"
    choices = {name: metrics / f"{name.lower()}.json" for name in ("Validation", "Replay", "Test")
               if (metrics / f"{name.lower()}.json").is_file()}
    if not choices:
        st.info("Run the validation and replay evaluation to populate this view.")
        return
    split = st.selectbox("Evaluation split", list(choices), index=len(choices) - 1)
    data = read_json(choices[split])
    overlap = data.get("normalized_development_overlap", 0)
    if overlap and st.toggle(f"Exclude {overlap} normalized overlaps with development data"):
        data = {**data, **data["nonoverlap"]}
    rows, f1, top3, misses = st.columns(4)
    rows.metric("Messages", f"{data['rows']:,}")
    f1.metric("Macro-F1", f"{data['macro_f1']:.3f}")
    top3.metric("Top-3 recall", f"{data['top3_recall']:.1%}")
    misses.metric("Priority misses", str(data["security_misses"]))
    frame = pd.DataFrame(data["queue_comparison"])
    budget = st.select_slider("Share of messages reviewed", options=sorted(frame["budget"].unique()),
                              value=data["review_budget"], format_func=lambda x: f"{x:.0%}")
    chosen = frame.loc[frame["budget"].eq(budget)]
    st.subheader("Priority misses caught")
    if data["security_misses"] == 0:
        st.info("This split contains zero priority misses. Miss recall is undefined.")
    else:
        chart = alt.Chart(frame).mark_line(point=True).encode(
            x=alt.X("budget:Q", title="Review budget", axis=alt.Axis(format="%")),
            y=alt.Y("mean_caught:Q", title="Mean priority misses caught"),
            color=alt.Color("policy:N", title="Queue", scale=alt.Scale(
                domain=["Security-aware", "Uncertainty only", "Random"],
                range=["#137c77", "#325d93", "#7b8591"],
            )),
            tooltip=[alt.Tooltip("policy:N", title="Queue"),
                     alt.Tooltip("budget:Q", title="Review budget", format="%"),
                     alt.Tooltip("mean_caught:Q", title="Mean caught", format=".2f")],
        ).properties(height=245)
        st.altair_chart(chart, width="stretch")
    table = chosen.assign(
        misses_caught_mean=chosen["mean_caught"].map("{:.2f}".format),
        catch_range=chosen["min_caught"].astype(str) + "–" + chosen["max_caught"].astype(str),
        all_errors=chosen["mean_intent_errors"].map("{:.2f}".format),
        recall=chosen["miss_recall"].map(lambda x: f"{x:.1%}" if pd.notna(x) else "Undefined"),
    )
    st.dataframe(table[["policy", "reviews", "misses_caught", "available_misses", "misses_caught_mean",
                        "recall", "catch_range", "all_errors"]].rename(columns={
        "policy": "Queue", "reviews": "Reviews", "misses_caught": "Caught, first seed",
        "available_misses": "Available", "misses_caught_mean": "Mean caught", "recall": "Recall",
        "catch_range": "Across seeds", "all_errors": "Mean intent errors caught",
    }), hide_index=True, width="stretch")
    with st.expander("Validation and intent diagnostics"):
        st.write(f"Accuracy {data['accuracy']:.1%} · {data['misses_with_priority_top3']} "
                 f"of {data['security_misses']} priority misses had a priority intent in the top three.")
        st.dataframe(pd.DataFrame(data["frequent_confusions"]), hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame(data["per_intent"]), hide_index=True, width="stretch")


def benchmark_panel():
    metrics = PROJECT / "metrics"
    options = {label: metrics / folder for label, folder in (
        ("Spark standalone", "benchmark-standalone"), ("AWS EMR / S3", "benchmark-aws"),
    ) if (metrics / folder).is_dir()}
    st.subheader("Parquet layout benchmark")
    if not options:
        st.info("Benchmark results will appear here after scoring.")
        return
    label = st.selectbox("Benchmark environment", list(options))
    if len(options) == 1 and label == "Spark standalone":
        st.caption("Two workers on one host. AWS EMR / S3 measurements are pending.")
    frame = pd.DataFrame(read_spark_json(options[label]))
    if frame.empty:
        st.info("No measurements have been published.")
        return
    summary = frame.groupby(["multiple", "files", "rows", "input_bytes"], as_index=False).agg(
        median_seconds=("seconds", "median"), minimum_seconds=("seconds", "min"),
        maximum_seconds=("seconds", "max"), median_rows_per_second=("rows_per_second", "median"),
    )
    st.dataframe(summary.round(3), hide_index=True, width="stretch", column_config={
        "multiple": "Replay scale", "files": "Parquet files", "rows": "Rows", "input_bytes": "Input bytes",
        "median_seconds": "Median seconds", "minimum_seconds": "Min seconds", "maximum_seconds": "Max seconds",
        "median_rows_per_second": "Median rows/s",
    })


@st.fragment(run_every="4s")
def run_activity(store):
    jobs = store.jobs()
    st.subheader("Prefect activity")
    if not jobs:
        st.info("Start a replay or train a candidate to see run activity.")
        return
    data = []
    for job in jobs:
        result = json.loads(job["result"]) if job["result"] else {}
        data.append({"Job": job["id"], "Operation": job["kind"], "Status": job["status"],
                     "Prefect flow": job["prefect_id"], "Spark application": result.get("spark", {}).get("application_id"),
                     "Started (UTC)": job["created_at"]})
    st.dataframe(pd.DataFrame(data), hide_index=True, width="stretch")
    lookup = {row["id"]: row for row in jobs}
    selected = st.selectbox("Inspect run", list(lookup), index=None)
    if selected:
        row = lookup[selected]
        if row["error"]:
            st.error(row["error"])
        log = PROJECT / "logs" / f"{selected}.log"
        if log.is_file():
            with st.expander("Run log"):
                with log.open("rb") as handle:
                    handle.seek(max(0, log.stat().st_size - 8000))
                    st.code(handle.read().decode(errors="replace"), language="text")


def runs_page(store, actor):
    st.title("Spark runs")
    st.caption("Start a demo batch and inspect its orchestration, Spark applications, and throughput.")
    active = any(job["status"] in {"queued", "running"} for job in store.jobs("replay"))
    launch_button("Run demo replay", "replay", actor, available=not active)
    run_activity(store)
    st.subheader("Spark applications")
    applications = [record for path in sorted((PROJECT / "spark-runs").glob("*")) if path.is_dir()
                    for record in read_spark_json(path)]
    if applications:
        display = [{"Run": row.get("operation"), "Application": row.get("application_id"),
                    "Master": row.get("master"), "Spark": row.get("spark_version"),
                    "Rows": row.get("rows"), "Seconds": row.get("seconds")} for row in applications]
        st.dataframe(pd.DataFrame(display), hide_index=True, width="stretch")
    benchmark_panel()


def audit_page(store, actor, role, names):
    st.title("Corrections and models")
    st.caption("Review decision history and compare a candidate built from approved demo corrections.")
    approved = store.approved()
    previous = store.jobs("retrain")
    active = any(job["status"] in {"queued", "running"} for job in previous)
    st.metric("Approved demo messages", len({row["message_id"] for row in approved}))
    if role == "Approver":
        launch_button("Train candidate", "retrain", actor, available=bool(approved) and not active)
    else:
        st.caption("Use the Approver role to launch candidate training.")
    if previous:
        jobs = {job["id"]: job for job in previous}
        candidate = st.selectbox("Candidate run", list(jobs), format_func=lambda key:
                                 f"{key} · {jobs[key]['status']}")
        job = jobs[candidate]
        if job["error"]:
            st.error(job["error"])
        if job["result"]:
            result = json.loads(job["result"])
            st.subheader(result["model_version"])
            st.caption(f"Compared with {result['incumbent']} on frozen validation · "
                       f"{result['corrections']} approved corrections")
            st.dataframe(pd.DataFrame(
                [{"Measure": field.replace("_", " ").capitalize(),
                  "Incumbent": values[0], "Candidate": values[1]}
                 for field, values in result["metrics"].items()]
            ).round(4), hide_index=True, width="stretch")
            corrections = json.loads(job["params"])["corrections"]
            st.dataframe(pd.DataFrame([
                {"Approval ID": row["approval_id"], "Ticket": row["message_id"], "Approved intent": names[row["label"]]}
                for row in corrections
            ]), hide_index=True, width="stretch")
    st.subheader("Decision history")
    history = store.decisions()
    if history:
        table = history_table(history, names)
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download decision history", table.to_csv(index=False), "review-history.csv", "text/csv")
    else:
        st.info("No routing decisions have been recorded.")


with st.sidebar:
    st.header("BANKING77")
    st.caption("Banking support review · Demo")
    page = st.radio("Workspace", ["Review queue", "Queue evaluation", "Spark runs", "Corrections and models"],
                    label_visibility="collapsed")
    st.divider()
    actor = st.text_input("Demo operator", value="Demo reviewer")
    role = st.segmented_control("Role", ["Reviewer", "Approver"], default="Reviewer")
    st.caption("Use different demo names for review and approval.")

if not (PROJECT / "policy.json").is_file():
    st.title("Banking support review")
    st.info("Prepare the development data and freeze the baseline queue policy to start.")
    st.stop()
policy = read_json(PROJECT / "policy.json")
names = [intent_name(name) for name in read_json(PROJECT / "dataset.json")["intents"]]
store = store_for(PROJECT)
if page == "Review queue":
    review_page(store, policy, names, actor, role)
elif page == "Queue evaluation":
    evaluation_page()
elif page == "Spark runs":
    runs_page(store, actor)
else:
    audit_page(store, actor, role, names)
