"""Interactive review, evaluation, and candidate training for BANKING77."""
from hashlib import sha256
import json
import os

import altair as alt
import pandas as pd
import streamlit as st

from banking77.paths import ROOT
from banking77.review.review_store import (
    APPROVAL_CONFIRMATION, DECISION_REASONS, NOTES_LIMIT, available_actions, intent_options, same_operator,
)
from banking77.review.workflow import launch, project_path, store_for

PROJECT = project_path()
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / "mpl"))

from banking77.evaluation.evaluate import add_scores, read_json, read_spark_json, select_queue

ACTIONS = {"confirm": "Confirmed", "escalate": "Escalated", "propose": "Awaiting approval",
           "approve": "Approved", "reject": "Declined", "pending": "Unreviewed"}
DECISION_LABELS = {
    "confirm": "Confirm route", "escalate": "Escalate", "propose": "Suggest correction",
    "approve": "Approve", "reject": "Decline", "adjust": "Adjust",
}
DECISION_HELP = {
    "confirm": "Keep the predicted intent.",
    "escalate": "Flag the ticket for further review.",
    "propose": "Send a different intent for approval.",
    "approve": "Accept the proposed intent.",
    "reject": "Return the ticket to the reviewer queue.",
    "adjust": "Send a revised intent for another approver to review.",
}

st.set_page_config(page_title="Banking support review", layout="wide")
st.markdown("""
<style>
    .block-container {max-width: 82rem; padding-top: 2.4rem;}
    [data-testid="stMetric"] {background: #eef3f6; border: 1px solid #dce6ed;
        border-radius: 0.55rem; padding: 0.85rem 1rem;}
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top: 1rem;}
</style>
""", unsafe_allow_html=True)


def launch_button(label, kind, actor, available=True, retry_of=None):
    if st.button(label, type="primary", disabled=not actor.strip() or not available):
        try:
            job_id = launch(PROJECT, kind, actor, retry_of=retry_of)
        except (ValueError, OSError) as error:
            st.error(str(error))
        else:
            st.success(f"Queued job {job_id}.")
            return job_id
    return None


def intent_name(raw):
    return raw.replace("_", " ").replace("?", "").capitalize()


def history_table(history, names):
    return pd.DataFrame([
        {"Decision ID": row["id"], "Proposal ID": row["proposal_id"],
         "Action": "Adjusted proposal" if row["action"] == "propose" and row["proposal_id"] is not None
         else ACTIONS[row["action"]],
         "Operator": row["actor"], "Batch": row["batch_id"], "Ticket": row["message_id"],
         "Prediction event": row["event_id"], "Model prediction": names[row["predicted_label"]],
         "Intent in decision": names[row["corrected_label"]] if row["corrected_label"] is not None else "",
         "Review scope": (row["review_scope"] or "Legacy").replace("_", " ").capitalize(),
         "Reason": row["reason"], "Notes": row["notes"], "Model": row["model_version"], "Time (UTC)": row["created_at"]}
        for row in history
    ])


def record_decision(store, event, actor, role, choices, names, next_event=None, proposal=None):
    event_id = event["event_id"]
    revision = proposal["id"] if proposal else event["status"]
    key = f"decision-{event_id}-{revision}-{role}"
    if not actor.strip():
        st.info("Enter your demo operator name in the sidebar to make a decision.")
        return
    if proposal and same_operator(actor, proposal["actor"]):
        st.info("Ask a different demo operator to decide on this proposal. Enter their name in the sidebar.")
        return
    choice = st.radio("Decision (required)", choices, index=None, format_func=DECISION_LABELS.get,
                      horizontal=True, key=key)
    if choice is None:
        return
    st.caption(DECISION_HELP[choice])
    with st.form(f"{key}-{choice}"):
        corrected = None
        if choice in {"propose", "adjust"}:
            proposal_label = proposal["corrected_label"] if proposal else None
            corrected = st.selectbox("Corrected intent (required)",
                                     intent_options(event["predicted_label"], proposal_label),
                                     index=None, format_func=names.__getitem__, placeholder="Choose an intent")
        if choice == "approve":
            confirmed = st.checkbox(f"{APPROVAL_CONFIRMATION} (required)")
            reason = APPROVAL_CONFIRMATION if confirmed else None
        else:
            reason = st.selectbox("Reason (required)", DECISION_REASONS[choice], index=None,
                                  placeholder="Choose a reason")
        notes = st.text_input(f"Notes (optional, up to {NOTES_LIMIT} characters)", max_chars=NOTES_LIMIT)
        save, advance = st.columns(2)
        with save:
            submitted = st.form_submit_button("Save decision")
        with advance:
            saved_and_next = st.form_submit_button("Save and next", type="primary",
                                                   disabled=next_event is None)
        if submitted or saved_and_next:
            try:
                # On rerun the form key changes if the displayed proposal was replaced.
                store.record(event_id, choice, actor, reason, corrected, proposal["id"] if proposal else None,
                             role=role, notes=notes)
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state["decision_saved"] = "Adjustment sent for approval" if choice == "adjust" else ACTIONS[choice]
                if saved_and_next:
                    st.session_state["active_ticket"] = next_event
                st.rerun()


@st.fragment(run_every="3s")
def replay_status(store, actor):
    jobs = store.jobs("replay")
    running = any(job["status"] in {"queued", "running"} for job in jobs)
    if jobs:
        latest = jobs[0]
        status = latest["status"]
        if status == "completed":
            if st.session_state.get("replay_in_progress") == latest["id"]:
                st.session_state.pop("replay_in_progress")
                st.session_state["preferred_batch"] = latest["id"]
                st.rerun()
            result = json.loads(latest["result"])
            st.caption(f"Latest replay {latest['id']} · {result['rows']} scored")
        elif status == "failed":
            st.error(f"Replay {latest['id']} failed. {latest['error'] or 'See Spark runs for the log.'}")
        else:
            st.info(f"Replay {latest['id']} · {status.capitalize()}")
    retry = jobs and jobs[0]["status"] == "failed"
    job_id = launch_button("Retry failed replay" if retry else "Run demo replay", "replay", actor,
                           available=not running, retry_of=jobs[0]["id"] if retry else None)
    if job_id:
        st.session_state["replay_in_progress"] = job_id
        st.rerun()


def load_batch(store, batch_id, current_policy, names):
    predictions = pd.read_parquet(PROJECT / "runs" / batch_id / "predictions")
    snapshot = store.batch_snapshot(batch_id)
    policy = snapshot["policy"] if snapshot else current_policy
    frame = add_scores(predictions, policy)
    if snapshot:
        entries = pd.DataFrame(snapshot["queue"], columns=["event_id", "queue_position", "queue_reason"])
    else:
        queue = select_queue(frame, policy, "Security-aware", policy["review_budget"], policy["seeds"][0])
        entries = queue[["event_id", "queue_position", "queue_reason"]]
    frame = frame.merge(entries, on="event_id", how="left", validate="one_to_one")
    frame["status"] = frame["event_id"].map(store.batch_states(batch_id))
    frame["intent"] = frame["predicted_label"].map(dict(enumerate(names)))
    frame["batch_id"] = batch_id
    return frame.sort_values(["queue_position", "event_id"], na_position="last"), snapshot, policy


def ticket_details(store, event, names, role, actor, policy, next_event):
    details, decision = st.columns([3, 2], gap="large")
    event_id = event["event_id"]
    history = store.decisions(event_id)
    latest = history[0] if history else None
    current = latest["action"] if latest else "pending"
    proposal = next((row for row in history if row["action"] == "propose"), None)
    pending = proposal if current == "propose" else None
    with details:
        st.subheader("Ticket details")
        st.text(event["text"])
        st.caption(f"{event['message_id']} · batch {event['batch_id']} · {event['model_version']} · {ACTIONS[current]}")
        prediction = names[event["predicted_label"]]
        st.write(f"**Model prediction** · {prediction} ({event['confidence']:.1%})")
        alternatives = pd.DataFrame({
            "Intent": [names[index] for index in event["top_labels"]],
            "Model score": [f"{value:.1%}" for value in event["top_probabilities"]],
            "Priority category": ["Priority" if int(index) in policy["priority_labels"] else "Routine"
                                  for index in event["top_labels"]],
        })
        st.dataframe(alternatives, hide_index=True, width="stretch", height=142)
        st.caption("The review policy defines which intent categories count as priority.")
        queue_reason = event["queue_reason"]
        if isinstance(queue_reason, str):
            st.markdown("**Why this ticket was queued**")
            rank = int(event["queue_position"])
            if queue_reason == "Exploration draw":
                st.write(f"Review slot **{rank}**. This ticket came from the random sample of routine tickets.")
            else:
                priority_count = len(policy["priority_labels"])
                st.write(f"**Rank {rank}** among routine tickets. The queue favors smaller gaps between the top two "
                         f"scores and higher combined scores for priority intents.")
                st.caption(f"Top two score gap {100 * event['margin']:.2f} percentage points. "
                           f"Combined score for all {priority_count} priority intents {event['priority_mass']:.1%}.")
        elif event["eligible"]:
            st.caption("Review queue status · Below the cutoff for this batch.")
        else:
            st.caption("Review queue status · Already routed to a priority category.")
    with decision:
        st.subheader("Routing decision")
        if pending and role == "Approver":
            viewed = st.session_state.get("shown_proposal")
            if viewed and viewed[0] == event_id and viewed[1] != pending["id"]:
                st.warning("This proposal changed. Review the replacement before deciding.")
            st.session_state["shown_proposal"] = (event_id, pending["id"])
        proposal_label = "Revised proposed intent" if proposal and proposal["proposal_id"] is not None else "Reviewer’s proposed intent"
        proposed_intent = names[proposal["corrected_label"]] if proposal else "None recorded"
        st.write(f"**{proposal_label}** · {proposed_intent}")
        if proposal:
            st.caption(f"{'Proposed' if pending else 'Last proposed'} by {proposal['actor']} · {proposal['reason']}")
            if proposal["notes"]:
                st.caption(f"Proposal notes · {proposal['notes']}")
        approved_intent = "Awaiting approval" if pending else "None recorded"
        if current == "approve":
            approved_intent = names[latest["corrected_label"]]
        st.write(f"**Approved intent** · {approved_intent}")
        choices = available_actions(role, current)
        if choices:
            record_decision(store, event, actor, role, choices, names, next_event, pending)
    if history:
        with st.expander("Ticket decision history", expanded=True):
            st.dataframe(history_table(history, names), hide_index=True, width="stretch")


def review_page(store, policy, names, actor, role):
    st.title("Review queue")
    if message := st.session_state.pop("decision_saved", None):
        st.success(f"Decision saved · {message}")
    replay_status(store, actor)
    complete = {job["id"]: job for job in store.jobs("replay") if job["status"] == "completed"}
    if not complete:
        st.info("Start a demo replay to populate the queue.")
        return
    pending = store.pending_approvals()
    views = ["Awaiting approval", "Selected for review", "All tickets"] if role == "Approver" else [
        "Needs review", "Selected for review", "All tickets"]
    mode = st.radio("Ticket view", views, horizontal=True, key=f"view-{role}")
    snapshots = {}
    policies = {}
    if mode == "Awaiting approval":
        if not pending:
            st.info("No proposals are awaiting approval.")
            return
        frames = []
        for batch_id in dict.fromkeys(row["batch_id"] for row in pending):
            frame, snapshots[batch_id], policies[batch_id] = load_batch(store, batch_id, policy, names)
            frames.append(frame)
        order = {row["event_id"]: index for index, row in enumerate(pending)}
        visible = pd.concat(frames, ignore_index=True)
        visible = visible.loc[visible["event_id"].isin(order)].sort_values("event_id", key=lambda ids: ids.map(order))
        st.caption(f"{len(visible)} proposals across {len(frames)} batches · oldest first")
    else:
        preferred = st.session_state.pop("preferred_batch", None)
        if preferred in complete:
            st.session_state["batch"] = preferred
        batch = st.selectbox("Scored batch", list(complete), key="batch", format_func=lambda item:
                             f"{item} · {complete[item]['created_at'][:16].replace('T', ' ')} UTC")
        frame, snapshots[batch], policies[batch] = load_batch(store, batch, policy, names)
        total, queued, awaiting = st.columns(3)
        total.metric("Scored tickets", len(frame))
        queued.metric("Review slots", int(frame["queue_position"].notna().sum()))
        awaiting.metric("Awaiting approval", int(frame["status"].eq("propose").sum()))
        visible = frame if mode == "All tickets" else frame.loc[frame["queue_position"].notna()]
        if mode == "Needs review":
            visible = visible.loc[visible["status"].map(lambda state: bool(available_actions(role, state)))]

    intent, status = st.columns(2)
    with intent:
        accepted = st.multiselect("Predicted intents", sorted(names), key="filter-intents")
    with status:
        states = st.multiselect("Review status", list(ACTIONS), format_func=ACTIONS.get, key="filter-status")
    if accepted:
        visible = visible.loc[visible["intent"].isin(accepted)]
    if states:
        visible = visible.loc[visible["status"].isin(states)]
    if visible.empty:
        st.info("No tickets match this view. Change the view or clear filters to see other tickets.")
        return
    table = visible.assign(
        confidence=(visible["confidence"] * 100).map("{:.1f}%".format),
        status=visible["status"].map(ACTIONS),
        queue_position=visible["queue_position"].astype("Int64"),
    )
    records = {row["event_id"]: row for row in visible.to_dict("records")}
    ids = list(records)
    if st.session_state.get("active_ticket") not in records:
        st.session_state["active_ticket"] = ids[0]
    # Use a different selection widget when the visible rows or their ordering change.
    table_key = "tickets-" + sha256("|".join(ids).encode()).hexdigest()[:16]

    def open_selected():
        selected = st.session_state[table_key]["selection"]["rows"]
        if selected:
            st.session_state["active_ticket"] = ids[selected[0]]

    st.dataframe(
        table[["queue_position", "batch_id", "message_id", "text", "intent", "confidence", "status"]].rename(
            columns={"queue_position": "Rank", "batch_id": "Batch", "message_id": "Ticket",
                     "text": "Message", "intent": "Predicted intent", "confidence": "Top score", "status": "Status"}),
        hide_index=True, width="stretch", height=min(302, len(visible) * 36 + 38),
        key=table_key, on_select=open_selected, selection_mode="single-row",
    )
    event_id = st.session_state["active_ticket"]
    event = records[event_id]
    batch_id = event["batch_id"]
    snapshot = snapshots[batch_id]
    if snapshot:
        with st.expander("Batch provenance"):
            st.write(f"Model {snapshot['model_version']} · policy {snapshot['policy']['policy_version']} · "
                     f"budget {snapshot['budget']:.0%} · seed {snapshot['seed']}")
            st.code(f"Dataset manifest SHA-256 {snapshot['dataset_manifest_sha256']}\n"
                    f"Demo inbox SHA-256 {snapshot['demo_sha256']}\n"
                    f"Policy SHA-256 {snapshot['policy_sha256']}")
    else:
        st.caption("Legacy batch. The displayed queue is reconstructed using the current policy.")
    own_proposals = {row["event_id"] for row in pending if same_operator(actor, row["proposal_actor"])}
    remaining = [key for key in ids if key != event_id and key not in own_proposals
                 and available_actions(role, records[key]["status"])]
    next_event = next((key for key in ids[ids.index(event_id) + 1:] if key in remaining),
                      remaining[0] if remaining else None)
    ticket_details(store, event, names, role, actor, policies[batch_id], next_event)


def evaluation_page():
    st.title("Queue evaluation")
    expanded = ROOT / "docs/expanded-results.json"
    if expanded.is_file() and st.radio("Experiment", ["Original Banking77", "Expanded holdout"],
                                       horizontal=True) == "Expanded holdout":
        report = read_json(expanded)["test"]
        st.caption("Both models were measured on the same frozen holdout with a shared 10% review budget.")
        cohort = st.selectbox("Cohort", ["All messages", "Original", "Synthetic"])
        rows = []
        for label in ("incumbent", "candidate"):
            result = report[label]
            row = result["overall"] if cohort == "All messages" else result["by_origin"][cohort.lower()]
            rows.append({"Model": (report["selection"]["incumbent_policy"]["model_version"] if label == "incumbent"
                                   else report["selection"]["version"]),
                         "Messages": row["rows"], "Intent support": row["supported_intents"],
                         "Macro-F1": row["macro_f1"], "Priority misses before review": row["priority_misses_before_review"],
                         "Caught per 100 reviews": row["priority_misses_caught_per_100_reviews"],
                         "Remaining per 1,000": row["priority_misses_remaining_per_1000"],
                         "Routine routed to priority": row["routine_routed_to_priority"]})
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        st.info(report["deployment_assessment"])
        return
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
        ("Spark local, expanded data", "benchmark-expanded-local"),
        ("AWS EMR / S3, expanded data", "benchmark-expanded-aws"),
    ) if (metrics / folder).is_dir()}
    published = ROOT / "docs/expanded-results.json"
    if published.is_file():
        options.setdefault("Spark local, expanded data", published)
    st.subheader("Parquet layout benchmark")
    if not options:
        st.info("Benchmark results will appear here after scoring.")
        return
    label = st.selectbox("Benchmark environment", list(options))
    if len(options) == 1 and label == "Spark standalone":
        st.caption("Two workers on one host. AWS EMR / S3 measurements are pending.")
    path = options[label]
    frame = pd.DataFrame(read_json(path)["benchmark"]["trials"] if path.is_file() else read_spark_json(path))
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


@st.fragment(run_every="4s")
def candidate_panel(store, actor, role, names):
    approved = store.approved()
    previous = store.jobs("retrain")
    active = any(job["status"] in {"queued", "running"} for job in previous)
    st.metric("Approved demo messages", len({row["message_id"] for row in approved}))
    if role == "Approver":
        if launch_button("Train candidate", "retrain", actor, available=bool(approved) and not active):
            st.rerun()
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
                {"Approval ID": row["approval_id"], "Proposal ID": row.get("proposal_id"),
                 "Batch": row.get("batch_id"), "Ticket": row["message_id"], "Approved intent": names[row["label"]]}
                for row in corrections
            ]), hide_index=True, width="stretch")


def audit_page(store, actor, role, names):
    st.title("Corrections and models")
    st.caption("Review decision history and compare a candidate built from approved demo corrections.")
    candidate_panel(store, actor, role, names)
    st.subheader("Decision history")
    history = store.decisions()
    if history:
        table = history_table(history, names)
        query = st.text_input("Find a ticket, batch, or operator")
        if query.strip():
            searchable = table[["Ticket", "Batch", "Operator"]].agg(" ".join, axis=1)
            table = table.loc[searchable.str.contains(query.strip(), case=False, regex=False)]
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
    role = st.segmented_control("Role", ["Reviewer", "Approver"], default="Reviewer")
    operator_key = f"operator-{role}"
    saved_operator = f"saved-{operator_key}"

    def remember_operator():
        st.session_state[saved_operator] = st.session_state[operator_key]

    actor = st.text_input("Demo operator (required)", key=operator_key, on_change=remember_operator,
                          value=st.session_state.get(saved_operator, f"Demo {role.lower()}"))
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
