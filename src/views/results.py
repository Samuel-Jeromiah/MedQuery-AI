"""Page 3, Results: how often it's right, how fast, and what it costs.

Every number comes from evals/results/*.jsonl, through the same functions in evals/report.py that
write evals/results/summary.md, or from the spend ledger. Nothing here is typed in by hand.
"""
import statistics
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from agent.claude import Ledger, budget_usd
from ui import charts, components

ROOT = Path(__file__).resolve().parents[2]   # the repository, for evals/
if str(ROOT) not in sys.path:
    sys.path.insert(1, str(ROOT))
from evals import report  # noqa: E402

PURPOSES = {"eval": "Evaluation runs", "app": "Live questions: demos and checks",
            "pilot": "Pilot: 3 questions on 3 models", "phase3-check": "Checking the models (phase 3)",
            "router-dev": "Tuning the template check"}
NUMBER = st.column_config.NumberColumn


@st.cache_data(ttl=600, show_spinner=False)
def evaluation() -> dict | None:
    latest, first_router = report.load()
    if not latest:
        return None
    n = len(report.GOLD_SET)
    complete, questions = report.grid(latest, n)
    return {"n": n,
            "levels": {level: sum(g.difficulty == level for g in report.GOLD_SET) for level in report.LEVELS},
            "setups": report.setups(latest, n), "first_router": report.first_router_setups(first_router, n),
            "ladder": report.ladder(latest, n), "router": report.router_dev(), "routes": report.routes(latest, n),
            "grid_setups": [label for label, _, _ in complete], "grid": questions}


@st.cache_data(ttl=60, show_spinner=False)
def spend() -> dict[str, float]:
    return Ledger().by_purpose()


def joined(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def span(low: float, high: float, fmt: str = "{}") -> str:
    return fmt.format(low) if fmt.format(low) == fmt.format(high) else f"{fmt.format(low)} to {fmt.format(high)}"


def who(setups: list[dict]) -> str:
    """Sonnet 5.5 and Opus 5.5, one-pass and agent  ·  or  ·  Haiku 5.5 (agent)"""
    by_model: dict[str, list[str]] = {}
    for s in setups:
        by_model.setdefault(s["model_name"], []).append(s["mode_name"])
    if all(len(modes) == len(report.MODES) for modes in by_model.values()):
        return f"{joined(list(by_model))}, {joined([name for _, name in report.MODES])}"
    return joined([f"{name} ({joined(modes)})" for name, modes in by_model.items()])


def headline(ev: dict, spent: float | None, budget: float) -> None:
    setups, n = ev["setups"], ev["n"]
    top, low = max(s["right"] for s in setups), min(s["right"] for s in setups)
    perfect = sorted((s for s in setups if s["right"] == n), key=lambda s: s["cost"])
    cheapest = perfect[0] if perfect else min(setups, key=lambda s: s["cost"])
    components.tiles([
        ("Best score", f"{top}/{n}", who([s for s in setups if s["right"] == top])),
        ("Lowest score", f"{low}/{n}", who([s for s in setups if s["right"] == low])),
        ("Cheapest perfect setup" if perfect else "Cheapest setup", f"${cheapest['cost']:.4f}",
         f"per question: {cheapest['model_name']}, {cheapest['mode_name']}"),
        ("Claude spend to date", f"${spent:.2f}" if spent is not None else "n/a",
         f"of a ${budget:.0f} budget: building, testing, this evaluation and the demos"),
    ])
    lv = ev["levels"]
    st.markdown(f"**How it was measured.** {n} gold questions ({lv['easy']} easy, {lv['medium']} medium, "
                f"{lv['hard']} hard) that the agent never sees. An answer is right when its result rows match "
                "the rows of a hand-written gold query; row order, column names and extra columns don't matter. "
                "For each setup, its latest answer to each question counts.")


def models_and_setups(ev: dict) -> None:
    setups, n = ev["setups"], ev["n"]
    st.header("Models and setups", anchor=False)
    st.markdown("Each model answered every question two ways. **One-pass:** one Claude call writes the SQL, given "
                "the schema, PubMed's naming rules and the 5 closest solved examples. **Agent:** the full agent, "
                "with tested templates first, then a supervisor with 12 tools.")
    table = pd.DataFrame([{"Setup": f"{s['model_name']}, {s['mode_name']}", "Right": f"{s['right']}/{n}",
                           **{lv.capitalize(): f"{s['by_level'][lv][0]}/{s['by_level'][lv][1]}" for lv in report.LEVELS},
                           "Cost per question": s["cost"], "Median time": s["seconds"], "Claude calls": s["calls"]}
                          for s in setups])
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Cost per question": NUMBER(format="$%.4f"), "Median time": NUMBER(format="%.1f s"),
                                "Claude calls": NUMBER(format="%.1f")})
    bars = pd.DataFrame([{"model": s["model_name"], "setup": s["mode_name"].capitalize(),
                          "cost": s["cost"], "cost_label": f"${s['cost']:.4f}",
                          "seconds": s["seconds"], "seconds_label": f"{s['seconds']:.1f} s"} for s in setups])
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Cost per question**")
        st.altair_chart(charts.grouped_bars(bars, value="cost", label="cost_label", title="US dollars per question",
                                            axis_format="$.3f"), width="stretch",
                        alt="Bar chart of the cost per question for each model, one-pass and agent. "
                            "The table above has the same numbers.")
    with right:
        st.markdown("**Median time per question**")
        st.altair_chart(charts.grouped_bars(bars, value="seconds", label="seconds_label", title="seconds",
                                            axis_format="d"), width="stretch",
                        alt="Bar chart of the median seconds per question for each model, one-pass and agent. "
                            "The table above has the same numbers.")


def ladder(ev: dict) -> None:
    st.header("What each step adds", anchor=False)
    st.markdown("The ladder, on Haiku 5.5: each step gives the SQL writer one more thing than the step before it.")
    table = pd.DataFrame([{"Step": i, "The SQL writer gets": s["what"], "Right": f"{s['right']}/{s['n']}",
                           "Cost for all 20": s["cost"]} for i, s in enumerate(ev["ladder"], start=1)])
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Step": NUMBER(width="small"), "The SQL writer gets": st.column_config.TextColumn(width="large"),
                                "Cost for all 20": NUMBER(format="$%.3f")})


def router_fix(ev: dict) -> None:
    dev, n = ev["router"], ev["n"]
    first = next((s for s in ev["first_router"] if s["model"] == "haiku"), None)
    now = next((s for s in ev["setups"] if s["model"] == "haiku" and s["mode"] == "agent"), None)
    items = []
    if 1 in dev and len(dev) > 1:
        (a1, b1, c1, d1), (a2, b2, c2, d2) = dev[1], dev[max(dev)]
        items += [("Shape traps (practice)", f"{c1}/{d1} → {c2}/{d2}", "questions written to fool the check"),
                  ("Other practice questions", f"{a1}/{b1} → {a2}/{b2}", "nothing that worked before broke")]
    if first and now:
        items.append(("Haiku agent, gold set", f"{first['right']}/{n} → {now['right']}/{n}",
                      "the same 20 questions, before and after"))
    if not items:
        return
    st.header("The fix that mattered", anchor=False)
    st.markdown("The first template check matched templates by the words in a question, so a question could get a "
                "template of the wrong shape. Version 2 checks the question's shape first, then checks that the "
                "result really answers the question. It was tuned on practice questions only, never the gold set.")
    components.tiles(items)


def how_the_agent_answered(ev: dict) -> None:
    st.header("How the agent answered", anchor=False)
    table = pd.DataFrame([{"Model": r["model_name"], "Answered by a template": r["template"],
                           "Expected template used": f"{r['expected_used']}/{r['expected']}",
                           "Template used where none fit": r["unexpected"],
                           "SQL runs per agent question": r["sql_runs"], "Clarifying questions": r["clarified"]}
                          for r in ev["routes"]])
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"SQL runs per agent question": NUMBER(format="%.1f")})
    if ev["routes"]:
        st.caption(f"{ev['routes'][0]['expected']} of the {ev['n']} questions have a tested template that fits; "
                   "the others need SQL written for them.")
    with st.expander("Question by question"):
        grid = pd.DataFrame([{"Q": q["id"], "Level": q["level"], "Question": q["question"],
                              **{label: "✓" if ok else "✗" for label, ok in zip(ev["grid_setups"], q["right"])}}
                             for q in ev["grid"]])
        st.dataframe(grid, hide_index=True, width="stretch",
                     column_config={"Question": st.column_config.TextColumn(width="large")})
        st.caption("H, S and O are Haiku, Sonnet and Opus; 1pass is one-pass.")


def what_it_cost(by_purpose: dict[str, float] | None, budget: float) -> None:
    st.header("What it cost", anchor=False)
    if not by_purpose:
        st.info("The spend ledger can't be read right now.", icon=":material/cloud_off:")
        return
    spent = sum(by_purpose.values())
    st.progress(min(spent / budget, 1.0), text=f"${spent:.2f} of the ${budget:.0f} budget used")
    costs = pd.DataFrame([{"name": PURPOSES.get(purpose, purpose), "cost": cost, "label": f"${cost:.2f}"}
                          for purpose, cost in by_purpose.items()])
    st.altair_chart(charts.ranked_bars(costs, value="cost", label="label", title="US dollars", axis_format="$.2f"),
                    width="stretch", alt="Bar chart of Claude spend by purpose, largest first, each bar labeled.")
    st.caption("From the spend ledger: every Claude call made so far, priced from the response's own token "
               "counts. A call that could take the total past the budget is refused before it is made.")


def lessons(ev: dict, spent: float | None, budget: float) -> None:
    setups, n = ev["setups"], ev["n"]
    one = {s["model"]: s for s in setups if s["mode"] == "one_pass"}
    agent = {s["model"]: s for s in setups if s["mode"] == "agent"}
    both = [m for m in one if m in agent]
    points = []
    if both:
        ratios = [agent[m]["cost"] / one[m]["cost"] for m in both]
        points.append(
            "**Precise questions don't need an agent.** One Claude call, given the schema, PubMed's naming rules "
            "and the 5 closest solved examples, scored "
            f"{span(min(one[m]['right'] for m in both), max(one[m]['right'] for m in both))} of {n} on every model. "
            f"The agent costs {span(min(ratios), max(ratios), '{:.1f}')} times as much and takes about "
            f"{statistics.mean(agent[m]['seconds'] for m in both):.0f} s instead of "
            f"{statistics.mean(one[m]['seconds'] for m in both):.0f} s. It earns that on follow-ups, unclear "
            "questions (\"which Wang?\"), retries and memory.")
    dev = ev["router"]
    first = next((s for s in ev["first_router"] if s["model"] == "haiku"), None)
    if first and "haiku" in agent and 1 in dev and len(dev) > 1:
        points.append(
            "**Check a question's shape, not just its topic.** Checking the shape first, then checking the answer, "
            f"lifted Haiku's agent from {first['right']} to {agent['haiku']['right']} of {n}, and the practice "
            f"shape traps from {dev[1][2]} to {dev[max(dev)][2]} of {dev[1][3]}.")
    haiku_cols = [i for i, label in enumerate(ev["grid_setups"]) if label.startswith("H-")]
    misses = [q["id"] for q in ev["grid"] if not all(q["right"][i] for i in haiku_cols)] if haiku_cols else []
    points.append("**Tune on practice questions, never the test.** Every fix was measured on practice questions only."
                  + (f" Haiku's remaining miss ({joined(misses)}) was left alone: a fix aimed at one question would "
                     "fit the test instead of improving the agent." if misses else ""))
    if spent is not None:
        points.append("**Meter every call.** All Claude calls go through one ledger with a hard budget. Everything, "
                      f"from building and testing to this evaluation and the demos, has used ${spent:.2f} "
                      f"of ${budget:.0f}.")
    st.header("What we learned", anchor=False)
    st.markdown("\n".join(f"- {p}" for p in points))


ev = evaluation()
try:
    by_purpose = spend()
except Exception:
    by_purpose = None
budget = budget_usd()
spent = sum(by_purpose.values()) if by_purpose else None

with components.page():
    components.header(3, "Results", "How often it's right, how fast, and what it costs, measured on 20 gold questions.")
    if ev is None:
        st.info("No evaluation results yet: run evals/run_eval.py, then come back.", icon=":material/hourglass_empty:")
    else:
        headline(ev, spent, budget)
        for section in (models_and_setups, ladder, router_fix, how_the_agent_answered):
            st.space("medium")
            section(ev)
        st.space("medium")
        what_it_cost(by_purpose, budget)
        st.space("medium")
        lessons(ev, spent, budget)
    st.space("small")
    if st.button("Back to the start: Overview", icon=":material/arrow_back:", key="back_to_overview"):
        st.switch_page("views/overview.py")
