"""Offline: the Overview page's architecture diagram and clickable flows. The agent's flow must match
the real agent graph, so the picture can't drift from the code."""
import re
from html import escape

from agent.graph import build_graph
from ui import architecture, flows


def test_the_agent_flow_has_exactly_the_agent_graphs_edges():
    graph = build_graph().get_graph()
    ends = {"__start__": "question", "__end__": "answer"}
    real = {(ends.get(e.source, e.source), ends.get(e.target, e.target)) for e in graph.edges}
    assert set(flows.AGENT_EDGES) == real


def test_the_agent_flow_draws_every_agent_node():
    rows, nodes = flows.agent_question()
    drawn = {item for _, items in rows for item in items if item in nodes}
    real = {n for n in build_graph().get_graph().nodes if not n.startswith("__")}
    assert real | {"question", "answer"} == drawn == set(nodes)


def test_every_step_in_the_flows_is_drawn_once_and_explained():
    for rows, nodes in (flows.free_question(), flows.agent_question()):
        drawn = [item for _, items in rows for item in items if item in nodes]
        assert sorted(drawn) == sorted(nodes)
        assert all(node.details.strip() for node in nodes.values())


def test_every_part_of_the_system_is_drawn_once_with_its_facts():
    lanes, nodes = flows.system(27597)
    drawn = [part for lane in lanes for part in lane.parts(nodes)]
    assert sorted(drawn) == sorted(nodes)
    assert all(node.details.strip() and node.short.strip() for node in nodes.values())


def test_every_lane_is_a_well_formed_grid():
    lanes, nodes = flows.system(27597)
    for lane in lanes:
        grid = lane.grid
        assert len({len(row) for row in grid}) == 1 and len(grid[0]) % 2 == 1, lane.label
        for r, row in enumerate(grid):
            for c, cell in enumerate(row):
                if not cell:
                    continue
                if cell in nodes:
                    assert c % 2 == 0, (lane.label, cell)                 # parts in the even columns
                    continue
                glyph = cell.split(" ")[0]
                if glyph in flows.ACROSS:                                  # between two parts in its row
                    assert c % 2 == 1 and grid[r][c - 1] in nodes and grid[r][c + 1] in nodes, (lane.label, r, c)
                else:                                                      # between two parts in its column
                    assert glyph in flows.UP_DOWN and c % 2 == 0, (lane.label, cell)
                    assert grid[r - 1][c] in nodes and grid[r + 1][c] in nodes, (lane.label, r, c)


def _joins(lane, nodes) -> set[tuple[str, str, str]]:
    grid, out = lane.grid, set()
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            if cell and cell not in nodes:
                glyph = cell.split(" ")[0]
                a, b = (grid[r][c - 1], grid[r][c + 1]) if glyph in flows.ACROSS else (grid[r - 1][c], grid[r + 1][c])
                out.add((a, glyph, b))
    return out


def test_the_system_is_the_full_original_architecture():
    lanes, nodes = flows.system(27597)
    assert [lane.label for lane in lanes] == ["Data pipeline", "UI and agent", "Evaluation"]
    pipeline, app, evaluation = lanes
    assert _joins(pipeline, nodes) == {("pubmed", "→", "etl"), ("etl", "→", "postgres")}
    assert _joins(app, nodes) == {
        ("app", "→", "router"), ("router", "→", "safety"), ("safety", "→", "readonly"),
        ("readonly", "→", "answer"),                                   # the question's path
        ("app", "↓", "browse"),                                        # Browse: fixed SQL, no model
        ("memory", "⇅", "router"),                                     # templates found by meaning
        ("router", "↓", "supervisor"), ("supervisor", "⇄", "tools"),   # none fits: the supervisor
        ("tools", "→", "writer"), ("safety", "↑", "tools"),            # generate_sql, execute_sql
        ("supervisor", "⇅", "claude"), ("claude", "→", "ledger"),      # every call priced
        ("answer", "↓", "telemetry"),
    }
    assert "→ fits" in app.grid[app.main] and "↓ none fits" in app.grid[app.main + 1]
    assert _joins(evaluation, nodes) == {("gold", "→", "runner"), ("runner", "→", "score"),
                                         ("score", "→", "results")}
    assert "free" not in nodes      # how the demo runs without the API is a note, not the architecture


def test_the_system_shows_the_live_article_count():
    assert "27,597 articles" in flows.system(27597)[1]["postgres"].details
    assert "all the articles" in flows.system(None)[1]["postgres"].details


def test_the_diagram_draws_every_part_where_its_grid_says():
    lanes, nodes = flows.system(27597)
    html = architecture.html(lanes, nodes)
    assert html.count("<section") == len(lanes)
    for node in nodes.values():
        assert escape(node.title) in html and escape(node.short) in html
    assert "<code>medquery_ro</code>" in html and "<b>Ask</b>" in html   # the details' markdown, as HTML
    assert "<script" not in html
    # the supervisor sits under the router (column 3, row 5) and hangs from it on a phone
    assert ('style="grid-column: 3; grid-row: 5"><span class="mq-hook" aria-hidden="true">↳</span>'
            '<label class="mq-box mq-key"><input type="radio" class="mq-pick" name="mq-lane-2" '
            'value="supervisor" aria-label="Supervisor: when none fits, Claude picks the tools">') in html
    pipeline = html.split('aria-label="Data pipeline"')[1].split("</section>")[0]
    assert pipeline.count("grid-row: 1") == 5 and "grid-row: 2" not in pipeline   # one row


def _sections(html: str, lanes) -> list[str]:
    return [html.split(f'<section class="mq-lane" aria-label="{escape(lane.label)}">')[1].split("</section>")[0]
            for lane in lanes]


def test_a_click_on_a_part_shows_its_text_in_the_panel_under_its_lane():
    lanes, nodes = flows.system(27597)
    html = architecture.html(lanes, nodes)
    assert "<details" not in html and "mq-more" not in architecture.CSS + html     # no + or − to open
    sections = _sections(html, lanes)
    for number, (lane, section) in enumerate(zip(lanes, sections), start=1):
        keys = lane.parts(nodes)
        # each part is one choice in its lane's group: a click on the part chooses it
        assert section.count("<label") == section.count('class="mq-pick"') == len(keys)
        assert section.count(f'name="mq-lane-{number}"') == len(keys)
        # the lane's panel holds every part's text, and one rule per part shows the chosen one's
        panel = section.split('<div class="mq-panel" aria-live="polite">')[1]
        for key in keys:
            assert panel.count(f'class="mq-pd mq-pd-{key}"') == 1
            assert f'.mq-lane:has(.mq-pick[value="{key}"]:checked) .mq-pd-{key} {{ visibility: visible; }}' in html
    # each lane starts on its first part, so its panel is never empty
    assert [re.findall(r'value="([^"]+)" checked', s) for s in sections] == [["pubmed"], ["app"], ["gold"]]


def test_on_a_phone_each_part_hangs_under_what_it_is_joined_to():
    lanes, nodes = flows.system(27597)
    app = lanes[1]
    parts = [(app.grid[r][c], level) for (r, c), level in architecture.order(app, nodes)
             if app.grid[r][c] in nodes]
    assert parts == [("app", 0), ("browse", 1), ("router", 0), ("memory", 1), ("supervisor", 1),
                     ("tools", 2), ("writer", 3), ("claude", 2), ("ledger", 3), ("safety", 0),
                     ("readonly", 0), ("answer", 0), ("telemetry", 1)]


def test_diagram_text_is_escaped():
    node = flows.Node("A <b>", ":material/public:", "x < y & `z`", "short <i>")
    html = architecture.html([flows.Lane("Lane <l>", "note & more", (("n",),))], {"n": node})
    assert "A &lt;b&gt;" in html and "short &lt;i&gt;" in html and "x &lt; y &amp; <code>z</code>" in html
    assert "Lane &lt;l&gt;" in html and "note &amp; more" in html
    assert 'aria-label="A &lt;b&gt;: short &lt;i&gt;"' in html
