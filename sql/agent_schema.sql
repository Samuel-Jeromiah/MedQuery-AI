-- The agent's own tables, kept apart from the PubMed data in their own schema.
-- scripts/setup_agent_db.py runs this file (it is safe to run again), then
-- creates the read-only user medquery_ro, which can read only the 6 PubMed
-- tables in public. Only the owner can use the agent schema.
-- Keep semicolons and colons out of comments and strings here, because the
-- script splits the file on semicolons.

CREATE SCHEMA IF NOT EXISTS agent;
REVOKE ALL ON SCHEMA agent FROM PUBLIC;

-- One row per question asked in the app or in the eval.
CREATE TABLE IF NOT EXISTS agent.telemetry (
    id             BIGSERIAL PRIMARY KEY,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    run_id         TEXT,
    user_id        TEXT,
    thread_id      TEXT,
    question       TEXT NOT NULL,
    route          TEXT,
    model          TEXT,
    final_sql      TEXT,
    ok             BOOLEAN,
    error          TEXT,
    row_count      INTEGER,
    sql_tries      INTEGER,
    llm_calls      INTEGER,
    input_tokens   INTEGER,
    output_tokens  INTEGER,
    cost_usd       NUMERIC(10, 6),
    seconds        REAL,
    feedback       SMALLINT CHECK (feedback IN (-1, 1)),
    feedback_note  TEXT
);
CREATE INDEX IF NOT EXISTS idx_telemetry_created ON agent.telemetry (created_at);
CREATE INDEX IF NOT EXISTS idx_telemetry_user ON agent.telemetry (user_id, created_at);

-- One row per Claude API call, priced from the response usage.
-- The budget stop (CLAUDE_BUDGET_USD) adds up cost_usd.
CREATE TABLE IF NOT EXISTS agent.spend_ledger (
    id                  BIGSERIAL PRIMARY KEY,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    run_id              TEXT,
    purpose             TEXT NOT NULL,
    model               TEXT NOT NULL,
    input_tokens        INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens  INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens   INTEGER NOT NULL DEFAULT 0,
    output_tokens       INTEGER NOT NULL DEFAULT 0,
    cost_usd            NUMERIC(10, 6) NOT NULL,
    request_id          TEXT
);
CREATE INDEX IF NOT EXISTS idx_spend_created ON agent.spend_ledger (created_at);

COMMENT ON SCHEMA agent IS 'The agent tables. The read-only user medquery_ro cannot see them';
COMMENT ON TABLE agent.telemetry IS 'One row per question, with its route, final SQL, outcome, tokens, cost and feedback';
COMMENT ON TABLE agent.spend_ledger IS 'One row per Claude API call, priced from its usage. The budget stop sums cost_usd';
