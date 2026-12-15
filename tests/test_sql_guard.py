"""Offline tests for src/sql_guard.py: what must pass, and what must be refused."""
import pytest

from sql_guard import SQLValidationError, extract_sql, validate_sql

ALLOWED = {
    "count": "SELECT COUNT(*) FROM articles",
    "join": """SELECT j.name, COUNT(*) AS n FROM articles a
               JOIN journals j ON j.id = a.journal_id GROUP BY j.name ORDER BY n DESC LIMIT 3""",
    "cancer_vaccines": """SELECT a.pmid, a.title, a.year FROM articles a
               JOIN article_mesh am ON am.article_id = a.pmid
               JOIN mesh_terms mt ON mt.id = am.mesh_id
               WHERE mt.term ILIKE '%cancer vaccines%' ORDER BY a.year DESC LIMIT 20""",
    "words_in_strings": "SELECT title FROM articles WHERE title ILIKE '%update%' OR abstract ILIKE '%drop table%'",
    "colon_and_percent": "SELECT title FROM articles WHERE title ILIKE '%1:2%' AND year % 2 = 0",
    "quote_in_string": "SELECT full_name FROM authors WHERE full_name = 'O''Brien'",
    "union": "SELECT article_id FROM article_authors UNION SELECT article_id FROM article_mesh",
    "cte_chain": """WITH per_year AS (SELECT year, COUNT(*) AS n FROM articles GROUP BY year),
               ranked AS (SELECT year, n, RANK() OVER (ORDER BY n DESC) AS r FROM per_year)
               SELECT * FROM ranked WHERE r <= 3""",
    "cte_seen_in_subquery": """WITH r AS (SELECT pmid FROM articles WHERE kind = 'review')
               SELECT COUNT(*) FROM (SELECT pmid FROM r) AS s""",
    "recursive_cte": "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t WHERE n < 5) SELECT * FROM t",
    "exists": """SELECT COUNT(*) FROM articles a WHERE EXISTS
               (SELECT 1 FROM article_mesh am WHERE am.article_id = a.pmid AND am.is_major)""",
    "array_any": "SELECT COUNT(*) FROM articles WHERE 'Review' = ANY(pub_types)",
    "unnest": "SELECT kw, COUNT(*) FROM articles, UNNEST(keywords) AS kw GROUP BY kw ORDER BY 2 DESC LIMIT 10",
    "generate_series": """SELECT g.y, COUNT(a.pmid) FROM generate_series(2015, 2024) AS g(y)
               LEFT JOIN articles a ON a.year = g.y GROUP BY g.y ORDER BY g.y""",
    "dates": "SELECT EXTRACT(YEAR FROM pub_date) AS y, date_trunc('month', pub_date) AS m FROM articles LIMIT 5",
    "similarity": "SELECT title, similarity(title, 'car t cell') AS s FROM articles ORDER BY s DESC LIMIT 5",
    "regex": "SELECT title FROM articles WHERE title ~* 'immun' AND abstract !~ 'mouse' LIMIT 5",
    "string_agg": "SELECT string_agg(DISTINCT kind, ', ') FROM articles",
    "filter": "SELECT COUNT(*) FILTER (WHERE kind = 'review') AS reviews FROM articles",
    "public_schema": "SELECT COUNT(*) FROM public.articles",
    "upper_case_names": "SELECT COUNT(*) AS N FROM ARTICLES",
    "quoted_name": 'SELECT COUNT(*) FROM "articles"',
    "values_list": "SELECT * FROM (VALUES (2019), (2020)) AS y(year)",
    "trailing_semicolon": "SELECT 1;",
}


@pytest.mark.parametrize("sql", ALLOWED.values(), ids=ALLOWED.keys())
def test_allowed(sql):
    checked = validate_sql(sql)
    assert checked.upper().startswith(("SELECT", "WITH"))
    assert validate_sql(checked) == checked  # the regenerated SQL passes again, unchanged


BLOCKED = {
    # not a single query
    "empty": ("", "Empty SQL"),
    "typo": ("SELEC * FRM articles", "starts with SELEC"),
    "broken_syntax": ("SELECT * FROM (", "parse"),
    "two_statements": ("SELECT 1; DROP TABLE articles", "one statement"),
    "drop": ("DROP TABLE articles", "Only SELECT"),
    "delete": ("DELETE FROM articles", "Only SELECT"),
    "update": ("UPDATE articles SET title = 'x'", "Only SELECT"),
    "insert": ("INSERT INTO journals (name) VALUES ('x')", "Only SELECT"),
    "truncate": ("TRUNCATE articles", "Only SELECT"),
    "create": ("CREATE TABLE x (i int)", "Only SELECT"),
    "grant": ("GRANT SELECT ON articles TO public", "Only SELECT"),
    "copy": ("COPY articles TO STDOUT", "Only SELECT"),
    "set": ("SET statement_timeout = 0", "Only SELECT"),
    "show": ("SHOW statement_timeout", "Only SELECT"),
    "explain_analyze": ("EXPLAIN ANALYZE SELECT 1", "Only SELECT"),
    "do_block": ("DO $$ BEGIN PERFORM 1; END $$", ""),
    "lock_table": ("LOCK TABLE articles", "parse"),
    "values_alone": ("VALUES (1)", "Only SELECT"),
    "table_alone": ("TABLE articles", "Only SELECT"),
    # data-changing or locking parts inside a query
    "delete_in_cte": ("WITH x AS (DELETE FROM articles RETURNING *) SELECT * FROM x", "isn't allowed"),
    "select_into": ("SELECT * INTO t FROM articles", "SELECT INTO"),
    "for_update": ("SELECT * FROM articles FOR UPDATE", "FOR UPDATE"),
    "for_share": ("SELECT * FROM articles FOR SHARE", "FOR UPDATE"),
    "lock_in_subquery": ("SELECT * FROM (SELECT * FROM articles FOR UPDATE) s", "FOR UPDATE"),
    # tables outside the 6
    "agent_table": ("SELECT * FROM agent.telemetry", "6 PubMed tables"),
    "agent_scalar": ("SELECT (SELECT COUNT(*) FROM agent.telemetry)", "6 PubMed tables"),
    "etl_runs": ("SELECT * FROM etl_runs", "6 PubMed tables"),
    "etl_runs_nested": ("SELECT * FROM articles WHERE pmid IN (SELECT id FROM etl_runs)", "6 PubMed tables"),
    "information_schema": ("SELECT * FROM information_schema.tables", "6 PubMed tables"),
    "pg_catalog": ("SELECT * FROM pg_catalog.pg_roles", "6 PubMed tables"),
    "pg_roles": ("SELECT rolname FROM pg_roles", "6 PubMed tables"),
    "three_part_name": ("SELECT * FROM neondb.public.articles", "6 PubMed tables"),
    "quoted_other_case": ('SELECT * FROM "Articles"', "6 PubMed tables"),
    "table_in_cte_body": ("WITH x AS (TABLE store) SELECT * FROM x", "WITH must be a SELECT"),
    "table_in_subquery": ("SELECT * FROM (TABLE store) s", ""),
    "table_scalar": ("SELECT (TABLE store)", "TABLE name"),
    # WITH names only cover where PostgreSQL can see them
    "shadowed_cte": ("""WITH a AS (WITH store AS (SELECT 1) SELECT * FROM store)
                        SELECT * FROM a, store""", "6 PubMed tables"),
    "cte_differs_by_case": ('WITH "Store" AS (SELECT 1) SELECT * FROM store', "6 PubMed tables"),
    "cte_seen_too_early": ("WITH a AS (SELECT * FROM b), b AS (SELECT 1) SELECT * FROM a", "6 PubMed tables"),
    "cte_named_like_table": ("WITH articles AS (SELECT * FROM agent.telemetry) SELECT * FROM articles",
                             "6 PubMed tables"),
    # risky functions
    "pg_sleep": ("SELECT pg_sleep(6)", "pg_sleep"),
    "pg_sleep_upper": ("SELECT PG_SLEEP(6)", "pg_sleep"),
    "pg_sleep_quoted": ('SELECT "pg_sleep"(6)', "pg_sleep"),
    "pg_sleep_schema": ("SELECT pg_catalog.pg_sleep(6)", "pg_sleep"),
    "pg_sleep_in_from": ("SELECT * FROM pg_sleep(6)", "pg_sleep"),
    "pg_sleep_lateral": ("SELECT * FROM articles a, LATERAL (SELECT pg_sleep(1)) s", "pg_sleep"),
    "unicode_escape": ('SELECT U&"pg\\005fsleep"(6)', "isn't allowed"),
    "pg_read_file": ("SELECT pg_read_file('/etc/passwd')", "pg_read_file"),
    "pg_ls_dir": ("SELECT * FROM pg_ls_dir('.')", "pg_ls_dir"),
    "query_to_xml": ("SELECT query_to_xml('SELECT * FROM agent.telemetry', true, true, '')", "query_to_xml"),
    "table_to_xml": ("SELECT table_to_xml('agent.telemetry', true, true, '')", "table_to_xml"),
    "xml_and_schema": ("SELECT query_to_xml_and_xmlschema('SELECT 1', true, true, '')", "_to_xml"),
    "set_config": ("SELECT set_config('statement_timeout', '0', false)", "set_config"),
    "current_setting": ("SELECT current_setting('server_version')", "current_setting"),
    "nextval": ("SELECT nextval('journals_id_seq')", "nextval"),
    "setval": ("SELECT setval('journals_id_seq', 1)", "setval"),
    "set_limit": ("SELECT set_limit(0.1)", "set_limit"),
    "ts_stat": ("SELECT * FROM ts_stat('SELECT 1')", "ts_stat"),
    "crosstab": ("SELECT * FROM crosstab('SELECT 1') AS ct(a int)", "crosstab"),
    "lo_import": ("SELECT lo_import('/etc/passwd')", "lo_import"),
    "dblink": ("SELECT * FROM dblink('host=x', 'SELECT 1') AS t(a int)", "dblink"),
    "txid": ("SELECT txid_current()", "txid_current"),
    "schema_function": ("SELECT agent.f(1)", "schema"),
    "schema_function_in_from": ("SELECT * FROM agent.f(1)", "6 PubMed tables"),
    # comments
    "line_comment": ("SELECT COUNT(*) FROM articles -- how many", "comments"),
    "block_comment": ("SELECT /* note */ COUNT(*) FROM articles", "comments"),
}


@pytest.mark.parametrize("sql, reason", BLOCKED.values(), ids=BLOCKED.keys())
def test_blocked(sql, reason):
    with pytest.raises(SQLValidationError) as info:
        validate_sql(sql)
    assert reason in str(info.value)


def test_runs_the_regenerated_sql():
    checked = validate_sql("select a.title from Articles a where a.year=2024")
    assert checked == "SELECT a.title FROM articles AS a WHERE a.year = 2024"


def test_too_long():
    with pytest.raises(SQLValidationError, match="longer than"):
        validate_sql("SELECT 1 + " + " + ".join(["1"] * 10_000))


def test_extract_sql_from_a_code_fence():
    assert extract_sql("Here you go:\n```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("  SELECT 2;  ") == "SELECT 2"
