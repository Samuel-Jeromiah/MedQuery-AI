# MedQuery-AI evaluation: 20 gold questions

## Models and setups

| Setup | Right | Easy | Medium | Hard | Cost per question | Median time | Claude calls |
|---|---|---|---|---|---|---|---|
| Haiku 5.5, one-pass | **19/20** | 5/6 | 8/8 | 6/6 | $0.0002 | 1.9s | 1.0 |
| Haiku 5.5, agent | **19/20** | 5/6 | 8/8 | 6/6 | $0.0009 | 10.2s | 4.1 |
| Sonnet 5.5, one-pass | **20/20** | 6/6 | 8/8 | 6/6 | $0.0041 | 2.1s | 1.0 |
| Sonnet 5.5, agent | **20/20** | 6/6 | 8/8 | 6/6 | $0.0077 | 9.6s | 4.0 |
| Opus 5.5, one-pass | **20/20** | 6/6 | 8/8 | 6/6 | $0.0081 | 2.3s | 1.0 |
| Opus 5.5, agent | **20/20** | 6/6 | 8/8 | 6/6 | $0.0166 | 11.3s | 4.1 |
| Haiku 5.5, agent, first run (router v1) | 17/20 |  |  |  | $0.0007 | 9.6s | 3.6 |

## The ladder, on Haiku 5.5

Each step adds one thing to the step before it.

| The SQL writer gets | Right | Cost for 20 |
|---|---|---|
| the schema only | 20/20 | $0.003 |
| + the PubMed rules and glossary | 20/20 | $0.003 |
| + the same 5 examples for every question | 20/20 | $0.004 |
| + the 5 closest examples instead (one-pass) | 19/20 | $0.004 |
| + retries: failed SQL and its error go back, up to 3 runs | 19/20 | $0.004 |
| the full agent: templates, supervisor, 12 tools | 19/20 | $0.018 |

## The template check, before and after the fix

Measured on practice questions only, never the gold set: [evals/practice.py](../practice.py).

| Router | Practice questions | Shape traps |
|---|---|---|
| v1 | 18/18 | 4/8 |
| v2 | 18/18 | 6/8 |

## How the agent answered

| Model | Answered by a template | Expected template used | Template used where none was expected | SQL runs per agent question | Clarifying questions |
|---|---|---|---|---|---|
| Haiku 5.5 | 6 | 6/8 | 0 | 1.0 | 0 |
| Sonnet 5.5 | 6 | 6/8 | 0 | 1.0 | 0 |
| Opus 5.5 | 6 | 6/8 | 0 | 1.0 | 0 |

## Question by question

| Q | Level | Question | H-1pass | H-agent | S-1pass | S-agent | O-1pass | O-agent |
|---|---|---|---|---|---|---|---|---|
| G01 | easy | How many articles in the database were published in 2020? | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G02 | easy | How many articles are written in Japanese? | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G03 | easy | How many review articles were published from 2015 through 2019? | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ |
| G04 | easy | How many articles have no abstract? | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G05 | easy | How many articles have a free full text in PubMed Central? | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G06 | easy | How many articles use 'immunogenic cell death' as an author keyword, i… | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G07 | medium | Which 5 journals have published the most articles? Give each journal's… | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G08 | medium | How many articles have melanoma as a main MeSH topic? | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G09 | medium | How many articles published in 2023 have PD-L1 as a main topic? | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G10 | medium | What are the 10 most common main MeSH topics among review articles, an… | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G11 | medium | How many articles report a clinical trial in people, of any phase, inc… | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G12 | medium | How many articles have at least one author whose affiliation mentions … | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G13 | medium | How many articles have 'Melero, Ignacio', written exactly like that, a… | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G14 | medium | How many articles had nanoparticles as a main topic in each year from … | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G15 | hard | Which 4 journals published the most reviews whose main topic is cancer… | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G16 | hard | What percentage of the articles published in 2024 are reviews? Round t… | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G17 | hard | How many articles have both PD-1 and CTLA-4 as main topics? | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G18 | hard | Which 5 author names appear most often as the last author of an articl… | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G19 | hard | Which 5 main MeSH topics gained the most articles from 2020 to 2025? G… | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| G20 | hard | How many articles published in 2025 have a first author whose affiliat… | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

The answers above cost **$0.77** in Claude calls (from the runs' own measurements; the database ledger has the full history).
