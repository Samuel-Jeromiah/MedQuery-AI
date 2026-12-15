"""The MedQuery Q&A agent.

Phase 2 (this folder so far) is its knowledge, written by hand:
- catalog.py    the 6 tables, PubMed's vocabulary and the rules for correct SQL
- templates.py  tested SQL recipes with blanks, for the most common questions
- examples.py   solved questions shown to the SQL writer as hints

Phase 3 adds the tools and the LangGraph graph that use them.
"""
