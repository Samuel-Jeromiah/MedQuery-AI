"""MedQuery-AI: ask PubMed articles in plain English.

The app opens on a sign-in page (Google, or a guest visit). After that come three pages, in order:
  1 Overview  the problem, the approach and the architecture
  2 Explore   ask questions, or browse the articles
  3 Results   how often it's right, how fast, and what it costs
Pages are in src/views/, shared parts in src/ui/, and the look in src/.streamlit/config.toml.
"""
import streamlit as st

from ui import components, session

st.set_page_config(page_title="MedQuery", page_icon=components.ICON, layout="wide")
components.palette_fixes()

if session.entered():
    st.logo(components.LOGO, size="large")
    nav = st.navigation([
        st.Page("views/overview.py", title="Overview", icon=":material/account_tree:", default=True),
        st.Page("views/explore.py", title="Explore", icon=":material/chat:", url_path="explore"),
        st.Page("views/results.py", title="Results", icon=":material/insights:", url_path="results"),
    ], position="top")
else:
    nav = st.navigation([st.Page("views/sign_in.py", title="Sign in", icon=":material/login:", default=True)],
                        position="hidden")
st.set_page_config(page_title=f"{nav.title} · MedQuery")
nav.run()
