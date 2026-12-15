"""Page 2, Explore: ask questions in plain English, or browse the articles."""
import streamlit as st

from ui import browse, chat, components, data

with components.page():
    components.header(2, "Explore", "Ask questions in plain English, or browse the articles.")
    mode = st.segmented_control(
        "Mode", (chat.MODE, browse.MODE), default=chat.MODE, key="app_mode", required=True,
        persist_state="session", label_visibility="collapsed",
        format_func=lambda m: f":material/chat: {m}" if m == chat.MODE else f":material/search: {m}")
    column = chat.render(data.article_count()) if mode == chat.MODE else browse.render()

if mode == chat.MODE:
    chat.prompt_box(column)   # outside the page column, so the input stays pinned at the bottom
