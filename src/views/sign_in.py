"""The sign-in page: Google sign-in or a guest visit on the left, what's inside on the right."""
import streamlit as st

from ui import components, data, session

with components.page(width=1240):
    st.space("large")
    left, right = st.columns([1, 1.05], gap="large", vertical_alignment="center")
    with left:
        components.icon(56)
        st.title("MedQuery", anchor=False)
        n = data.article_count()
        what = f"Ask {n:,} PubMed articles" if n else "Ask PubMed articles"
        st.markdown(f"{what} on cancer immunotherapy in plain English. A Claude agent built with LangGraph "
                    "turns each question into checked, read-only SQL that runs on the real data.")
        with st.container(border=True):
            ready = session.auth_ready()
            st.button("Sign in with Google", type="primary", icon=":material/login:", width="stretch",
                      on_click=st.login if ready else None, disabled=not ready, key="sign_in_google")
            st.caption("Your recent questions are kept between visits." if ready
                       else "Google sign-in isn't set up on this server, so visits are as a guest.")
            st.button("Continue as guest", icon=":material/person:", width="stretch",
                      on_click=session.enter_as_guest, key="enter_guest")
            st.caption("Nothing is kept after this visit.")
        st.caption(":material/info: Note: this demo doesn't call the Claude API, so trying it is free. It "
                   "answers from the agent's tested templates and solved questions.")
    with right:
        st.markdown("**What's inside**")
        for i, (_, title, line) in enumerate(components.PAGES, start=1):
            with st.container(border=True):
                st.markdown(f":primary-badge[{i}] **{title}**")
                st.markdown(line)
