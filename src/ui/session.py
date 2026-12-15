"""Who is using the app.

- Nobody sees the pages before choosing: Google sign-in (Streamlit's st.login) or a guest visit.
- Answers are free (no AI is called), so there are no question limits. Signing in keeps your
  recent questions between visits; a guest's last only for the visit.
- The account chip at the top-right of every page shows who you are, and signs you in or out.
"""
from __future__ import annotations

import uuid

import streamlit as st

from agent import memory


def auth_ready() -> bool:
    """True when the secrets have a Google client under [auth]."""
    try:
        auth = st.secrets.get("auth", {})
        return bool(auth.get("client_id")) and bool(auth.get("client_secret"))
    except Exception:
        return False


def signed_in() -> bool:
    return auth_ready() and bool(st.user.is_logged_in)


def entered() -> bool:
    """True once the visitor has signed in with Google or chosen a guest visit."""
    return signed_in() or bool(st.session_state.get("guest_entered"))


def enter_as_guest() -> None:
    st.session_state.guest_entered = True


def leave() -> None:
    """Back to the sign-in page. Google users are signed out."""
    st.session_state.pop("guest_entered", None)
    if signed_in():
        st.logout()


def current_user() -> tuple[str, str, bool]:
    """(user id, display name, is guest). The id is hashed before it is stored anywhere."""
    if signed_in():
        email = st.user.get("email") or st.user.get("sub")
        name = st.user.get("name") or email
        return f"google:{email}", (name.title() if name.isupper() else name), False
    st.session_state.setdefault("guest_id", uuid.uuid4().hex[:16])
    return f"guest:{st.session_state.guest_id}", "Guest", True


def telemetry_key(user_id: str) -> str:
    hashed = memory.user_namespace(user_id, "")[1]
    return ("guest:" if user_id.startswith("guest:") else "") + hashed


def account_chip() -> None:
    """The small account button at the top-right of every page."""
    _, name, guest = current_user()
    with st.popover((name or "Guest").split()[0], icon=":material/account_circle:"):
        if guest:
            st.markdown("**You're visiting as a guest**")
            st.caption("Your questions are kept for this visit only. Sign in to keep them between visits.")
        else:
            st.markdown(f"**{name}**")
            if st.user.get("email"):
                st.caption(st.user.get("email"))
        st.caption(":material/money_off: Answers are free: no AI is called.")
        if guest and auth_ready():
            st.button("Sign in with Google", type="primary", icon=":material/login:", width="stretch",
                      on_click=st.login, key="chip_sign_in")
        st.button("Sign out" if not guest else "Leave", icon=":material/logout:", width="stretch",
                  on_click=leave, key="chip_leave")
