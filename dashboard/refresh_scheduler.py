import threading
from datetime import datetime
import streamlit as st


def start_background_refresh(data_loader, interval_seconds: int = 300):
    """
    Spawns a daemon thread that warms the today's-games cache every `interval_seconds`.
    Safe to call multiple times — only one thread is started per session.
    """
    if st.session_state.get("_refresh_thread_started"):
        return

    def _refresh_loop():
        while True:
            try:
                data_loader.get_todays_games()
                st.session_state["last_refresh"] = datetime.now()
            except Exception as e:
                print(f"Background refresh error: {e}")
            threading.Event().wait(interval_seconds)

    thread = threading.Thread(target=_refresh_loop, daemon=True, name="CacheRefresher")
    thread.start()
    st.session_state["_refresh_thread_started"] = True
    st.session_state["last_refresh"] = datetime.now()
