"""Small helpers shared by every Streamlit page of the project."""


def set_page_config_once(**kwargs):
    """Call st.set_page_config, but ignore the error Streamlit raises when it was already called.

    Each task page used to configure itself, which works when the page is opened alone
    (`streamlit run app/regression.py`). When the pages are opened from the home page
    (`streamlit run app/home.py`) the home page has already configured the browser tab, and
    a second call would crash, so this wrapper makes the call harmless in both cases.
    """
    import streamlit as st
    from streamlit.errors import StreamlitAPIException

    try:
        st.set_page_config(**kwargs)
    except StreamlitAPIException:
        # Streamlit forbids a second call in the same script run; the existing configuration
        # (normally set by the home page) is already the one we want, so swallow the error.
        pass
