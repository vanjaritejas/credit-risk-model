"""RiskLens web app entry point (Streamlit Community Cloud main file).

Two pages:
* Check risk        - simple guided check for anyone (home.py)
* Underwriter console - the detailed expert view (console.py)

Run locally:
    streamlit run app/streamlit_app.py
"""

import streamlit as st

st.set_page_config(page_title="RiskLens · Credit card risk check", page_icon=":material/verified_user:",
                   layout="wide")

nav = st.navigation(
    [
        st.Page("home.py", title="Check risk", default=True),
        st.Page("console.py", title="Underwriter console", url_path="console"),
    ],
    position="top",
)
nav.run()
