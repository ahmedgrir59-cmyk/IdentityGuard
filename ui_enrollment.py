"""Read-only view components for the standard ENROLL tab."""
from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import streamlit as st


def render_current_identity_roster(
    users: dict,
    assignment_rows: dict,
    session_counts: Callable,
    registered_identity_display: Callable,
) -> None:
    """Render the existing identity roster without changing enrollment state."""
    rows = [
        {
            "ID": identity,
            "Person": registered_identity_display(identity, profile),
            "Role": profile["role"],
            "Sessions": session_counts().get(identity, 0),
            "SOCOFing simulation": (
                f"Subject {assignment_rows[identity].get('source_subject_id')} (simulated)"
                if identity in assignment_rows else "Not assigned"
            ),
        }
        for identity, profile in users.items()
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        "SOCOFing subject assignments are academic dataset simulations, "
        "not measurements of these users' physical fingerprints."
    )
