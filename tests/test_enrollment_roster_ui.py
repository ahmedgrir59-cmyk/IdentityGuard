"""Focused characterization tests for the read-only ENROLL identity roster."""
from __future__ import annotations

from unittest.mock import Mock, patch

from ui_enrollment import render_current_identity_roster


def test_current_identity_roster_formats_and_renders_synthetic_rows():
    users = {
        "synthetic_guest_01": {"name": "Synthetic Guest", "role": "Guest"},
        "synthetic_admin_01": {"name": "Synthetic Admin", "role": "Admin"},
    }
    assignments = {
        "synthetic_guest_01": {"source_subject_id": "synthetic_subject_01"},
    }
    counts = Mock(side_effect=[{"synthetic_guest_01": 2}, {"synthetic_admin_01": 4}])
    display = lambda identity, profile: f"{profile['name']} · {identity}"

    with patch("ui_enrollment.st.dataframe") as dataframe, \
            patch("ui_enrollment.st.caption") as caption:
        render_current_identity_roster(users, assignments, counts, display)

    rendered = dataframe.call_args.args[0]
    assert rendered.to_dict(orient="records") == [
        {
            "ID": "synthetic_guest_01",
            "Person": "Synthetic Guest · synthetic_guest_01",
            "Role": "Guest",
            "Sessions": 2,
            "SOCOFing simulation": "Subject synthetic_subject_01 (simulated)",
        },
        {
            "ID": "synthetic_admin_01",
            "Person": "Synthetic Admin · synthetic_admin_01",
            "Role": "Admin",
            "Sessions": 4,
            "SOCOFing simulation": "Not assigned",
        },
    ]
    assert dataframe.call_args.kwargs == {"width": "stretch", "hide_index": True}
    caption.assert_called_once_with(
        "SOCOFing subject assignments are academic dataset simulations, "
        "not measurements of these users' physical fingerprints."
    )
    assert counts.call_count == 2
