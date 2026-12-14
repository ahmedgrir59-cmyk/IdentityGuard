"""Read-only classroom views and optional Windows window minimization.

These actions deliberately do not issue authentication sessions, open protected
resources, or modify trained models. They are *not* production authorization.
"""
from __future__ import annotations

import os
from typing import Any

from .commands import PERMISSIONS
from .simple_demo import require_local_demo

VIEW_BY_COMMAND = {
    "OPEN_DASHBOARD": "dashboard",
    "VIEW_REPORT": "report",
    "LOCK_SESSION": "minimize",
}


def classroom_action_for_preview(result: dict, people: dict) -> str | None:
    """Offer a harmless demo action only for the successful full preview.

    The identity/role are re-read, rather than trusting a role from a command
    recognition result. This is a presentation decision, NOT an auth token.
    """
    require_local_demo()
    if result.get("outcome") != "WOULD_ALLOW_SIMULATED":
        return None
    if result.get("actual_authorization") or result.get("session_issued") or result.get("executed"):
        return None
    if not (result.get("verification") or {}).get("verified"):
        return None
    word = result.get("command") or {}
    command = word.get("command")
    if not word.get("recognized") or not word.get("role_would_allow_if_verified"):
        return None
    identity = result.get("claimed_identity")
    profile = people.get(identity) or {}
    if command not in PERMISSIONS.get(profile.get("role"), set()):
        return None
    return VIEW_BY_COMMAND.get(command)


def _identityguard_browser_windows() -> list[int]:
    """Find only visible Windows Chrome/Edge/Firefox windows showing this app.

    No OS window is modified here. If Chrome is on a different active tab, the
    IdentityGuard title may not be visible and caller safely declines.
    """
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    found = []

    @callback_type
    def visit(handle, _):
        if not user32.IsWindowVisible(handle) or user32.IsIconic(handle):
            return True
        title_buf = ctypes.create_unicode_buffer(512)
        class_buf = ctypes.create_unicode_buffer(128)
        user32.GetWindowTextW(handle, title_buf, len(title_buf))
        user32.GetClassNameW(handle, class_buf, len(class_buf))
        if ("IdentityGuard | Multimodal Biometrics" in title_buf.value
                and class_buf.value in ("Chrome_WidgetWin_1", "MozillaWindowClass")):
            found.append(int(handle))
        return True

    if not user32.EnumWindows(visit, 0):
        raise OSError(ctypes.get_last_error(), "Could not enumerate desktop windows")
    return found


def _minimize_window(handle: int) -> bool:
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.ShowWindowAsync.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindowAsync.restype = wintypes.BOOL
    return bool(user32.ShowWindowAsync(handle, 6))  # SW_MINIMIZE; no close/kill


def minimize_classroom_browser() -> dict[str, Any]:
    """Best-effort Windows Minimize, never closes Chrome or Streamlit server."""
    require_local_demo()
    if os.name != "nt":
        return {"minimized": False, "message": "Automatic minimize works on local Windows only."}
    try:
        windows = _identityguard_browser_windows()
        if len(windows) != 1:
            return {
                "minimized": False,
                "message": "Could not identify exactly one IdentityGuard browser window. "
                           "Use the Windows minimize (—) button manually; Streamlit stays running.",
            }
        ok = _minimize_window(windows[0])
        return {"minimized": ok, "message": (
            "IdentityGuard browser minimized; Streamlit is still running."
            if ok else "Windows did not minimize the browser. Use the (—) button manually."
        )}
    except (OSError, AttributeError, ValueError) as exc:
        return {"minimized": False, "message": (
            f"Desktop minimize unavailable ({type(exc).__name__}). "
            "Use the (—) button manually; Streamlit is still running."
        )}
