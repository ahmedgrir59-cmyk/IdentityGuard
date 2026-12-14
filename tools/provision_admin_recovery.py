"""Provision one expiring, one-time recovery code for an existing Admin on the trusted host."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from biometric.admin_recovery import AdminRecoveryAuthenticator
from biometric.store import list_users


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity", required=True,
                        help="Existing registered Admin Identity ID")
    parser.add_argument("--confirm-trusted-local-console", action="store_true",
                        help="Confirm this is being run directly on the trusted Development host")
    parser.add_argument("--replace-existing", action="store_true",
                        help="Explicitly invalidate and replace an existing recovery code from this trusted console")
    args = parser.parse_args(argv)
    if not args.confirm_trusted_local_console:
        parser.error("Run this command only from the trusted local console and pass --confirm-trusted-local-console.")
    try:
        code = AdminRecoveryAuthenticator().provision(
            args.identity, registered_users=list_users(),
            replace_existing=args.replace_existing,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("One-time Admin recovery code (shown only once):")
    print(code)
    print("It expires within 24 hours and creates a 15-minute management-only session.")
    print("Store it in the institution-approved secret manager; do not send it with biometric samples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
