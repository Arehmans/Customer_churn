"""Run TabPFN's own browser login/licence flow on Windows.

tabpfn 10.3.0 waits for the browser callback with select() on stdin, which Windows does not support. Here the waiter
only waits for the localhost callback (up to 15 min); the user signs in / confirms in their own browser, and the
library itself verifies and caches the token. No key is read, printed or typed by this script.
"""
import sys
import threading

from tabpfn import browser_auth as BA


def _wait(auth_event: threading.Event, received_token):
    print("Waiting for the browser callback (up to 15 minutes)...", flush=True)
    auth_event.wait(timeout=900)
    return received_token[0]


class _TTY:
    def __init__(self, s):
        self._s = s

    def isatty(self):
        return True

    def __getattr__(self, k):
        return getattr(self._s, k)


BA._poll_for_token = _wait
sys.stdin = _TTY(sys.stdin)
repo = sys.argv[1] if len(sys.argv) > 1 else "tabpfn_3_5"
print("license accepted:", BA.ensure_license_accepted(hf_repo_id=repo), flush=True)
print("token cached:", BA.get_cached_token() is not None, flush=True)
