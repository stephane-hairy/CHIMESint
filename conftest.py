"""Make the repository importable whatever directory pytest is invoked from.

`tests/golden/test_golden.py` imports `tests.golden._fingerprint`, which only
resolves when the repository root is on `sys.path`. Running `python -m pytest`
from the root put it there by accident, via the current directory; running from
anywhere else did not. SPEC-5 requires the suite to pass from any directory, so
the root goes on the path explicitly.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
