"""Make Task 5 package and original repository modules importable during pytest."""
import os
import sys

SUBMISSION_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(SUBMISSION_ROOT, ".."))
for path in (PROJECT_ROOT, SUBMISSION_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)
