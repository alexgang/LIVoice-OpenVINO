import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(ROOT, 'third_party', 'LIVoice-Simul')
for p in (ROOT, UPSTREAM):
    if p not in sys.path:
        sys.path.insert(0, p)
