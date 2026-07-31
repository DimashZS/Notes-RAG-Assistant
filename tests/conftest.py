"""
Ensures the project root (one level up from tests/) is importable, so
test files can `from chunker import ...` etc. without needing the
project installed as a package.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
