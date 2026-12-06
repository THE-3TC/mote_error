"""Let the legacy tagger tests import the tagger modules beside them."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
