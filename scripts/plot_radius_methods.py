"""Compatibility entry point for the five requested experiment charts."""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "code"))
from build_requested_charts import main

if __name__ == "__main__":
    main()
