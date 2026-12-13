"""Run the exchange watchdog (risk/watchdog.py) as its own process."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()   # before config.settings reads the environment

from risk.watchdog import main

main()
