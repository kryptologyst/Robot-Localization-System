#!/usr/bin/env python3
"""Quick start script for robot localization demo."""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from demo.localization_demo import main

if __name__ == "__main__":
    print("Starting Robot Localization System Demo...")
    print("=" * 50)
    main()
