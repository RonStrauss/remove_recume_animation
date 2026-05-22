#!/usr/bin/env python3
"""
Remove repeating transition segments from MP4 compilations.

Entry point — delegates to cli.main().
See README.md for GOP / stream-copy technical background.
"""

from cli import main

if __name__ == "__main__":
    raise SystemExit(main())
