#!/usr/bin/env python3
"""Compat shim for anything that still spawns this path directly (e.g. the old
external 4D-live-streaming repo). The in-repo server (system/Server/server.js)
spawns `python -m vstream.ladder.ladder_service` instead.

The real service lives in vstream/ladder/ladder_service.py.
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from vstream.ladder.ladder_service import main

if __name__ == "__main__":
    main()
