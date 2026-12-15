#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Entry point for the Qwen4 OpenAI-compatible server.

Works when invoked directly as ``python3 server/qwen4_server.py ...`` by
putting the server/ directory on sys.path before importing qwen4srv.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qwen4srv.main import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
