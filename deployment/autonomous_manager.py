# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for the resumable, preflight-gated task manager."""
import argparse
import asyncio

from manager_ds import main


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('settings', help="Path to this slot settings.json")
    args = parser.parse_args()
    asyncio.run(main(args.settings))
