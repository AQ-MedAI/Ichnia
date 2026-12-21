# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Non-secret correlation headers for one logical call and its retries."""
import os
import uuid

def headers(call_id=None):
    return {'x-deepsearch-call-id':call_id or uuid.uuid4().hex,
            'x-deepsearch-run':os.environ.get('DEEPSEARCH_RUN_ID','unknown'),
            'x-deepsearch-unit':os.environ.get('DEEPSEARCH_UNIT_ID','unknown'),
            'x-deepsearch-owner':os.environ.get('DEEPSEARCH_OWNER','unknown')}
