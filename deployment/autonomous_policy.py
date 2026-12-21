# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Same strict autonomous test as the SHA-bound step1500 audit, no score selection."""
def classify(result, trace):
    metadata = trace.get('metadata') or {}
    forced = bool(metadata.get('format_closing_attempted'))
    markers = []
    for message in trace.get('conversation', []):
        if message.get('role') == 'user' and 'Stop searching and do not call any tools.' in str(message.get('content', '')):
            forced = True
            markers.append('format_closing_prompt')
    for key in ('force_finalization_recovery', 'token_exhaustion_recovery', 'context_limit_error_recovery'):
        if metadata.get(key):
            forced = True
            markers.append(key)
    return dict(autonomous=result.get('reason') == 'assistant_final_answer' and bool(result.get('output')) and not forced,
                reason=result.get('reason'), format_closing_attempted=bool(metadata.get('format_closing_attempted')), markers=markers)

def available(old, now):
    """Reserve every unfinished HLE question, including ones not currently active."""
    if old is None:
        return 32
    remaining = old['assigned'] - old['done']
    if remaining < 0 or old['active'] < 0:
        raise ValueError('Invalid existing cohort accounting')
    if now - old['at'] > 90 and not (remaining == 0 and old['active'] == 0):
        return 0
    return max(0, 32 - max(old['active'], min(32, remaining)))
