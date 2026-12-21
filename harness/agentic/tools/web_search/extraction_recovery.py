# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Bounded lossless source splitting after an explicit model length failure."""
async def recover(content, extract, *, depth, max_depth=4, overlap=256):
    if depth >= max_depth or len(content) < 1024:
        return dict(success=False, extracted_info='', error='Extraction length recovery exhausted; source retained',
                    source_preserved=True, coverage_complete=False, recovery_depth=depth)
    middle=len(content)//2
    ranges=[(0,min(len(content),middle+overlap)),(max(0,middle-overlap),len(content))]
    outputs=[];coverage=[];tokens=0
    # Sequential within one page bounds fan-out; other pages/questions remain concurrent.
    for start,end in ranges:
        result=await extract(content[start:end],depth+1)
        tokens+=int(result.get('tokens_used',0) or 0)
        ok=bool(result.get('success')) and result.get('coverage_complete',True)
        coverage.append(dict(start=start,end=end,success=ok))
        if ok:outputs.append(result['extracted_info'])
    if not all(row['success'] for row in coverage):
        return dict(success=False,extracted_info='',error='One or more source ranges could not be extracted; not a no-evidence result',
                    coverage=coverage,coverage_complete=False,source_preserved=True,tokens_used=tokens)
    return dict(success=True,extracted_info='\n\n'.join(f'[Source range {a}:{b}]\n{v}' for (a,b),v in zip(ranges,outputs)),
                error='',coverage=coverage,coverage_complete=True,source_preserved=True,tokens_used=tokens,strategy='lossless_length_recovery')
