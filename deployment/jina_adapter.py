# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Normalize Jina's current JSON list without changing frozen tool observations."""
import json
from urllib.parse import urlsplit
VERSION='jina-json-list-to-text-v1'
def normalize(raw):
 try:body=json.loads(raw)
 except (ValueError,TypeError):return raw
 if not isinstance(body,dict) or not isinstance(body.get('data'),list):return raw
 if str(body.get('code',200)) not in ('0','200'):return raw
 blocks=[]
 for index,row in enumerate(body['data'],1):
  if not isinstance(row,dict):raise ValueError('Malformed Jina result row')
  title=row.get('title');url=row.get('url',row.get('link'));description=row.get('description',row.get('snippet',''))
  if not all(isinstance(x,str) for x in (title,url,description)):raise ValueError('Malformed Jina result fields')
  if urlsplit(url).scheme not in ('http','https') or any(c in url for c in '\r\n'):raise ValueError('Malformed Jina URL')
  # Provider list order defines page-local ranks; retain gaps later filtered by the frozen tool.
  title=' '.join(title.split());description=' '.join(description.split())
  blocks.append(f'[{index}] Title: {title}\n[{index}] URL Source: {url}\n[{index}] Description: {description}')
 body['data']='\n\n'.join(blocks) if blocks else 'No search results found'
 body['normalization']=VERSION
 return json.dumps(body,ensure_ascii=False)
