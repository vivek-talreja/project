"""Restore the exact manifest collection, without redistributing paper files."""
import json,time
from pathlib import Path
import requests
from bs4 import BeautifulSoup
entries=json.loads(Path('data/raw/corpus_manifest.json').read_text())
s=requests.Session(); s.headers['User-Agent']='ScholarLens academic reproduction/1.0'
def fetch(url):
    r=s.get(url,timeout=60);r.raise_for_status();time.sleep(.2);return r
for e in entries:
    url=e['url']; soup=BeautifulSoup(fetch(url).text,'html.parser')
    abstract=soup.select_one('.acl-abstract')
    if not abstract: raise RuntimeError(f'Missing abstract: {url}')
    for key in ('html','json','pdf'):
        if key not in e: continue
        p=Path(e[key]);p.parent.mkdir(parents=True,exist_ok=True)
        if key=='html': p.write_text(str(soup),encoding='utf-8')
        elif key=='json': p.write_text(json.dumps(dict(doc_id=e['doc_id'],title=e['title'],abstract=abstract.get_text(' ',strip=True),year=e['year'],authors=e['authors'],url=url,license_url=e.get('license_url','')),ensure_ascii=False,indent=2),encoding='utf-8')
        else:
            b=fetch(url.rstrip('/')+'.pdf').content
            if not b.startswith(b'%PDF'): raise RuntimeError(f'Invalid PDF: {url}')
            p.write_bytes(b)
    print(e['doc_id'],flush=True)
