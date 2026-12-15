"""Download ACL Anthology publication pages, abstracts and optionally PDFs."""
import argparse, json, time, re
from pathlib import Path
import requests
from bs4 import BeautifulSoup

IDS = ['2019.naacl-main.20','2020.emnlp-main.550','2020.emnlp-main.436','2020.emnlp-main.750','2020.acl-main.747','2020.acl-main.703','2021.naacl-main.466','2021.acl-long.340','2021.acl-long.536','2021.acl-long.64','2022.acl-long.37','2022.acl-long.229','2022.emnlp-main.42','2023.acl-long.368','2023.acl-long.307','2023.emnlp-main.557','2023.emnlp-main.153','2024.acl-long.172','2024.acl-long.100','2024.naacl-long.276']
# Discover additional topical papers from official volume pages, not guessed metadata.
VOLUMES=['2020.emnlp-main','2021.acl-long','2022.acl-long','2023.acl-long','2023.emnlp-main','2024.acl-long','2024.emnlp-main']
TOPIC=re.compile(r'\b(retrieval|hallucination|factuality|faithfulness|transformer|entailment|contradiction|inference|benchmark|attention)\b',re.I)

def main():
 p=argparse.ArgumentParser(); p.add_argument('--limit',type=int,default=50); p.add_argument('--pdf-limit',type=int,default=12); a=p.parse_args()
 root=Path('data/raw'); [ (root/x).mkdir(parents=True,exist_ok=True) for x in ['pdf','html','metadata'] ]
 s=requests.Session(); s.headers['User-Agent']='ScholarLens academic student research/1.0'; entries=[]; ids=[]
 def get(url):
  r=s.get(url,timeout=25); r.raise_for_status(); time.sleep(.2); return r
 for volume in VOLUMES:
  try:
   soup=BeautifulSoup(get(f'https://aclanthology.org/volumes/{volume}/').text,'html.parser')
   for link in soup.select('a[href]'):
    href=link['href'].strip('/'); title=link.get_text(' ',strip=True)
    if re.fullmatch(re.escape(volume)+r'\.\d+',href) and TOPIC.search(title) and href not in ids: ids.append(href)
  except Exception as e: print(volume,e,flush=True)
 ids=list(dict.fromkeys(IDS+ids)); pdf_count=0
 for pid in ids:
  if len(entries)>=a.limit: break
  try:
   url=f'https://aclanthology.org/{pid}/'; soup=BeautifulSoup(get(url).text,'html.parser')
   def meta(name): return [x.get('content','') for x in soup.find_all('meta',attrs={'name':name})]
   title=(meta('citation_title') or [''])[0]; abstract=soup.select_one('.acl-abstract'); abstract=abstract.get_text(' ',strip=True) if abstract else ''
   if not title or not abstract or not TOPIC.search(title+' '+abstract): continue
   year=int(pid[:4]); authors=meta('citation_author'); license_links=[x['href'] for x in soup.select('a[href]') if 'creativecommons.org/licenses/' in x['href']]; license_url=next(iter(license_links),'')
   # Store metadata and abstract locally for analysis; do not redistribute downloaded texts by default.
   metadata={'doc_id':pid,'title':title,'abstract':abstract,'year':year,'authors':authors,'url':url,'license_url':license_url,'access_note':'Check paper-specific rights before redistribution.'}
   jp=root/'metadata'/f'{pid}.json'; jp.write_text(json.dumps(metadata,ensure_ascii=False,indent=2)); hp=root/'html'/f'{pid}.html'; hp.write_text(str(soup),encoding='utf-8')
   entry={'doc_id':pid,'title':title,'year':year,'authors':authors,'url':url,'json':str(jp),'html':str(hp),'license_url':license_url}
   if pdf_count<a.pdf_limit:
    try:
     content=get(url.rstrip('/')+'.pdf').content
     if content.startswith(b'%PDF'):
      pp=root/'pdf'/f'{pid}.pdf'; pp.write_bytes(content); entry['pdf']=str(pp); pdf_count+=1
    except Exception as e: print('PDF skipped',pid,e,flush=True)
   entries.append(entry); (root/'corpus_manifest.json').write_text(json.dumps(entries,indent=2)); print(len(entries),title,flush=True)
  except Exception as e: print('Skipped',pid,e,flush=True)
 if not entries: raise RuntimeError('No papers collected; original manifest unchanged')
 print(f'Collected {len(entries)} papers, {pdf_count} PDFs. Manifest: {root}/corpus_manifest.json')
if __name__=='__main__': main()
