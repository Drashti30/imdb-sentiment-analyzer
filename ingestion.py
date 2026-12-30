"""Opt-in metadata ingestion, bounded downloads and validated atomic cache."""
import gzip
import io
import json
import os
import tempfile
import time
from threading import RLock
import httpx
import pandas as pd
from config import CACHE, CACHE_TTL, ENABLE_METADATA, METADATA_URL
LOCK=RLock(); REQUIRED={'id','title','type','year','rating','votes','genres'}

def parse(payload):
    with gzip.GzipFile(fileobj=io.BytesIO(payload)) as gz:
        raw=gz.read(256*1024**2+1)
    if len(raw)>256*1024**2: raise ValueError('Decompressed data too large.')
    doc=json.loads(raw); fields=doc['fields']; rows=doc['data']
    if len(fields)!=len(set(fields)) or not REQUIRED.issubset(fields) or len(rows)>500000 or any(len(r)!=len(fields) for r in rows): raise ValueError('Invalid metadata schema.')
    df=pd.DataFrame(rows,columns=fields)
    df=df[df.id.astype(str).str.fullmatch(r'tt\d+') & df.title.notna()].drop_duplicates('id').copy()
    for key in ('year','rating','votes','popularity','runtime'):
        if key in df: df[key]=pd.to_numeric(df[key],errors='coerce')
    df=df[df.rating.between(1,10)&df.votes.ge(0)&df.year.ge(1900)].copy()
    if df.empty: raise ValueError('No valid titles.')
    return df,{'source':METADATA_URL,'source_stats':doc.get('stats',{}),'valid_titles':len(df)}

def load_metadata():
    if not ENABLE_METADATA: raise RuntimeError('Metadata disabled. Verify data-use permissions before enabling ENABLE_METADATA=true.')
    with LOCK:
        CACHE.mkdir(exist_ok=True); path=CACHE/'titles.json.gz'
        if path.exists() and time.time()-path.stat().st_mtime<CACHE_TTL:
            try: return parse(path.read_bytes())
            except Exception: pass
        try:
            with httpx.stream('GET',METADATA_URL,timeout=30,follow_redirects=False) as r:
                r.raise_for_status(); buffer=bytearray()
                for chunk in r.iter_bytes():
                    buffer.extend(chunk)
                    if len(buffer)>64*1024**2: raise ValueError('Download too large.')
            result=parse(bytes(buffer)); temp=None
            try:
                with tempfile.NamedTemporaryFile(dir=CACHE,delete=False) as f: temp=f.name; f.write(buffer)
                os.replace(temp,path)
            finally:
                if temp and os.path.exists(temp): os.unlink(temp)
            return result
        except Exception:
            if not path.exists(): raise
            df,meta=parse(path.read_bytes()); meta['stale_cache']=True; return df,meta
