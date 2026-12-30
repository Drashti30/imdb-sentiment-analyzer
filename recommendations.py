"""Transparent metadata-based recommendations, not collaborative filtering."""
import numpy as np
import pandas as pd

def tokens(value): return {s.strip().casefold() for s in str(value).split(',') if s.strip() and s.strip().lower()!='nan'}
def overlap(a,b): return len(a&b)/len(a|b) if a|b else 0.0

def recommend(df,title_id,limit=10):
    match=df[df.id.eq(str(title_id))]
    if match.empty: raise ValueError('Unknown IMDb title ID.')
    seed=match.iloc[0]; genres=tokens(seed.genres); cast=tokens(seed.get('cast',''))
    candidates=df[df.id.ne(seed.id)&df.votes.ge(1000)].copy()
    if 'is_adult' in candidates: candidates=candidates[pd.to_numeric(candidates.is_adult,errors='coerce').eq(0)].copy()
    candidates['genre_similarity']=candidates.genres.map(lambda g:overlap(genres,tokens(g)))
    candidates=candidates[candidates.genre_similarity.gt(0)].copy()
    candidates['cast_similarity']=candidates.get('cast',pd.Series('',index=candidates.index)).map(lambda c:overlap(cast,tokens(c)))
    prior=float(df.rating.mean()); votes=candidates.votes
    candidates['adjusted_rating']=(votes*candidates.rating+1000*prior)/(votes+1000)
    candidates['score']=.5*candidates.genre_similarity+.2*candidates.cast_similarity+.2*candidates.adjusted_rating/10+.1*np.exp(-abs(candidates.year-seed.year)/20)
    return candidates.sort_values(['score','id'],ascending=[False,True])[['id','title','year','genres','rating','score','genre_similarity','cast_similarity']].head(max(1,min(int(limit),50)))
