"""Read-only analytical queries and aggregate review reporting."""
import duckdb
import pandas as pd

def market_summary(df):
    with duckdb.connect(':memory:') as conn:
        conn.register('titles',df)
        return conn.execute('SELECT type, count(*) AS titles, avg(rating) AS mean_rating, sum(votes) AS total_votes FROM titles GROUP BY type ORDER BY titles DESC').df()

def yearly_summary(df):
    with duckdb.connect(':memory:') as conn:
        conn.register('titles',df)
        return conn.execute('SELECT year, count(*) AS titles, avg(rating) AS mean_rating FROM titles GROUP BY year ORDER BY year').df()

def search_titles(df,query='',kind='All',minimum_votes=1000):
    mask=df.title.astype(str).str.contains(str(query),case=False,regex=False)&df.votes.ge(int(minimum_votes))
    if kind!='All': mask &= df.type.eq(kind)
    if 'is_adult' in df: mask &= pd.to_numeric(df.is_adult,errors='coerce').eq(0)
    return df.loc[mask,['id','title','type','year','rating','votes','genres']].sort_values(['rating','votes'],ascending=False).head(100)

def batch_summary(df):
    if 'sentiment' not in df: return pd.DataFrame(columns=['sentiment','count'])
    return df.sentiment.fillna('Invalid').value_counts().rename_axis('sentiment').reset_index(name='count')
