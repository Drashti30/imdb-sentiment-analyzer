"""Binary sentiment training, independent calibration and inference."""
import hashlib
import html
import re
import time
import unicodedata
from functools import lru_cache
from threading import RLock
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from config import *

LOCK = RLock()
NAMES = {'logistic': 'Logistic regression', 'bayes': 'Complement Naive Bayes'}

def normalize(text):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', html.unescape(unicodedata.normalize('NFKC', text)))).strip()

def validate(text):
    if not isinstance(text, str) or len(text) > MAX_TEXT:
        raise ValueError(f'Review must be text of at most {MAX_TEXT} characters.')
    text = normalize(text)
    if not text or len(text) > MAX_TEXT or not any(c.isalpha() for c in text):
        raise ValueError('Enter a readable review.')
    return text

def decision(p, threshold=THRESHOLD):
    p, threshold = float(p), float(threshold)
    if not 0 <= p <= 1 or not .5 <= threshold <= .99:
        raise ValueError('Invalid probability or threshold.')
    return 'Uncertain' if max(p, 1-p) < threshold or p == .5 else ('Positive' if p > .5 else 'Negative')

def load_dataset(path=DATA_FILE):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    raw = pd.read_csv(path, usecols=['review', 'sentiment'])
    df = raw.dropna().copy()
    df['review'] = df.review.astype(str).map(normalize)
    df['sentiment'] = df.sentiment.astype(str).str.strip().str.lower()
    df = df[df.sentiment.isin(['positive','negative']) & df.review.str.len().between(1, MAX_TEXT) & df.review.map(lambda x: any(c.isalpha() for c in x))].copy()
    df['key'] = df.review.str.casefold()
    conflicts = df.groupby('key').sentiment.nunique()
    df = df[~df.key.isin(conflicts[conflicts > 1].index)].drop_duplicates('key').sort_values('key')
    df['label'] = df.sentiment.map({'negative':0,'positive':1})
    if df.label.nunique()!=2 or df.label.value_counts().min()<20:
        raise ValueError('At least 20 distinct reviews per class are required.')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('Dataset changed during ingestion.')
    return df, {'sha256':digest,'original_rows':len(raw),'usable_rows':len(df),'removed_rows':len(raw)-len(df),'class_counts':{str(k):int(v) for k,v in df.sentiment.value_counts().items()}}

class Engine:
    def __init__(self,path=DATA_FILE):
        df,self.metadata=load_dataset(path)
        x=df.review.to_numpy(); y=df.label.to_numpy()
        self.x_train,x_other,self.y_train,y_other=train_test_split(x,y,test_size=.30,stratify=y,random_state=SEED)
        self.x_cal,self.x_test,self.y_cal,self.y_test=train_test_split(x_other,y_other,test_size=.5,stratify=y_other,random_state=SEED)
        self.base={}; self.models={}; self.training={}
        for key, clf in [('logistic',LogisticRegression(max_iter=2000,random_state=SEED)),('bayes',ComplementNB(alpha=.5))]:
            start=time.perf_counter()
            pipe=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_df=.98,max_features=120000,sublinear_tf=True,strip_accents='unicode',dtype=np.float32)),('classifier',clf)])
            pipe.fit(self.x_train,self.y_train)
            calibrated=CalibratedClassifierCV(FrozenEstimator(pipe),method='sigmoid').fit(self.x_cal,self.y_cal)
            self.base[key]=pipe; self.models[key]=calibrated
            self.training[key]={'seconds':time.perf_counter()-start,'features':len(pipe.named_steps['tfidf'].vocabulary_)}
        self.metadata.update({'seed':SEED,'train':len(self.x_train),'calibration':len(self.x_cal),'test':len(self.x_test),'training':self.training,'version':VERSION})
    def probabilities(self,texts,model='logistic',calibrated=True):
        estimator=(self.models if calibrated else self.base)[model]
        index=list(estimator.classes_).index(1)
        return estimator.predict_proba(texts)[:,index]
    def predict(self,text,model='logistic',threshold=THRESHOLD):
        text=validate(text); start=time.perf_counter()
        p=float(self.probabilities([text],model)[0]); elapsed=(time.perf_counter()-start)*1000
        return {'model':NAMES[model],'sentiment':decision(p,threshold),'positive_probability':p,'negative_probability':1-p,'confidence':max(p,1-p),'latency_ms':elapsed,'calibrated':True}
    def batch(self,texts,model='logistic',threshold=THRESHOLD):
        if not 1<=len(texts)<=MAX_ROWS: raise ValueError(f'Batch size must be 1–{MAX_ROWS}.')
        rows=[]; valid=[]; indices=[]
        for i,text in enumerate(texts):
            try:
                valid.append(validate(text)); indices.append(i); rows.append({'row':i+1,'status':'ok'})
            except ValueError as e: rows.append({'row':i+1,'status':'invalid','error':str(e)})
        if valid:
            for i,p in zip(indices,self.probabilities(valid,model),strict=True):
                rows[i].update(sentiment=decision(p,threshold),positive_probability=float(p),negative_probability=float(1-p))
        return pd.DataFrame(rows)

@lru_cache(maxsize=1)
def _engine(): return Engine()

def get_engine():
    with LOCK: return _engine()
