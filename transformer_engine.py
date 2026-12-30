"""Optional pretrained transformer; no remote custom code."""
from functools import lru_cache
from threading import RLock
import time
import numpy as np
from config import ENABLE_TRANSFORMER, MODEL_ID, MODEL_REVISION, THRESHOLD
from engine import validate, decision
LOCK=RLock()

@lru_cache(maxsize=1)
def load():
    if not ENABLE_TRANSFORMER: raise RuntimeError('Transformer disabled in configuration.')
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=MODEL_REVISION,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL_ID,revision=MODEL_REVISION,trust_remote_code=False,use_safetensors=True).eval()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    labels={str(v).lower():int(k) for k,v in model.config.id2label.items()}
    if set(labels)!={'positive','negative'}: raise ValueError('Unexpected transformer label mapping.')
    return tokenizer,model,device,labels['positive']

def probabilities(texts):
    import torch
    with LOCK:
        tokenizer,model,device,index=load()
        result=[]
        for i in range(0,len(texts),8):
            batch=[validate(t) for t in texts[i:i+8]]
            inputs=tokenizer(batch,padding=True,truncation=True,max_length=512,return_tensors='pt').to(device)
            with torch.inference_mode():
                result.extend(torch.softmax(model(**inputs).logits.float(),dim=-1)[:,index].cpu().numpy())
        return np.asarray(result,dtype=float)

def predict(text,threshold=THRESHOLD):
    text=validate(text)
    with LOCK:
        tokenizer,model,device,_=load()
        tokens=len(tokenizer(text,truncation=False,verbose=False)['input_ids'])
        start=time.perf_counter(); p=float(probabilities([text])[0]); elapsed=(time.perf_counter()-start)*1000
    return {'model':'DistilBERT','checkpoint':MODEL_ID,'revision':getattr(model.config,'_commit_hash',None),'sentiment':decision(p,threshold),'positive_probability':p,'negative_probability':1-p,'confidence':max(p,1-p),'latency_ms':elapsed,'calibrated':False,'tokens':tokens,'truncated':tokens>512,'device':device}
