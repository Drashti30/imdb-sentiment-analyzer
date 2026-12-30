"""Common-sample benchmarks, reliability and selective classification."""
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, average_precision_score, brier_score_loss, log_loss, confusion_matrix, roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split
from config import SEED, THRESHOLD
from engine import get_engine

def evaluate(y,p,threshold=THRESHOLD):
    y=np.asarray(y); p=np.asarray(p,dtype=float)
    if y.ndim!=1 or p.shape!=y.shape or set(np.unique(y))!={0,1} or not np.all(np.isfinite(p)) or np.any((p<0)|(p>1)): raise ValueError('Invalid binary evaluation arrays.')
    pred=(p>=.5).astype(int); confidence=np.maximum(p,1-p); accepted=(confidence>=threshold)&(p!=.5)
    bins=np.minimum((p*15).astype(int),14)
    ece=sum(float(mask.mean())*abs(float(p[mask].mean()-y[mask].mean())) for i in range(15) if (mask:=bins==i).any())
    rng=np.random.default_rng(SEED); correct=(pred==y); boots=[correct[rng.integers(0,len(y),len(y))].mean() for _ in range(300)]
    fpr,tpr,_=roc_curve(y,p); precision,recall,_=precision_recall_curve(y,p); observed,expected=calibration_curve(y,p,n_bins=15)
    return {'samples':len(y),'accuracy':accuracy_score(y,pred),'accuracy_ci95':np.quantile(boots,[.025,.975]).tolist(),'balanced_accuracy':balanced_accuracy_score(y,pred),'macro_f1':f1_score(y,pred,average='macro'),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'roc_auc':roc_auc_score(y,p),'average_precision':average_precision_score(y,p),'brier':brier_score_loss(y,p),'log_loss':log_loss(y,p),'ece':ece,'coverage':float(accepted.mean()),'accepted_accuracy':float(correct[accepted].mean()) if accepted.any() else None,'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist(),'roc':{'fpr':fpr.tolist(),'tpr':tpr.tolist()},'pr':{'precision':precision.tolist(),'recall':recall.tolist()},'calibration':{'expected':expected.tolist(),'observed':observed.tolist()}}

def benchmark(include_transformer=False,threshold=THRESHOLD):
    engine=get_engine(); x,y=engine.x_test,engine.y_test
    if include_transformer and len(y)>500:
        idx,_=train_test_split(np.arange(len(y)),train_size=500,stratify=y,random_state=SEED); idx=np.sort(idx); x,y=x[idx],y[idx]
    report={}
    for key in engine.models:
        for calibrated in (False,True):
            start=time.perf_counter(); p=engine.probabilities(x,key,calibrated); elapsed=time.perf_counter()-start
            report[f'{key} / '+('calibrated' if calibrated else 'raw')]={**evaluate(y,p,threshold),'batch_ms':elapsed*1000,'samples_per_second':len(y)/max(elapsed,1e-12)}
    if include_transformer:
        from transformer_engine import probabilities
        probabilities([str(x[0])]); start=time.perf_counter(); p=probabilities(x); elapsed=time.perf_counter()-start
        report['distilbert / raw']={**evaluate(y,p,threshold),'batch_ms':elapsed*1000,'samples_per_second':len(y)/max(elapsed,1e-12)}
    return {'experiment':engine.metadata,'threshold':threshold,'same_sample_count':len(y),'results':report,'limitations':'Bootstrap intervals describe sample uncertainty only. Transformer pretraining overlap cannot be excluded. Timing is batch wall time, not request SLA.'}
