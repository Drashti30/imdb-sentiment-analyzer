"""Exact additive contributions to the uncalibrated linear logit."""
import pandas as pd
from engine import get_engine, validate

def explain(text,top=15):
    text=validate(text); pipe=get_engine().base['logistic']; vec=pipe.named_steps['tfidf']; clf=pipe.named_steps['classifier']; row=vec.transform([text]).tocsr(); indices=row.indices
    values=row.data*clf.coef_[0,indices]
    df=pd.DataFrame({'feature':vec.get_feature_names_out()[indices],'logit_contribution':values}); df['magnitude']=df.logit_contribution.abs()
    return df.sort_values('magnitude',ascending=False).head(top).drop(columns='magnitude'), {'intercept':float(clf.intercept_[0]),'all_contributions_sum':float(values.sum()),'raw_logit':float(clf.decision_function(row)[0]),'note':'Attribution is to the raw linear logit, not calibrated probability or causation.'}
