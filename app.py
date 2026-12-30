"""IMDb Movie Review Sentiment Analyzer. Run with python app.py."""
import json
import logging
import tempfile
from pathlib import Path
import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from config import TITLE, ROOT, MAX_UPLOAD, MAX_ROWS, ENABLE_TRANSFORMER, THRESHOLD
from engine import get_engine, NAMES
from evaluation import benchmark
from explainability import explain
from ingestion import load_metadata
from analytics import market_summary, yearly_summary, search_titles, batch_summary
from recommendations import recommend
from monitoring import record, summary

logging.basicConfig(level=logging.INFO)
LOG=logging.getLogger(__name__)
MODELS=list(NAMES)+(['distilbert'] if ENABLE_TRANSFORMER else [])

def guarded(fn):
    from functools import wraps
    @wraps(fn)
    def call(*args,**kwargs):
        try: return fn(*args,**kwargs)
        except (ValueError,FileNotFoundError) as exc: raise gr.Error(str(exc)) from None
        except Exception:
            LOG.exception('Operation failed'); raise gr.Error('Operation unavailable. Check configuration and server logs.') from None
    return call

@guarded
def analyze(text,model,threshold):
    try:
        if model=='distilbert':
            from transformer_engine import predict
            result=predict(text,threshold)
        else: result=get_engine().predict(text,model,threshold)
        record(model,result['latency_ms'],True,result['sentiment']=='Uncertain')
    except Exception:
        record(model,0,False); raise
    attribution,details=explain(text) if model=='logistic' else (pd.DataFrame(),{'note':'Linear attribution is available for logistic regression only.'})
    return result,{'Positive':result['positive_probability'],'Negative':result['negative_probability']},attribution,details

@guarded
def compare(text,threshold):
    rows=[get_engine().predict(text,key,threshold) for key in NAMES]
    if ENABLE_TRANSFORMER:
        from transformer_engine import predict
        rows.append(predict(text,threshold))
    return pd.DataFrame(rows),{'agreement':len({r['sentiment'] for r in rows})==1,'note':'Transformer softmax is not calibrated; agreement is not evidence of correctness.'}

@guarded
def evaluate_models(include,threshold):
    report=benchmark(include,threshold); rows=[]; roc=go.Figure(); reliability=go.Figure(); pr=go.Figure()
    for name,r in report['results'].items():
        rows.append({'model':name,**{k:v for k,v in r.items() if isinstance(v,(int,float)) or v is None}})
        roc.add_scatter(x=r['roc']['fpr'],y=r['roc']['tpr'],name=name,mode='lines'); reliability.add_scatter(x=r['calibration']['expected'],y=r['calibration']['observed'],name=name,mode='lines+markers'); pr.add_scatter(x=r['pr']['recall'],y=r['pr']['precision'],name=name,mode='lines')
    for fig,title,x,y in [(roc,'ROC curve','False positive rate','True positive rate'),(reliability,'Reliability','Mean predicted probability','Observed positive fraction'),(pr,'Precision–recall','Recall','Precision')]: fig.update_layout(title=title,xaxis_title=x,yaxis_title=y,template='plotly_dark')
    reliability.add_scatter(x=[0,1],y=[0,1],name='Ideal',mode='lines',line={'dash':'dash'})
    return pd.DataFrame(rows),roc,reliability,pr,report

@guarded
def batch(path,model,threshold):
    if not path: raise ValueError('Upload a CSV containing a review column.')
    if Path(path).stat().st_size>MAX_UPLOAD: raise ValueError('CSV exceeds 10 MiB.')
    frame=pd.read_csv(path,usecols=['review'],nrows=MAX_ROWS+1)
    result=get_engine().batch(frame.review.tolist(),model,threshold); distribution=batch_summary(result)
    return result,px.bar(distribution,x='sentiment',y='count',template='plotly_dark')

@guarded
def metadata_overview():
    df,meta=load_metadata(); annual=yearly_summary(df)
    return meta,market_summary(df),px.line(annual,x='year',y='titles',title='Titles by release year (filtered catalog)',template='plotly_dark')

@guarded
def title_search(query,kind,votes): return search_titles(load_metadata()[0],query,kind,votes)
@guarded
def recommendations(title_id,count): return recommend(load_metadata()[0],title_id,count)

@guarded
def robustness(threshold):
    cases=[('Positive','A superb film with wonderful acting.'),('Negative','A painfully dull and terrible film.'),('Negation','I did not enjoy this movie.'),('Negation','It was not a bad film.'),('Sarcasm','Wonderful, another two hours wasted.'),('Mixed','Great acting but a terrible plot.'),('Domain shift','The package arrived damaged.')]
    return pd.DataFrame([{'case':kind,'example':text,**get_engine().predict(text,key,threshold)} for kind,text in cases for key in NAMES])

with gr.Blocks(title=TITLE,analytics_enabled=False) as app:
    gr.Markdown(f'# {TITLE}\nApplied NLP · Model evaluation · Entertainment analytics\n**Drashti Mehta** | [Portfolio](https://drashti-mehta-portfolio-ebon.vercel.app)')
    gr.Markdown('English movie reviews. Binary classification with abstention, not a learned neutral class. Do not submit private information. Metadata functions are opt-in.')
    with gr.Tab('Analyze'):
        text=gr.Textbox(label='Movie review',lines=7); model=gr.Dropdown(MODELS,value='logistic',label='Model'); threshold=gr.Slider(.5,.99,value=THRESHOLD,step=.01,label='Abstention threshold')
        with gr.Row(): run=gr.Button('Analyze',variant='primary'); cmp=gr.Button('Compare models')
        result=gr.JSON(label='Prediction'); probability=gr.Label(label='Binary probabilities'); attribution=gr.Dataframe(label='Raw logit feature contributions',interactive=False); details=gr.JSON(label='Attribution details'); comparisons=gr.Dataframe(label='Comparison',interactive=False); consensus=gr.JSON()
        run.click(analyze,[text,model,threshold],[result,probability,attribution,details]); cmp.click(compare,[text,threshold],[comparisons,consensus]); gr.Examples([['I loved the performances and the story.'],['The plot was boring and the acting was terrible.'],['Great visuals, but the story was disappointing.']],text)
    with gr.Tab('Evaluation'):
        include=gr.Checkbox(False,label='Include transformer (optional, slower)',interactive=ENABLE_TRANSFORMER); cutoff=gr.Slider(.5,.99,value=THRESHOLD,step=.01,label='Threshold'); evaluate_button=gr.Button('Run held-out benchmark',variant='primary'); metrics=gr.Dataframe(interactive=False); roc=gr.Plot(); reliability=gr.Plot(); pr=gr.Plot(); report=gr.JSON(label='Full report including confusion matrices')
        evaluate_button.click(evaluate_models,[include,cutoff],[metrics,roc,reliability,pr,report]); gr.Markdown('All models use the same evaluation sample per run. Avoid tuning against the test set. Metrics are computed, not hardcoded.')
    with gr.Tab('Batch reviews'):
        upload=gr.File(file_types=['.csv'],type='filepath',label='CSV with review column'); batch_model=gr.Dropdown(list(NAMES),value='logistic'); batch_threshold=gr.Slider(.5,.99,value=THRESHOLD,step=.01); batch_button=gr.Button('Analyze batch'); batch_result=gr.Dataframe(interactive=False); batch_chart=gr.Plot(); batch_button.click(batch,[upload,batch_model,batch_threshold],[batch_result,batch_chart])
    with gr.Tab('Robustness'):
        robust_threshold=gr.Slider(.5,.99,value=THRESHOLD,step=.01); robust_button=gr.Button('Run diagnostic examples'); robust_result=gr.Dataframe(interactive=False); robust_button.click(robustness,robust_threshold,robust_result); gr.Markdown('Illustrative diagnostics, not a statistically representative benchmark.')
    with gr.Tab('Entertainment analytics'):
        refresh=gr.Button('Load metadata'); meta=gr.JSON(); markets=gr.Dataframe(interactive=False); annual=gr.Plot(); refresh.click(metadata_overview,None,[meta,markets,annual]); query=gr.Textbox(label='Title search'); kind=gr.Dropdown(['All','movie','tv_series','tv_episode','tv_miniseries','tv_movie','short'],value='All'); votes=gr.Number(value=1000,label='Minimum votes',precision=0); search=gr.Button('Search'); titles=gr.Dataframe(interactive=False); search.click(title_search,[query,kind,votes],titles); gr.Markdown('Catalog selection is biased toward highly voted titles. Counts and votes are not revenue, viewership or market share.')
    with gr.Tab('Recommendations'):
        title_id=gr.Textbox(label='IMDb title ID'); count=gr.Slider(1,50,value=10,step=1); recommend_button=gr.Button('Find similar titles'); recommended=gr.Dataframe(interactive=False); recommend_button.click(recommendations,[title_id,count],recommended); gr.Markdown('Content similarity uses genres, cast, year and vote-adjusted ratings. No personalization or collaborative filtering is claimed.')
    with gr.Tab('Model & data governance'):
        details_button=gr.Button('Load experiment metadata'); experiment=gr.JSON(); details_button.click(guarded(lambda:get_engine().metadata),None,experiment); monitor_button=gr.Button('Refresh inference telemetry'); telemetry=gr.Dataframe(interactive=False); monitor_button.click(lambda:pd.DataFrame(summary()),None,telemetry); gr.Markdown('Telemetry covers single-review inference in the current process only. Review text is not retained by application telemetry; hosting infrastructure may log requests. No clinical or high-stakes use.')

if __name__=='__main__':
    app.queue(max_size=16,default_concurrency_limit=1).launch(theme=gr.themes.Soft(primary_hue='blue',neutral_hue='slate'),css=(ROOT/'styles.css').read_text(),share=False,show_error=False,max_file_size='10mb')
