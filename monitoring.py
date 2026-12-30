"""Bounded, in-memory request telemetry; no review storage."""
from collections import deque
from threading import Lock
import numpy as np
LOCK=Lock(); EVENTS=deque(maxlen=1000)

def record(model,ms,success=True,abstained=False):
    with LOCK: EVENTS.append((model,float(ms),bool(success),bool(abstained)))

def summary():
    with LOCK: rows=list(EVENTS)
    output=[]
    for model in sorted({r[0] for r in rows}):
        subset=[r for r in rows if r[0]==model]; good=[r for r in subset if r[2]]; timings=[r[1] for r in good]
        output.append({'model':model,'requests':len(subset),'errors':len(subset)-len(good),'abstentions':sum(r[3] for r in good),'p50_ms':float(np.percentile(timings,50)) if timings else None,'p95_ms':float(np.percentile(timings,95)) if timings else None,'p99_ms':float(np.percentile(timings,99)) if timings else None})
    return output
