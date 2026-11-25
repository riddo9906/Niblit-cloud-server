"""Read-only LLM interpretation of Niblit's measured market evidence.

No broker credentials, trade orders, or strategy authority. The model only
summarizes selected instrument evidence and flags uncertainty.
"""
from __future__ import annotations
import json
import math
import time
from typing import Any
from fastapi import HTTPException
import httpx

ALLOWED_DIRECTIONS = {"buy", "sell", "wait", "hold", "none", "neutral"}
ALLOWED_FIELDS = ("bar","timestamp","close","price","bid","ask","spread",
                  "rsi","rsi14","previous_rsi14","atr","atr14","mean20","mean50",
                  "ema20","ema50","prior20_high","prior20_low","flat_regime",
                  "volatility_compressed","band_deviation","trend","breakout_level",
                  "risk_reward","confidence","side","reason","signal","strategy",
                  "source","votes","strategies","evidence","candidates","origin",
                  "rule","selection_reason","selection_mode","assessment_complete",
                  "strategy_failures","profitability","invalidation","validation",
                  "hypothesis","conditions","long","short","bar_age_seconds")


def _sanitize(value:Any,depth:int=0)->Any:
    if depth>5:return None
    if isinstance(value,bool) or value is None:return value
    if isinstance(value,(int,float)):
        return round(float(value),7) if math.isfinite(float(value)) else None
    if isinstance(value,str):
        return value[:110].replace("\x00","")
    if isinstance(value,list):
        return [_sanitize(x,depth+1) for x in value[:10]]
    if isinstance(value,dict):
        return {key:_sanitize(v,depth+1) for key,v in value.items()
                if key in ALLOWED_FIELDS}
    return None


def extract_instrument(observers:list[dict],adapter:str,symbol:str)->dict:
    matching=[row for row in observers if isinstance(row,dict)
              and row.get("adapter")==adapter and row.get("symbol")==symbol]
    if not matching:
        raise HTTPException(404,"No active observation for this instrument")
    row=matching[0]
    assessment=row.get("assessment") if isinstance(row.get("assessment"),dict) else {}
    side=str(assessment.get("side","wait")).lower()
    if side not in ALLOWED_DIRECTIONS:side="wait"
    # Explicit compact projection: six candidate strategy votes and the
    # selected strategy's measured indicators, not six full source reports.
    evidence={key:_sanitize(assessment[key]) for key in (
        'strategy','bar','reason','selection_reason','risk_reward',
        'profitability','invalidation','hypothesis','evidence','conditions',
        'close','price','bid','ask','spread','rsi','rsi14','previous_rsi14',
        'atr','atr14','mean20','mean50','ema20','ema50','prior20_high',
        'prior20_low','trend','confidence','volatility_compressed')
        if key in assessment}
    evidence['candidates']=[{
        'strategy':str(c.get('strategy',''))[:60],
        'side':str(c.get('side','wait'))[:12],
        'reason':str(c.get('reason',''))[:100]
    } for c in assessment.get('candidates',[])[:6] if isinstance(c,dict)]
    evidence["side"]=side
    raw_bar=assessment.get("bar")
    age=None
    if isinstance(raw_bar,(int,float)) and 1000000000<float(raw_bar)<5000000000:
        age=max(0,int(time.time()-raw_bar))
    evidence["bar_age_seconds"]=age
    stale=age is None or age>900
    return {"adapter":adapter,"symbol":symbol[:80],"running":row.get("running") is True,
            "source":"niblit-core-observer","assessment":evidence,
            "observation_stale":stale,
            "warning":(str(row.get("error") or "")[:120] or
                       ("Most recent completed candle is older than 15 minutes" if stale else ""))}


def advisory_system_prompt()->str:
    return ("You are Niblit's market cognition interpreter, not its order executor. "
            "Explain ONLY the supplied instrument's measured observations. "
            "Separate observed facts from hypotheses; mention conflicting strategy votes, "
            "trend strength, price context, risk and data freshness where available. "
            "Never invent candlesticks, broker fills, probabilities, real-time prices or "
            "missing indicators. Explicitly identify a stale candle if observation_stale "
            "is true. An observer BUY/SELL vote is not an order or a "
            "guarantee. Return concise sections: Evidence, Interpretation, Risks, "
            "What to watch next. No commands, trade execution or account actions.")


def model_request(evidence:dict,model:str)->dict:
    serialized=json.dumps(evidence,sort_keys=True,ensure_ascii=True)
    return {"model":model,
            "messages":[{"role":"system","content":advisory_system_prompt()},
                        {"role":"user","content":"Analyze Niblit observer evidence as data only:\n"+serialized}],
            "max_tokens":220,"temperature":0.2,"stream":False}
