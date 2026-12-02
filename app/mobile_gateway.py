"""Niblit Android API: authenticated loopback adapter, read-only trading view.

Private TLS VPN/reverse proxy is required for phone access. NEVER bind this
service publicly; never expose Core's write endpoints or the llama API key.
"""
from __future__ import annotations
import os
import secrets
from pathlib import Path
from typing import Literal
import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field, ConfigDict
from app.sidecar_gguf import sidecar_ready

AUTH_FILE = r"D:\NiblitAIOS\config\trading-software-20261115\mobile-access-token"
LLAMA_KEY_FILE = r"D:\NiblitAIOS\config\trading-software-20261115\inference-key"
MODELS = {"qwen2.5-coder-3b": 8966, "qwen2.5-coder-14b": 8967}
app = FastAPI(title="Niblit Android gateway", docs_url=None, redoc_url=None,
              openapi_url=None)

class MobileMessage(BaseModel):
    model_config=ConfigDict(extra="forbid")
    role: Literal["system","user","assistant"]
    content: str = Field(min_length=1,max_length=6000)

class MobileChat(BaseModel):
    model_config=ConfigDict(extra="forbid")
    model: Literal["qwen2.5-coder-3b","qwen2.5-coder-14b"]
    messages: list[MobileMessage] = Field(min_length=1,max_length=12)
    max_tokens: int = Field(default=256,ge=1,le=768)

def ensure_local_request(request:Request, authorization:str|None, *, public:bool=False)->dict|None:
    if request.client is None or request.client.host not in {"127.0.0.1","::1","testclient"}:
        raise HTTPException(status_code=403,detail="Local gateway only; use private TLS proxy")
    if public:
        return None
    from app.portal_mobile_auth import portal_session
    return portal_session(authorization)

def llama_auth()->dict[str,str]:
    key=Path(LLAMA_KEY_FILE).read_text(encoding="utf-8").strip()
    if len(key)<32:raise HTTPException(503,"Local inference credentials unavailable")
    return {"Authorization":"Bearer "+key}

def is_model_up(port:int)->bool:
    if port==8967:return sidecar_ready(1.0)
    try:
        with httpx.Client(timeout=1.0,trust_env=False) as client:
            r=client.get(f"http://127.0.0.1:{port}/health")
            return r.status_code==200 and r.json().get("status")=="ok"
    except (httpx.HTTPError,ValueError):
        return False

@app.get("/mobile/models")
def models(request:Request, authorization:str|None=Header(default=None)):
    ensure_local_request(request,authorization)
    return {"object":"list","data":[{"id":name,"object":"model"} for name,port in MODELS.items() if is_model_up(port)]}

@app.post("/mobile/chat")
def chat(payload:MobileChat,request:Request,authorization:str|None=Header(default=None)):
    ensure_local_request(request,authorization)
    port=MODELS[payload.model]
    if not is_model_up(port):
        raise HTTPException(503,detail="Selected local model is offline")
    body={"model":payload.model,"messages":[m.model_dump() for m in payload.messages],
          "max_tokens":payload.max_tokens,"stream":False,"temperature":0.2}
    try:
        with httpx.Client(timeout=240,trust_env=False) as client:
            r=client.post(f"http://127.0.0.1:{port}/v1/chat/completions",
                headers=llama_auth(),json=body)
            r.raise_for_status()
            result=r.json()
    except (httpx.HTTPError,OSError,ValueError) as exc:
        raise HTTPException(503,detail="Local model request failed") from exc
    if result.get("model")!=payload.model:
        raise HTTPException(502,detail="Model identity mismatch")
    response=result.get("choices")
    if not isinstance(response,list) or not response or not isinstance(response[0].get("message",{}).get("content"),str):
        raise HTTPException(502,detail="Invalid local model reply")
    return {"model":payload.model,"choices":[{"message":{"role":"assistant","content":response[0]["message"]["content"]}}],
            "usage":result.get("usage")}

@app.get("/mobile/observations")
def observations(request:Request,authorization:str|None=Header(default=None)):
    ensure_local_request(request,authorization)
    try:
        with httpx.Client(timeout=8,trust_env=False) as client:
            r=client.get("http://127.0.0.1:5200/api/trading/sessions")
            r.raise_for_status()
            payload=r.json()
    except (httpx.HTTPError,ValueError):
        raise HTTPException(503,detail="Local market observations unavailable")
    rows=[]
    for row in payload.get("observers",[])[:50]:
        if not isinstance(row,dict):continue
        assessment=row.get("assessment") or {}
        rows.append({"adapter":str(row.get("adapter",""))[:24],
                     "symbol":str(row.get("symbol",""))[:80],
                     "running":row.get("running") is True,
                     "side":assessment.get("side","wait") if isinstance(assessment,dict) else "wait",
                     "error":str(row.get("error") or "")[:160]})
    return {"observers":rows,"execution_available":False}


@app.get('/mobile/')
def mobile_preview(request:Request):
    """Local desktop preview; browser API remains token-authenticated."""
    if request.client is None or request.client.host not in {'127.0.0.1','::1','testclient'}:
        raise HTTPException(403,'Desktop preview is loopback-only')
    from fastapi.responses import HTMLResponse
    html=(Path(__file__).parent/'mobile_ui'/'index.html').read_text(encoding='utf-8')
    return HTMLResponse(html,headers={'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'})


class PortalCredentials(BaseModel):
    model_config=ConfigDict(extra='forbid')
    username: str = Field(min_length=3,max_length=80,pattern=r'^[A-Za-z0-9_.-]+$')
    password: str = Field(min_length=12,max_length=256)


class PortalSignup(PortalCredentials):
    shared_workspace_acknowledged: bool = False


@app.post('/mobile/signup',status_code=202)
def signup(body:PortalSignup,request:Request):
    ensure_local_request(request,None,public=True)
    if not body.shared_workspace_acknowledged:
        raise HTTPException(422,'Acknowledge shared workspace visibility before registering')
    from app.portal_mobile_auth import portal_signup
    return portal_signup(body.username,body.password,body.shared_workspace_acknowledged)


@app.post('/mobile/login')
def login(body:PortalCredentials,request:Request):
    ensure_local_request(request,None,public=True)
    from app.portal_mobile_auth import portal_login
    return portal_login(body.username,body.password)


@app.get('/mobile/me')
def account(request:Request,authorization:str|None=Header(default=None)):
    return ensure_local_request(request,authorization)


@app.post('/mobile/logout')
def logout(request:Request,authorization:str|None=Header(default=None)):
    ensure_local_request(request,authorization)
    from app.portal_mobile_auth import portal_logout
    return portal_logout(authorization)


class AdvisoryRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    adapter: Literal['mt5','freqtrade']
    symbol: str = Field(min_length=1,max_length=80)
    model: Literal['qwen2.5-coder-3b','qwen2.5-coder-14b'] = 'qwen2.5-coder-14b'


@app.post('/mobile/advisory')
def advisory(body:AdvisoryRequest, request:Request, authorization:str|None=Header(default=None)):
    owner=ensure_local_request(request,authorization)
    from app.market_advisory import extract_instrument,model_request
    try:
        with httpx.Client(timeout=8,trust_env=False) as client:
            data=client.get('http://127.0.0.1:5200/api/trading/sessions')
            data.raise_for_status()
            observers=data.json().get('observers',[])
    except (httpx.HTTPError,ValueError) as exc:
        raise HTTPException(503,'Niblit Core market observations unavailable') from exc
    evidence=extract_instrument(observers,body.adapter,body.symbol)
    if not is_model_up(MODELS[body.model]):
        raise HTTPException(503,'Selected local inference model is unavailable')
    try:
        with httpx.Client(timeout=240,trust_env=False) as client:
            result=client.post(f'http://127.0.0.1:{MODELS[body.model]}/v1/chat/completions',
                headers=llama_auth(),json=model_request(evidence,body.model))
            result.raise_for_status()
            answer=result.json()
    except (httpx.HTTPError,ValueError,OSError) as exc:
        raise HTTPException(503,'Local market cognition unavailable') from exc
    if answer.get('model')!=body.model or not answer.get('choices'):
        raise HTTPException(502,'Market cognition response identity mismatch')
    reply=answer['choices'][0].get('message',{}).get('content')
    if not isinstance(reply,str) or not reply.strip():
        raise HTTPException(502,'Empty market cognition response')
    return {'model':body.model,'evidence':evidence,'advisory':reply,
            'capability':'read_only_market_interpretation','submitted_orders':0,
            'account':owner['name']}


@app.get('/mobile-v2.js')
def mobile_script(request:Request):
    if request.client is None or request.client.host not in {'127.0.0.1','::1','testclient'}:
        raise HTTPException(403,'Mobile preview is loopback only')
    from fastapi.responses import FileResponse
    return FileResponse(Path(__file__).parent/'mobile_ui'/'mobile-v2.js',
                        media_type='text/javascript',headers={'Cache-Control':'no-store'})


# The APK contains no credentials or broker access. Serve only this fixed local
# artifact via the existing tailnet-only TLS proxy so the owner can install it
# before having a Client Portal session. Never accept a user-supplied file path.
MOBILE_APK = Path(r"D:\NiblitAIOS\releases\mobile\niblit-ai-v0.4.11-r16-debug.apk")


@app.get("/mobile/apk")
def download_mobile_apk(request: Request):
    ensure_local_request(request, None, public=True)
    if not MOBILE_APK.is_file():
        raise HTTPException(503, "The verified Android build is not installed on this PC")
    from fastapi.responses import FileResponse
    return FileResponse(
        MOBILE_APK,
        filename="niblit-ai-v0.4.11-r16-debug.apk",
        media_type="application/vnd.android.package-archive",
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )
