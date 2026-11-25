"""Real local Portal -> mobile gateway -> 14B integration check.

Reads owner credentials from private D: bootstrap file and never logs passwords
or issued session tokens.
"""
from pathlib import Path
import httpx

FILE = Path(r"D:\NiblitAIOS\config\client-portal\owner-initial-credentials.txt")
BASE = "http://127.0.0.1:8214"

def credentials():
    text=FILE.read_text(encoding="utf-8").splitlines()
    values={}
    for line in text:
        if line.startswith("Username: "):values["username"]=line.split(": ",1)[1].strip()
        if line.startswith("Password: "):values["password"]=line.split(": ",1)[1].strip()
    if len(values)!=2:raise RuntimeError("Portal bootstrap credentials are unavailable")
    return values

def main():
    with httpx.Client(timeout=120,trust_env=False) as client:
        preview=client.get(BASE+"/mobile/")
        js=client.get(BASE+"/mobile-v2.js")
        print("PREVIEW_HTTP",preview.status_code,"MOBILE_JS_HTTP",js.status_code)
        assert preview.status_code==200 and js.status_code==200
        assert client.get(BASE+"/mobile/models").status_code==401
        login=client.post(BASE+"/mobile/login",json=credentials())
        print("PORTAL_LOGIN_HTTP",login.status_code)
        assert login.status_code==200,login.text[:200]
        data=login.json()
        assert data["session_source"]=="niblit_client_portal"
        headers={"Authorization":"Bearer "+data["session_token"]}
        profile=client.get(BASE+"/mobile/me",headers=headers)
        assert profile.status_code==200
        user=profile.json()
        print("ACCOUNT",user["name"],"ROLE",user["role"],
              "UNIQUE_ID_LENGTH",len(user.get("account_id","")))
        assert len(user.get("account_id",""))==32
        catalog=client.get(BASE+"/mobile/models",headers=headers)
        print("MODEL_CATALOG_HTTP",catalog.status_code,
              [x["id"] for x in catalog.json().get("data",[])])
        assert "qwen2.5-coder-14b" in [x["id"] for x in catalog.json()["data"]]
        reply=client.post(BASE+"/mobile/chat",headers=headers,json={
            "model":"qwen2.5-coder-14b",
            "messages":[{"role":"user","content":"Reply with exactly NIBLIT"}],
            "max_tokens":32})
        print("LLM_CHAT_HTTP",reply.status_code,
              "MODEL",reply.json().get("model"),
              "ANSWER",repr(reply.json().get("choices",[{}])[0].get("message",{}).get("content","")[:90]))
        assert reply.status_code==200 and reply.json().get("model")=="qwen2.5-coder-14b"
        obs=client.get(BASE+"/mobile/observations",headers=headers)
        print("MARKETS_HTTP",obs.status_code,
              "OBSERVERS",len(obs.json().get("observers",[])) if obs.status_code==200 else "Core currently unavailable")
        if obs.status_code==200:
            selected=next((r for r in obs.json().get("observers",[])
                           if r.get("adapter")=="mt5" and r.get("symbol")=="BTCUSDm"),None)
            if selected:
                advice=client.post(BASE+"/mobile/advisory",headers=headers,json={
                    "adapter":"mt5","symbol":"BTCUSDm","model":"qwen2.5-coder-14b"})
                print("MARKET_ADVISORY_HTTP",advice.status_code)
                if advice.status_code==200:
                    report=advice.json()
                    indicators=report.get("evidence",{}).get("assessment",{}).get("evidence",{})
                    print("ADVISORY_MODEL",report.get("model"),"INDICATORS",sorted(indicators),
                          "STALE",report.get("evidence",{}).get("observation_stale"),
                          "ORDERS",report.get("submitted_orders"))
                    print("ADVISORY_EXCERPT",repr(report.get("advisory","")[:500]))
                    assert report.get("model")=="qwen2.5-coder-14b"
                    assert report.get("submitted_orders")==0
                    assert "rsi14" in indicators and "mean20" in indicators
                else:
                    print("ADVISORY_ERROR",advice.text[:300])
                    raise AssertionError("Live market advisory failed")
        logout=client.post(BASE+"/mobile/logout",headers=headers,json={})
        print("LOGOUT_HTTP",logout.status_code)
        assert logout.status_code==200
        print("REVOKED_SESSION_HTTP",client.get(BASE+"/mobile/me",headers=headers).status_code)
        assert client.get(BASE+"/mobile/me",headers=headers).status_code==401

if __name__=="__main__":main()
