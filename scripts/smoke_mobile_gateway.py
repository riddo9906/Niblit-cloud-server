"""Local smoke check for Niblit mobile gateway; never prints secret token."""
from pathlib import Path
import httpx

TOKEN_FILE = Path(r"D:\NiblitAIOS\config\trading-software-20261115\mobile-access-token")
BASE = "http://127.0.0.1:8214"

def main():
    headers={"Authorization":"Bearer "+TOKEN_FILE.read_text(encoding="utf-8").strip()}
    with httpx.Client(trust_env=False,timeout=120) as client:
        r=client.get(BASE+"/mobile/models",headers=headers)
        print("MODEL_CATALOG",r.status_code,
              [m["id"] for m in r.json().get("data",[])] if r.status_code==200 else [])
        r=client.post(BASE+"/mobile/chat",headers=headers,json={
            "model":"qwen2.5-coder-14b",
            "messages":[{"role":"user","content":"Reply with exactly NIBLIT."}],
            "max_tokens":24})
        if r.status_code==200:
            data=r.json()
            print("14B_CHAT",r.status_code,data.get("model"),
                  repr(data.get("choices",[{}])[0].get("message",{}).get("content","")[:120]))
        else:
            print("14B_CHAT_ERROR",r.status_code)
        obs=client.get(BASE+"/mobile/observations",headers=headers)
        print("OBSERVATION",obs.status_code,
              len(obs.json().get("observers",[])) if obs.status_code==200 else "Core unavailable")
        assert r.status_code==200 and r.json().get("model")=="qwen2.5-coder-14b"
        assert client.get(BASE+"/mobile/models").status_code==401

if __name__=="__main__":
    main()
