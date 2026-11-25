/* Niblit desktop/mobile preview: same Client Portal identity as native Android. */
(() => {
  "use strict";
  const el = id => document.getElementById(id);
  let bearer = "";
  let availableMarkets = [];
  const models = el("models");
  // On a phone the browser must call the same private HTTPS origin that
  // served this page; 127.0.0.1 would incorrectly refer to the phone itself.
  if (location.protocol === "https:") el("base").value = location.origin;
  function setStatus(message, online = false) {
    el("status").textContent = message;
    el("badge").textContent = online ? "Portal connected" : "Disconnected";
  }
  function origin() {
    const raw = el("base").value.trim().replace(/\/+$/, "");
    if (!/^https:\/\//.test(raw) && raw !== "http://127.0.0.1:8214")
      throw Error("Use private HTTPS or the desktop loopback preview");
    const url = new URL(raw);
    if (url.username || url.password || url.pathname !== "/" || url.search || url.hash)
      throw Error("The gateway address must be an origin without credentials or a path");
    return raw;
  }
  async function api(path, body = undefined, publicRequest = false) {
    if (!publicRequest && !bearer) throw Error("Sign in with your Client Portal account first");
    const response = await fetch(origin() + path, {
      method: body === undefined ? "GET" : "POST",
      headers: {
        "Content-Type": "application/json",
        ...(publicRequest ? {} : {"Authorization": "Bearer " + bearer})
      },
      body: body === undefined ? undefined : JSON.stringify(body)
    });
    let data = {};
    try { data = await response.json(); } catch {}
    if (!response.ok) throw Error((data.detail && String(data.detail)) || "Gateway HTTP " + response.status);
    return data;
  }
  function bubble(role, content) {
    const entry = document.createElement("div");
    entry.className = "bubble " + role;
    entry.textContent = content;
    el("messages").append(entry);
    el("messages").scrollTop = el("messages").scrollHeight;
  }
  async function discover() {
    const data = await api("/mobile/models");
    models.replaceChildren();
    for (const model of (data.data || [])) {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = model.id;
      models.append(option);
    }
    setStatus((data.data || []).length + " local models available", true);
  }
  el("login").onclick = async () => {
    try {
      const result = await api("/mobile/login", {
        username: el("username").value.trim(),
        password: el("password").value
      }, true);
      bearer = result.session_token;
      el("password").value = "";
      el("confirm").value = "";
      const profile = await api("/mobile/me");
      el("account").textContent = "Signed in: " + profile.name
        + " · Account ID: " + (profile.account_id || "unavailable")
        + " · Plan: " + (profile.tier || "community");
      setStatus("Client Portal account approved and authenticated", true);
      await discover();
    } catch (err) { bearer = ""; setStatus(err.message); }
  };
  el("signup").onclick = async () => {
    try {
      if (el("password").value !== el("confirm").value) throw Error("Passwords do not match");
      if (!el("shared-ack").checked) throw Error("Acknowledge shared workspace visibility first");
      await api("/mobile/signup", {
        username: el("username").value.trim(),
        password: el("password").value,
        shared_workspace_acknowledged: el("shared-ack").checked
      }, true);
      el("confirm").value = "";
      setStatus("Registration submitted. Administrator approval is required before login.");
    } catch (err) { setStatus(err.message); }
  };
  el("logout").onclick = async () => {
    const existing = bearer;
    bearer = "";
    try { if (existing) { bearer = existing; await api("/mobile/logout",{}); } }
    catch (err) { setStatus("Local session cleared; Portal sign-out needs network: " + err.message); }
    finally {
      bearer = "";
      el("account").textContent = "Signed out";
      el("messages").replaceChildren();
      setStatus("Signed out of Niblit");
    }
  };
  el("send").onclick = async () => {
    const message = el("prompt").value.trim();
    if (!message) return;
    const selected = models.value;
    el("send").disabled = true;
    try {
      setStatus("Generating with " + selected + "...",true);
      const result = await api("/mobile/chat", {
        model:selected,messages:[{role:"user",content:message}],max_tokens:256
      });
      bubble("user",message);
      bubble("assistant",result.choices?.[0]?.message?.content || "(empty response)");
      el("prompt").value = "";
      setStatus("Model executed: " + result.model,true);
    } catch (err) { setStatus(err.message); }
    finally { el("send").disabled = false; }
  };
  el("clear").onclick = () => el("messages").replaceChildren();
  el("refresh").onclick = async () => {
    try {
      const result = await api("/mobile/observations");
      availableMarkets = result.observers || [];
      const picker = el("marketSelect");
      picker.replaceChildren();
      for (let i = 0; i < availableMarkets.length; i++) {
        const row = availableMarkets[i];
        const option = document.createElement("option");
        option.value = String(i);
        option.textContent = row.adapter + " · " + row.symbol + " · " + row.side;
        picker.append(option);
      }
      el("markets").textContent = "Observed instruments: " + availableMarkets.length;
      setStatus("Read-only market observations updated",true);
    } catch (err) { setStatus(err.message); }
  };
  el("advice").onclick = async () => {
    const row = availableMarkets[Number(el("marketSelect").value)];
    if (!row) { setStatus("Choose a market observation first"); return; }
    try {
      setStatus("Interpreting " + row.symbol + " using " + models.value + "...",true);
      const result = await api("/mobile/advisory", {
        adapter:row.adapter,symbol:row.symbol,model:models.value
      });
      el("marketAdvice").textContent = result.advisory
        + "\n\nObserved evidence:\n" + JSON.stringify(result.evidence,null,2)
        + "\n\nRead-only: no orders submitted.";
      setStatus("Market advisory generated without broker execution",true);
    } catch (err) { setStatus(err.message); }
  };
  el("tabChat").onclick = () => {
    el("chatPane").classList.remove("hidden");
    el("marketPane").classList.add("hidden");
  };
  el("tabMarket").onclick = () => {
    el("marketPane").classList.remove("hidden");
    el("chatPane").classList.add("hidden");
  };
})();