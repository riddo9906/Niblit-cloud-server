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
    el("desktopPane").classList.add("hidden");
    stopDesktopFeed();
  };
  el("tabMarket").onclick = () => {
    el("marketPane").classList.remove("hidden");
    el("chatPane").classList.add("hidden");
    el("desktopPane").classList.add("hidden");
    stopDesktopFeed();
  };
  el("tabDesktop").onclick = async () => {
    el("desktopPane").classList.remove("hidden");
    el("chatPane").classList.add("hidden");
    el("marketPane").classList.add("hidden");
    await refreshDesktopState();
  };

  let desktopTimer = null;
  let desktopRunning = false;
  let desktopBusy = false;
  let desktopMonitors = [{ index: 0, left: 0, top: 0, width: 1920, height: 1080 }];
  let lastBlobUrl = null;

  async function refreshDesktopState() {
    try {
      const info = await api("/mobile/desktop/state");
      const mons = info.displays?.monitors || [];
      if (mons.length) {
        desktopMonitors = mons;
        const sel = el("desktopMonitor");
        sel.replaceChildren();
        for (const m of mons) {
          const opt = document.createElement("option");
          opt.value = String(m.index);
          opt.textContent = `Monitor ${m.index} (${m.width}×${m.height})`;
          sel.append(opt);
        }
      }
      const lvl = info.state?.status?.permissions?.level ?? "?";
      el("desktopStatus").textContent = `Connected · Permission Level ${lvl}`;
    } catch (err) {
      el("desktopStatus").textContent = err.message;
    }
  }

  async function pullDesktopFrame() {
    if (!desktopRunning || desktopBusy) return;
    desktopBusy = true;
    try {
      const mon = el("desktopMonitor").value || "0";
      const res = await fetch(
        `${origin()}/mobile/desktop/frame?monitor=${encodeURIComponent(mon)}&max_width=1024&quality=60&_t=${Date.now()}`,
        { headers: { Authorization: "Bearer " + bearer } }
      );
      if (!res.ok) throw Error("Frame HTTP " + res.status);
      const blob = await res.blob();
      const nextUrl = URL.createObjectURL(blob);
      el("desktopFeed").src = nextUrl;
      if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
      lastBlobUrl = nextUrl;
    } catch (err) {
      el("desktopStatus").textContent = err.message;
    } finally {
      desktopBusy = false;
    }
  }

  function startDesktopFeed() {
    if (!bearer) { el("desktopStatus").textContent = "Sign in first."; return; }
    stopDesktopFeed();
    desktopRunning = true;
    el("desktopToggle").textContent = "Pause Live";
    const fps = Number(el("desktopFps").value || 4);
    pullDesktopFrame();
    desktopTimer = setInterval(pullDesktopFrame, Math.max(100, Math.round(1000 / fps)));
  }

  function stopDesktopFeed() {
    desktopRunning = false;
    if (desktopTimer) { clearInterval(desktopTimer); desktopTimer = null; }
    el("desktopToggle").textContent = "Start Live";
  }

  async function sendDesktopControl(action, params = {}) {
    try {
      const res = await api("/mobile/desktop/control", { action, params });
      el("desktopStatus").textContent = `Executed ${action} (${res.status || "ok"})`;
      setTimeout(pullDesktopFrame, 120);
    } catch (err) {
      el("desktopStatus").textContent = err.message;
    }
  }

  el("desktopToggle").onclick = () => desktopRunning ? stopDesktopFeed() : startDesktopFeed();
  el("desktopFps").onchange = () => { if (desktopRunning) startDesktopFeed(); };
  el("desktopMonitor").onchange = () => { if (desktopRunning) pullDesktopFrame(); };
  el("desktopUnlock").onclick = () => sendDesktopControl("security.set_level", { level: 2, confirm: true, reason: "Mobile remote control" });
  el("desktopStop").onclick = () => sendDesktopControl("security.emergency_stop", { reason: "Mobile operator stop" });
  el("desktopFeed").onclick = (e) => {
    const img = el("desktopFeed");
    const rect = img.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const monIdx = Number(el("desktopMonitor").value || 0);
    const mon = desktopMonitors.find((m) => m.index === monIdx) || desktopMonitors[0];
    const rx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ry = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const x = Math.round(mon.left + rx * mon.width);
    const y = Math.round(mon.top + ry * mon.height);
    sendDesktopControl(el("desktopAction").value || "input.click", { x, y });
  };
  el("desktopSendText").onclick = async () => {
    const txt = el("desktopText").value;
    if (!txt) return;
    await sendDesktopControl("input.type", { text: txt });
    el("desktopText").value = "";
  };
  document.querySelectorAll("[data-dkey]").forEach((b) => {
    b.onclick = () => sendDesktopControl("input.key", { key: b.dataset.dkey });
  });
  document.querySelectorAll("[data-dhotkey]").forEach((b) => {
    b.onclick = () => sendDesktopControl("input.hotkey", { keys: b.dataset.dhotkey.split("+") });
  });
  el("desktopScrollUp").onclick = () => sendDesktopControl("input.scroll", { amount: 4 });
  el("desktopScrollDown").onclick = () => sendDesktopControl("input.scroll", { amount: -4 });
})();