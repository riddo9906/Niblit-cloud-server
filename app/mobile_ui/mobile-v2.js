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
  function apiError(data, status) {
    const detail = data && data.detail;
    if (typeof detail === "string") return detail;
    if (detail && typeof detail === "object") return detail.message || detail.code || ("Gateway HTTP " + status);
    if (data && typeof data.message === "string") return data.message;
    if (data && typeof data.code === "string") return data.code;
    return "Gateway HTTP " + status;
  }
  function apiErrorCode(data) {
    const detail = data && data.detail;
    if (detail && typeof detail === "object" && typeof detail.code === "string") return detail.code;
    return data && typeof data.code === "string" ? data.code : "";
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
    if (!response.ok) {
      const error = Error(apiError(data, response.status));
      error.code = apiErrorCode(data);
      throw error;
    }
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
    stopDesktopFeed();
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

  // ── Live remote desktop ───────────────────────────────────────────────────
  // One viewer at a time. The phone takes the single control lease while live,
  // receives the one MJPEG stream, and releases both on pause or disconnect.
  const STREAM_MAX_WIDTH = 960;
  const STREAM_QUALITY = 40;
  const LEASE_HEARTBEAT_MS = 2000;
  let desktopRunning = false;
  let desktopLease = null;
  let desktopHeartbeat = null;
  let desktopAbort = null;
  let desktopStreamGen = 0;
  let desktopMonitors = [{ index: 0, bounds: [0, 0, 1920, 1080], width: 1920, height: 1080 }];
  let desktopHolder = (() => {
    try {
      const key = "niblit.phone.holder";
      const stored = window.localStorage.getItem(key);
      if (stored && stored.trim()) return stored.trim();
      const made = (window.crypto && typeof window.crypto.randomUUID === "function")
        ? window.crypto.randomUUID()
        : "phone-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8);
      window.localStorage.setItem(key, made);
      return made;
    } catch { return "phone-" + Date.now().toString(36); }
  })();
  let desktopSession = "phone-" + Date.now().toString(36);
  let framesShown = 0;
  let framesWindowAt = performance.now();
  let pendingFrame = null;
  let decoding = false;

  function setDesktopStatus(message) {
    el("desktopStatus").textContent = message;
  }

  function updateFpsMeter() {
    const now = performance.now();
    const elapsed = now - framesWindowAt;
    if (elapsed >= 500) {
      const fps = Math.round(framesShown * 1000 / elapsed);
      framesShown = 0;
      framesWindowAt = now;
      const meter = el("desktopFpsMeter");
      if (meter) meter.textContent = desktopRunning ? (fps + " fps") : "";
    }
  }

  function currentMonitor() {
    const index = Number(el("desktopMonitor").value || 0);
    return desktopMonitors.find(m => m.index === index) || desktopMonitors[0] || {
      index: 0, bounds: [0, 0, 1920, 1080], width: 1920, height: 1080,
    };
  }

  function monitorOrigin(mon) {
    const left = typeof mon.left === "number" ? mon.left
      : (Array.isArray(mon.bounds) ? mon.bounds[0] : 0);
    const top = typeof mon.top === "number" ? mon.top
      : (Array.isArray(mon.bounds) ? mon.bounds[1] : 0);
    return { left, top };
  }

  function mapClientToScreen(clientX, clientY) {
    const feed = el("desktopFeed");
    const rect = feed.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const natW = feed.width || rect.width;
    const natH = feed.height || rect.height;
    const scale = Math.min(rect.width / natW, rect.height / natH);
    const drawW = natW * scale;
    const drawH = natH * scale;
    const offX = (rect.width - drawW) / 2;
    const offY = (rect.height - drawH) / 2;
    const rx = Math.max(0, Math.min(1, (clientX - rect.left - offX) / drawW));
    const ry = Math.max(0, Math.min(1, (clientY - rect.top - offY) / drawH));
    const mon = currentMonitor();
    const { left, top } = monitorOrigin(mon);
    const width = typeof mon.width === "number" && mon.width > 0 ? mon.width : 1920;
    const height = typeof mon.height === "number" && mon.height > 0 ? mon.height : 1080;
    return { x: Math.round(left + rx * width), y: Math.round(top + ry * height) };
  }

  async function refreshDesktopState() {
    try {
      const info = await api("/mobile/desktop/state");
      const mons = info.displays?.monitors || [];
      if (mons.length) {
        desktopMonitors = mons;
        const sel = el("desktopMonitor");
        const previous = sel.value;
        sel.replaceChildren();
        for (const m of mons) {
          const opt = document.createElement("option");
          opt.value = String(m.index);
          opt.textContent = `Monitor ${m.index} (${m.width}×${m.height})`;
          sel.append(opt);
        }
        if (mons.some(m => String(m.index) === previous)) sel.value = previous;
      }
      const lvl = info.state?.status?.permissions?.level ?? "?";
      if (!desktopRunning) setDesktopStatus(`Connected · Permission Level ${lvl}`);
    } catch (err) {
      setDesktopStatus(err.message);
    }
  }

  async function ensureDesktopLease() {
    const data = await api("/mobile/desktop/lease", {
      operation: "acquire",
      holder_id: desktopHolder,
      session_label: desktopSession,
    });
    if (!data || !data.lease || !data.lease.lease_id) {
      throw Error("Control lease was not granted");
    }
    desktopLease = data.lease;
    return desktopLease;
  }

  async function beatDesktopLease() {
    if (!desktopRunning) return;
    const lease = desktopLease;
    try {
      if (!lease) {
        await ensureDesktopLease();
        return;
      }
      const data = await api("/mobile/desktop/lease", {
        operation: "heartbeat",
        lease_id: lease.lease_id,
        holder_id: lease.holder_id,
        session_label: lease.session_label,
      });
      if (data && data.lease) desktopLease = data.lease;
    } catch {
      // The lease ended (silence, release, or another holder). Take a new one.
      desktopLease = null;
      if (desktopRunning) {
        try { await ensureDesktopLease(); }
        catch (err) {
          setDesktopStatus(err.message);
          stopDesktopFeed();
        }
      }
    }
  }

  async function releaseDesktopLease() {
    const lease = desktopLease;
    desktopLease = null;
    if (!lease) return;
    try {
      await fetch(origin() + "/mobile/desktop/lease", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": "Bearer " + bearer,
        },
        keepalive: true,
        body: JSON.stringify({
          operation: "release",
          reason: "disconnect",
          lease_id: lease.lease_id,
          holder_id: lease.holder_id,
          session_label: lease.session_label,
        }),
      });
    } catch {}
  }

  function drawFrame(bitmap) {
    const feed = el("desktopFeed");
    if (!feed) { bitmap.close?.(); return; }
    const context = feed.getContext("2d");
    if (feed.width !== bitmap.width || feed.height !== bitmap.height) {
      feed.width = bitmap.width;
      feed.height = bitmap.height;
    }
    context.drawImage(bitmap, 0, 0);
    bitmap.close?.();
    framesShown += 1;
    updateFpsMeter();
  }

  async function showJpegFrame(jpegBytes) {
    // Only keep the newest frame if decode is still busy: low latency matters.
    pendingFrame = jpegBytes;
    if (decoding) return;
    decoding = true;
    try {
      while (pendingFrame) {
        const bytes = pendingFrame;
        pendingFrame = null;
        const blob = new Blob([bytes], { type: "image/jpeg" });
        if (window.createImageBitmap) {
          const bitmap = await createImageBitmap(blob);
          drawFrame(bitmap);
        } else {
          const url = URL.createObjectURL(blob);
          try {
            const image = await new Promise((resolve, reject) => {
              const img = new Image();
              img.onload = () => resolve(img);
              img.onerror = () => reject(Error("Frame decode failed"));
              img.src = url;
            });
            drawFrame({
              width: image.naturalWidth,
              height: image.naturalHeight,
              close: () => {},
            });
          } finally { URL.revokeObjectURL(url); }
        }
      }
    } catch (err) {
      setDesktopStatus(err.message);
    } finally {
      decoding = false;
    }
  }

  function findHeaderEnd(bytes) {
    for (let i = 0; i + 3 < bytes.length; i++) {
      if (bytes[i] === 13 && bytes[i + 1] === 10 && bytes[i + 2] === 13 && bytes[i + 3] === 10) return i;
    }
    return -1;
  }

  async function readMjpeg(body) {
    const reader = body.getReader();
    const decoder = new TextDecoder("ascii");
    let buffer = new Uint8Array(0);
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      if (!value || !value.length) continue;
      const merged = new Uint8Array(buffer.length + value.length);
      merged.set(buffer, 0);
      merged.set(value, buffer.length);
      buffer = merged;
      for (;;) {
        const headerEnd = findHeaderEnd(buffer);
        if (headerEnd < 0) break;
        const headerText = decoder.decode(buffer.slice(0, headerEnd));
        const match = /content-length:\s*(\d+)/i.exec(headerText);
        const start = headerEnd + 4;
        if (!match) {
          // No length: drop this header block and keep scanning the stream.
          buffer = buffer.slice(start);
          continue;
        }
        const length = Number(match[1]);
        if (!Number.isFinite(length) || length <= 0 || length > 8 * 1024 * 1024) {
          buffer = buffer.slice(start);
          continue;
        }
        if (buffer.length < start + length) break;
        const jpeg = buffer.slice(start, start + length);
        buffer = buffer.slice(start + length);
        while (buffer.length >= 2 && buffer[0] === 13 && buffer[1] === 10) {
          buffer = buffer.slice(2);
        }
        void showJpegFrame(jpeg);
      }
    }
  }

  async function openDesktopStream() {
    if (!desktopRunning || !desktopLease) return;
    if (desktopAbort) desktopAbort.abort();
    const controller = new AbortController();
    desktopAbort = controller;
    const generation = ++desktopStreamGen;
    const mon = el("desktopMonitor").value || "0";
    const fps = el("desktopFps").value || "60";
    const params = new URLSearchParams({
      monitor: mon,
      fps: fps,
      max_width: String(STREAM_MAX_WIDTH),
      quality: String(STREAM_QUALITY),
      holder_id: desktopHolder,
      session_label: desktopSession,
    });
    try {
      const response = await fetch(origin() + "/mobile/desktop/live/stream?" + params.toString(), {
        headers: { "Authorization": "Bearer " + bearer },
        signal: controller.signal,
      });
      if (!response.ok) {
        let data = null;
        try { data = await response.json(); } catch {}
        throw Error(apiError(data, response.status));
      }
      if (!response.body) throw Error("This browser cannot read the live stream");
      framesWindowAt = performance.now();
      framesShown = 0;
      await readMjpeg(response.body);
      if (desktopRunning && generation === desktopStreamGen && !controller.signal.aborted) {
        throw Error("Live stream ended");
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (!desktopRunning || generation !== desktopStreamGen) return;
      setDesktopStatus(err.message);
      stopDesktopFeed();
    }
  }

  async function startDesktopFeed() {
    if (!bearer) { setDesktopStatus("Sign in first."); return; }
    if (desktopRunning) return;
    desktopRunning = true;
    desktopSession = "phone-" + Date.now().toString(36);
    el("desktopToggle").textContent = "Pause Live";
    setDesktopStatus("Connecting to desktop…");
    try {
      await ensureDesktopLease();
    } catch (err) {
      desktopRunning = false;
      el("desktopToggle").textContent = "Start Live";
      setDesktopStatus(err.message);
      return;
    }
    desktopHeartbeat = setInterval(() => { void beatDesktopLease(); }, LEASE_HEARTBEAT_MS);
    setDesktopStatus("Live view connected");
    await openDesktopStream();
  }

  function stopDesktopFeed() {
    const wasRunning = desktopRunning;
    desktopRunning = false;
    desktopStreamGen += 1;
    if (desktopAbort) { desktopAbort.abort(); desktopAbort = null; }
    if (desktopHeartbeat) { clearInterval(desktopHeartbeat); desktopHeartbeat = null; }
    el("desktopToggle").textContent = "Start Live";
    const meter = el("desktopFpsMeter");
    if (meter) meter.textContent = "";
    if (wasRunning || desktopLease) void releaseDesktopLease();
  }

  function restartDesktopStream() {
    if (!desktopRunning) return;
    if (desktopAbort) { desktopAbort.abort(); desktopAbort = null; }
    // Let Core drop the old stream before the same holder asks again.
    window.setTimeout(() => { if (desktopRunning) void openDesktopStream(); }, 150);
  }

  async function sendDesktopControl(action, params = {}, retry = true) {
    if (!desktopLease) {
      try { await ensureDesktopLease(); }
      catch (err) { setDesktopStatus(err.message); return; }
    }
    try {
      const lease = desktopLease;
      const res = await api("/mobile/desktop/control", {
        action,
        params,
        lease_id: lease.lease_id,
        holder_id: lease.holder_id,
        session_label: lease.session_label,
      });
      setDesktopStatus(`Sent ${action} (${res.status || "ok"})`);
    } catch (err) {
      if (retry && desktopRunning && (err.code === "lease_required" || err.code === "lease_mismatch")) {
        desktopLease = null;
        try { await ensureDesktopLease(); } catch {}
        if (desktopLease) return sendDesktopControl(action, params, false);
      }
      setDesktopStatus(err.message);
    }
  }

  // ── Touch and pointer gestures on the live canvas ─────────────────────────
  const activePointers = new Map();
  let gesture = null;
  let lastTap = null;
  let lastWheelAt = 0;
  let pinchLastY = null;

  function clearGestureTimer() {
    if (gesture && gesture.timer !== null) {
      clearTimeout(gesture.timer);
      gesture.timer = null;
    }
  }

  function handlePointerDown(e) {
    e.preventDefault();
    activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (activePointers.size >= 2) {
      clearGestureTimer();
      gesture = null;
      const pts = Array.from(activePointers.values());
      pinchLastY = (pts[0].y + pts[1].y) / 2;
      return;
    }
    const start = mapClientToScreen(e.clientX, e.clientY);
    if (!start) return;
    try { e.currentTarget.setPointerCapture(e.pointerId); } catch {}
    const state = {
      pointerId: e.pointerId,
      button: e.button,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startScreenX: start.x,
      startScreenY: start.y,
      moved: false,
      longPressed: false,
      timer: null,
    };
    if ((el("desktopAction").value || "touch.auto") === "touch.auto" && e.pointerType !== "mouse") {
      state.timer = setTimeout(() => {
        if (gesture && gesture.pointerId === e.pointerId && !gesture.moved) {
          gesture.longPressed = true;
          void sendDesktopControl("input.right_click", { x: start.x, y: start.y });
        }
      }, 520);
    }
    gesture = state;
  }

  function handlePointerMove(e) {
    if (activePointers.has(e.pointerId)) {
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }
    if (activePointers.size >= 2 && pinchLastY !== null) {
      const pts = Array.from(activePointers.values());
      const avgY = (pts[0].y + pts[1].y) / 2;
      const dy = avgY - pinchLastY;
      if (Math.abs(dy) >= 24) {
        const now = Date.now();
        if (now - lastWheelAt >= 110) {
          lastWheelAt = now;
          const pt = mapClientToScreen(e.clientX, e.clientY);
          const amount = dy > 0 ? 3 : -3;
          pinchLastY = avgY;
          if (pt) void sendDesktopControl("input.scroll", { amount, x: pt.x, y: pt.y });
        }
      }
      return;
    }
    const cur = gesture;
    if (!cur || cur.pointerId !== e.pointerId) return;
    const dist = Math.hypot(e.clientX - cur.startClientX, e.clientY - cur.startClientY);
    if (dist >= 12) {
      cur.moved = true;
      clearGestureTimer();
    }
  }

  function handlePointerUp(e) {
    activePointers.delete(e.pointerId);
    if (activePointers.size < 2) pinchLastY = null;
    const cur = gesture;
    if (!cur || cur.pointerId !== e.pointerId) return;
    clearGestureTimer();
    gesture = null;
    if (cur.longPressed) return;
    const endPt = mapClientToScreen(e.clientX, e.clientY);
    if (!endPt) return;
    const action = el("desktopAction").value || "touch.auto";
    if (cur.moved) {
      if (action === "touch.scroll") {
        const dy = e.clientY - cur.startClientY;
        const amount = Math.max(-10, Math.min(10, Math.round(dy / 25))) || (dy >= 0 ? 2 : -2);
        void sendDesktopControl("input.scroll", { amount, x: cur.startScreenX, y: cur.startScreenY });
        return;
      }
      if (action === "input.move") {
        void sendDesktopControl("input.move", { x: endPt.x, y: endPt.y });
        return;
      }
      void sendDesktopControl("input.drag", {
        from_x: cur.startScreenX,
        from_y: cur.startScreenY,
        to_x: endPt.x,
        to_y: endPt.y,
        button: "left",
      });
      return;
    }
    if (cur.button === 2) {
      void sendDesktopControl("input.right_click", { x: endPt.x, y: endPt.y });
      return;
    }
    if (action === "touch.auto") {
      const now = Date.now();
      const previous = lastTap;
      if (previous && now - previous.time < 320 &&
          Math.hypot(e.clientX - previous.x, e.clientY - previous.y) < 28) {
        lastTap = null;
        void sendDesktopControl("input.double_click", { x: endPt.x, y: endPt.y });
        return;
      }
      lastTap = { time: now, x: e.clientX, y: e.clientY };
      void sendDesktopControl("input.click", { x: endPt.x, y: endPt.y });
      return;
    }
    const resolved = action === "touch.scroll" ? "input.click" : action;
    void sendDesktopControl(resolved, { x: endPt.x, y: endPt.y });
  }

  function handlePointerCancel(e) {
    activePointers.delete(e.pointerId);
    if (activePointers.size < 2) pinchLastY = null;
    if (gesture && gesture.pointerId === e.pointerId) {
      clearGestureTimer();
      gesture = null;
    }
  }

  function handleWheel(e) {
    e.preventDefault();
    const now = Date.now();
    if (now - lastWheelAt < 110) return;
    lastWheelAt = now;
    const pt = mapClientToScreen(e.clientX, e.clientY);
    const amount = e.deltaY < 0 ? 3 : -3;
    if (pt) void sendDesktopControl("input.scroll", { amount, x: pt.x, y: pt.y });
  }

  el("desktopToggle").onclick = () => desktopRunning ? stopDesktopFeed() : void startDesktopFeed();
  el("desktopFps").onchange = () => { if (desktopRunning) restartDesktopStream(); };
  el("desktopMonitor").onchange = () => { if (desktopRunning) restartDesktopStream(); };
  const feed = el("desktopFeed");
  feed.addEventListener("pointerdown", handlePointerDown);
  feed.addEventListener("pointermove", handlePointerMove);
  feed.addEventListener("pointerup", handlePointerUp);
  feed.addEventListener("pointercancel", handlePointerCancel);
  feed.addEventListener("wheel", handleWheel, { passive: false });
  feed.addEventListener("contextmenu", e => e.preventDefault());
  el("desktopSendText").onclick = async () => {
    const txt = el("desktopText").value;
    if (!txt) return;
    await sendDesktopControl("input.type", { text: txt });
    el("desktopText").value = "";
  };
  el("desktopText").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && el("desktopText").value) {
      e.preventDefault();
      el("desktopSendText").click();
    }
  });
  document.querySelectorAll("[data-dkey]").forEach((b) => {
    b.onclick = () => void sendDesktopControl("input.key", { key: b.dataset.dkey });
  });
  document.querySelectorAll("[data-dhotkey]").forEach((b) => {
    b.onclick = () => void sendDesktopControl("input.hotkey", { keys: b.dataset.dhotkey.split("+") });
  });
  el("desktopScrollUp").onclick = () => void sendDesktopControl("input.scroll", { amount: 4 });
  el("desktopScrollDown").onclick = () => void sendDesktopControl("input.scroll", { amount: -4 });
  window.addEventListener("pagehide", () => stopDesktopFeed());
})();
