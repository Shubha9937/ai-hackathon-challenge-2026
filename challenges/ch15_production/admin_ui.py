"""Secure, nonce-scoped Interactive Admin & Demo Console HTML for Challenge 15.

Strictly follows secure frontend rendering rules:
- Nonce-scoped CSP (no 'unsafe-inline')
- Zero innerHTML / outerHTML / insertAdjacentHTML / document.write
- Zero localStorage / sessionStorage token storage (HttpOnly cookie + in-memory CSRF token)
- Zero alert() / confirm() / prompt() dialogs or sensitive console logging
"""

import html


def render_admin_html(release_version: str, nonce: str) -> str:
    """Render the self-contained interactive Desk Admin console with CSP nonce."""
    safe_ver = html.escape(release_version, quote=True)
    safe_nonce = html.escape(nonce, quote=True)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Desk Admin</title>
  <style nonce="{safe_nonce}">
    :root {{
      --bg: #0f172a; --card: #1e293b; --border: #334155;
      --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8;
      --ok: #22c55e; --warn: #f59e0b; --err: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: system-ui, -apple-system, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }}
    header {{
      background: #020617; border-bottom: 1px solid var(--border);
      padding: 16px 24px; display: flex; justify-content: space-between;
      align-items: center; flex-wrap: wrap; gap: 12px;
    }}
    h1 {{ margin: 0; font-size: 1.25rem; }}
    main {{ max-width: 1180px; margin: 24px auto; padding: 0 20px; display: grid; gap: 20px; }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 20px; }}
    .card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 10px; padding: 18px;
    }}
    .card h2 {{ margin: 0 0 12px; font-size: 1.05rem; color: var(--accent); }}
    .row {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }}
    input, select, textarea {{
      background: #0f172a; color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 8px 10px; font-size: 0.92rem;
    }}
    textarea {{ width: 100%; min-height: 74px; resize: vertical; }}
    button {{
      background: var(--accent); color: #020617; border: none; font-weight: 600;
      border-radius: 6px; padding: 8px 14px; cursor: pointer; font-size: 0.9rem;
    }}
    button.secondary {{ background: #334155; color: var(--text); }}
    button.danger {{ background: var(--err); color: #fff; }}
    button.approve {{ background: var(--ok); color: #022c22; }}
    button:disabled {{ opacity: 0.45; cursor: not-allowed; }}
    pre {{
      background: #020617; border: 1px solid var(--border); border-radius: 6px;
      padding: 12px; white-space: pre-wrap; word-break: break-word;
      max-height: 260px; overflow-y: auto; font-size: 0.85rem; margin: 10px 0 0;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-top: 8px; }}
    th, td {{ text-align: left; padding: 8px; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 600; }}
    .badge {{
      display: inline-block; padding: 2px 8px; border-radius: 999px;
      font-size: 0.78rem; font-weight: 600; background: #334155;
    }}
    .badge.ok {{ background: #14532d; color: #86efac; }}
    .badge.warn {{ background: #78350f; color: #fde68a; }}
    .badge.err {{ background: #7f1d1d; color: #fecaca; }}
    .muted {{ color: var(--muted); font-size: 0.88rem; }}
    .hidden {{ display: none; }}
    .status-msg {{ margin-top: 8px; font-size: 0.88rem; color: var(--warn); }}
    .kpis {{ display: flex; gap: 18px; flex-wrap: wrap; margin-bottom: 10px; }}
    .kpi {{ background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; min-width: 130px; }}
    .kpi .lbl {{ font-size: 0.75rem; color: var(--muted); text-transform: uppercase; }}
    .kpi .val {{ font-size: 1.15rem; font-weight: 700; margin-top: 2px; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Meridian Desk Production Admin (Release {safe_ver})</h1>
      <div class="muted">Challenge 15 Multi-Tenant AI Gateway, Durable Jobs &amp; Observability Console</div>
    </div>
    <div id="session-bar" class="row">
      <span id="identity-badge" class="badge">Not signed in</span>
      <button id="logout-btn" class="secondary hidden" type="button">Sign Out</button>
    </div>
  </header>

  <main>
    <section id="login-card" class="card">
      <h2>Authenticate Session</h2>
      <p class="muted">Enter your tenant or admin API token. The server validates it and issues a short-lived HttpOnly session cookie.</p>
      <form id="login-form" class="row">
        <input id="token-input" type="password" autocomplete="off" placeholder="Bearer / API token" required>
        <button type="submit">Sign In</button>
      </form>
      <div id="login-status" class="status-msg"></div>
    </section>

    <div id="app-shell" class="hidden">
      <div class="grid-2">
        <section class="card">
          <h2>Live SSE Chat (AI Gateway)</h2>
          <form id="chat-form">
            <div class="row">
              <label for="task-type" class="muted">Route Tier:</label>
              <select id="task-type">
                <option value="planning">planning (strong tier)</option>
                <option value="classification">classification (fast_cheap)</option>
                <option value="extraction">extraction (fast_cheap)</option>
                <option value="audit">audit (strong tier)</option>
              </select>
              <button id="chat-send-btn" type="submit">Send Stream</button>
            </div>
            <textarea id="chat-prompt" placeholder="Ask Desk about shipping, orders, or policies..."></textarea>
          </form>
          <div id="chat-meta" class="muted"></div>
          <pre id="chat-output">Ready.</pre>
        </section>

        <section class="card">
          <h2>Observability &amp; Per-Tenant Budgets</h2>
          <div class="row">
            <button id="refresh-metrics-btn" class="secondary" type="button">Refresh Metrics</button>
          </div>
          <div id="kpi-strip" class="kpis"></div>
          <div id="alerts-box" class="status-msg"></div>
          <table>
            <thead>
              <tr><th>Tenant</th><th>Reqs</th><th>Cost (USD)</th><th>Failovers</th></tr>
            </thead>
            <tbody id="tenant-costs-body"></tbody>
          </table>
        </section>
      </div>

      <section class="card">
        <h2>Durable Background Jobs &amp; HITL Approvals</h2>
        <form id="job-form" class="row">
          <input id="job-task" type="text" placeholder="Job task description (e.g. Audit Q4 orders)">
          <label class="row muted">
            <input id="job-approval-chk" type="checkbox"> Require Manager Approval
          </label>
          <button type="submit">Submit Job (202)</button>
          <button id="refresh-jobs-btn" class="secondary" type="button">Refresh Jobs</button>
        </form>
        <div id="job-status-msg" class="status-msg"></div>
        <table>
          <thead>
            <tr><th>Job ID</th><th>Tenant</th><th>Status</th><th>Step</th><th>Task</th><th>Actions</th></tr>
          </thead>
          <tbody id="jobs-body"></tbody>
        </table>
      </section>

      <section class="card">
        <h2>Recent Redacted OTel Trace Spans</h2>
        <div class="row">
          <button id="refresh-traces-btn" class="secondary" type="button">Refresh Traces</button>
        </div>
        <pre id="traces-output">No traces loaded yet.</pre>
      </section>
    </div>
  </main>

  <script nonce="{safe_nonce}">
    (function () {{
      let csrfToken = "";
      let currentRole = "";

      const loginCard = document.getElementById("login-card");
      const appShell = document.getElementById("app-shell");
      const identityBadge = document.getElementById("identity-badge");
      const logoutBtn = document.getElementById("logout-btn");
      const loginStatus = document.getElementById("login-status");
      const tokenInput = document.getElementById("token-input");

      function setSignedIn(info) {{
        csrfToken = info.csrf_token || "";
        currentRole = info.role || "";
        identityBadge.textContent = info.tenant_id + " (" + info.role + " | " + info.user_masked + ")";
        identityBadge.className = "badge ok";
        loginCard.classList.add("hidden");
        appShell.classList.remove("hidden");
        logoutBtn.classList.remove("hidden");
        loginStatus.textContent = "";
        refreshAll();
      }}

      function setSignedOut(msg) {{
        csrfToken = "";
        currentRole = "";
        identityBadge.textContent = "Not signed in";
        identityBadge.className = "badge";
        appShell.classList.add("hidden");
        logoutBtn.classList.add("hidden");
        loginCard.classList.remove("hidden");
        if (msg) loginStatus.textContent = msg;
      }}

      async function apiFetch(url, options) {{
        const opts = Object.assign({{ credentials: "same-origin" }}, options || {{}});
        const headers = Object.assign({{}}, opts.headers || {{}});
        if (opts.method && opts.method.toUpperCase() === "POST" && csrfToken) {{
          headers["X-CSRF-Token"] = csrfToken;
        }}
        opts.headers = headers;
        const resp = await fetch(url, opts);
        if (resp.status === 401 && url !== "/v1/auth/me" && url !== "/v1/auth/session") {{
          setSignedOut("Session expired. Please sign in again.");
          throw new Error("Unauthorized");
        }}
        return resp;
      }}

      async function checkExistingSession() {{
        try {{
          const resp = await apiFetch("/v1/auth/me");
          if (resp.ok) {{
            const data = await resp.json();
            setSignedIn(data);
          }}
        }} catch (_err) {{}}
      }}

      document.getElementById("login-form").addEventListener("submit", async function (ev) {{
        ev.preventDefault();
        loginStatus.textContent = "Signing in...";
        const tok = tokenInput.value.trim();
        tokenInput.value = "";
        try {{
          const resp = await apiFetch("/v1/auth/session", {{
            method: "POST",
            headers: {{ "Content-Type": "application/json" }},
            body: JSON.stringify({{ token: tok }})
          }});
          const data = await resp.json();
          if (!resp.ok) {{
            loginStatus.textContent = data.error || "Authentication failed.";
            return;
          }}
          setSignedIn(data);
        }} catch (_err) {{
          loginStatus.textContent = "Unable to reach server.";
        }}
      }});

      logoutBtn.addEventListener("click", async function () {{
        try {{
          await apiFetch("/v1/auth/logout", {{ method: "POST" }});
        }} catch (_err) {{}}
        setSignedOut("");
        window.location.reload();
      }});

      function addKpi(container, label, value) {{
        const box = document.createElement("div");
        box.className = "kpi";
        const l = document.createElement("div");
        l.className = "lbl";
        l.textContent = label;
        const v = document.createElement("div");
        v.className = "val";
        v.textContent = String(value);
        box.appendChild(l);
        box.appendChild(v);
        container.appendChild(box);
      }}

      async function loadMetrics() {{
        const resp = await apiFetch("/v1/metrics");
        if (!resp.ok) return;
        const dash = await resp.json();

        const strip = document.getElementById("kpi-strip");
        strip.replaceChildren();
        addKpi(strip, "Requests", dash.total_requests);
        addKpi(strip, "Success Rate", (dash.success_rate * 100).toFixed(1) + "%");
        addKpi(strip, "p50 / p95 (ms)", dash.p50_latency_ms + " / " + dash.p95_latency_ms);
        addKpi(strip, "Total Cost", "$" + Number(dash.total_cost_usd || 0).toFixed(6));
        addKpi(strip, "Cost / Task", "$" + Number(dash.cost_per_task_usd || 0).toFixed(6));
        addKpi(strip, "Tool Error", (Number(dash.tool_error_rate || 0) * 100).toFixed(1) + "%");
        const onlineEv = dash.online_eval_summary || {{}};
        addKpi(strip, "Online Eval", onlineEv.sampled_count ? ((Number(onlineEv.pass_rate || 0) * 100).toFixed(1) + "% (" + onlineEv.sampled_count + ")") : "0 sampled");
        const sh = dash.shadow_release;
        addKpi(strip, "Shadow", sh && sh.shadow_enabled ? ((sh.version || sh.shadow_release) + " (" + Math.round(Number(sh.shadow_sample_rate || 0) * 100) + "%)") : "Off");

        const alertsBox = document.getElementById("alerts-box");
        alertsBox.textContent = (dash.alerts && dash.alerts.length) ? ("Alerts: " + dash.alerts.join(" | ")) : "SLO Status: Healthy (0 alerts)";

        const tbody = document.getElementById("tenant-costs-body");
        tbody.replaceChildren();
        (dash.per_tenant_costs || []).forEach(function (row) {{
          const tr = document.createElement("tr");
          [row.tenant_id, row.requests, "$" + Number(row.total_cost_usd || 0).toFixed(6), row.failovers].forEach(function (cell) {{
            const td = document.createElement("td");
            td.textContent = String(cell);
            tr.appendChild(td);
          }});
          tbody.appendChild(tr);
        }});
      }}

      async function decideJob(jobId, decision) {{
        const statusMsg = document.getElementById("job-status-msg");
        const resp = await apiFetch("/v1/webhooks/approvals/" + encodeURIComponent(jobId), {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ decision: decision }})
        }});
        const data = await resp.json();
        statusMsg.textContent = resp.ok ? ("Job " + jobId + ": " + data.status) : (data.error || "Action failed");
        await loadJobs();
      }}

      async function loadJobs() {{
        const resp = await apiFetch("/v1/jobs");
        if (!resp.ok) return;
        const data = await resp.json();
        const tbody = document.getElementById("jobs-body");
        tbody.replaceChildren();
        (data.jobs || []).forEach(function (job) {{
          const tr = document.createElement("tr");

          const tdId = document.createElement("td");
          tdId.textContent = job.job_id;
          tr.appendChild(tdId);

          const tdTenant = document.createElement("td");
          tdTenant.textContent = job.tenant_id;
          tr.appendChild(tdTenant);

          const tdSt = document.createElement("td");
          const b = document.createElement("span");
          b.textContent = job.status;
          b.className = "badge " + (job.status === "completed" ? "ok" : (job.status === "awaiting_approval" ? "warn" : (job.status === "failed" || job.status === "rejected" ? "err" : "")));
          tdSt.appendChild(b);
          tr.appendChild(tdSt);

          const tdStep = document.createElement("td");
          tdStep.textContent = String(job.checkpoint_step) + " / " + String(job.total_steps);
          tr.appendChild(tdStep);

          const tdTask = document.createElement("td");
          tdTask.textContent = job.task;
          tr.appendChild(tdTask);

          const tdAct = document.createElement("td");
          if (job.status === "awaiting_approval" && currentRole !== "viewer") {{
            const okBtn = document.createElement("button");
            okBtn.type = "button";
            okBtn.className = "approve";
            okBtn.textContent = "Approve";
            okBtn.addEventListener("click", function () {{ decideJob(job.job_id, "approve"); }});

            const rejBtn = document.createElement("button");
            rejBtn.type = "button";
            rejBtn.className = "danger";
            rejBtn.textContent = "Reject";
            rejBtn.addEventListener("click", function () {{ decideJob(job.job_id, "reject"); }});

            tdAct.appendChild(okBtn);
            tdAct.appendChild(document.createTextNode(" "));
            tdAct.appendChild(rejBtn);
          }} else {{
            tdAct.textContent = "-";
          }}
          tr.appendChild(tdAct);
          tbody.appendChild(tr);
        }});
      }}

      async function loadTraces() {{
        const resp = await apiFetch("/v1/traces");
        if (!resp.ok) return;
        const data = await resp.json();
        const out = document.getElementById("traces-output");
        out.textContent = (data.spans && data.spans.length)
          ? JSON.stringify(data.spans, null, 2)
          : "No trace spans recorded for your tenant yet.";
      }}

      async function refreshAll() {{
        await Promise.all([loadMetrics(), loadJobs(), loadTraces()]);
      }}

      document.getElementById("refresh-metrics-btn").addEventListener("click", loadMetrics);
      document.getElementById("refresh-jobs-btn").addEventListener("click", loadJobs);
      document.getElementById("refresh-traces-btn").addEventListener("click", loadTraces);

      document.getElementById("job-form").addEventListener("submit", async function (ev) {{
        ev.preventDefault();
        const taskInput = document.getElementById("job-task");
        const chk = document.getElementById("job-approval-chk");
        const statusMsg = document.getElementById("job-status-msg");
        let task = taskInput.value.trim() || "Audit quarterly deliveries";
        if (chk.checked && task.toLowerCase().indexOf("requires_approval") === -1) {{
          task = task + " requires_approval";
        }}
        const resp = await apiFetch("/v1/jobs", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ task: task, total_steps: 3 }})
        }});
        const data = await resp.json();
        statusMsg.textContent = resp.ok ? ("Submitted " + data.job_id + " (" + data.status + ")") : (data.error || "Submit failed");
        taskInput.value = "";
        await loadJobs();
      }});

      document.getElementById("chat-form").addEventListener("submit", async function (ev) {{
        ev.preventDefault();
        const promptEl = document.getElementById("chat-prompt");
        const tierEl = document.getElementById("task-type");
        const outEl = document.getElementById("chat-output");
        const metaEl = document.getElementById("chat-meta");
        const sendBtn = document.getElementById("chat-send-btn");
        const prompt = promptEl.value.trim();
        if (!prompt) return;

        sendBtn.disabled = true;
        outEl.textContent = "";
        metaEl.textContent = "Streaming...";
        try {{
          const resp = await apiFetch("/v1/chat/stream", {{
            method: "POST",
            headers: {{ "Content-Type": "application/json" }},
            body: JSON.stringify({{ prompt: prompt, task_type: tierEl.value }})
          }});
          if (!resp.ok) {{
            const err = await resp.json();
            outEl.textContent = err.error || "Request blocked";
            metaEl.textContent = "HTTP " + resp.status;
            return;
          }}
          const reader = resp.body.getReader();
          const decoder = new TextDecoder();
          let buffer = "";
          let curEvent = "";
          while (true) {{
            const chunk = await reader.read();
            if (chunk.done) break;
            buffer += decoder.decode(chunk.value, {{ stream: true }});
            const lines = buffer.split("\\n");
            buffer = lines.pop() || "";
            for (const rawLine of lines) {{
              const line = rawLine.trim();
              if (line.indexOf("event:") === 0) {{
                curEvent = line.slice(6).trim();
              }} else if (line.indexOf("data:") === 0) {{
                const payload = JSON.parse(line.slice(5).trim());
                if (curEvent === "delta" && payload.delta) {{
                  outEl.textContent += payload.delta;
                }} else if (curEvent === "error") {{
                  metaEl.textContent = "Stream error: " + (payload.error || "Unknown streaming failure");
                }} else if (curEvent === "done") {{
                  metaEl.textContent = "provider=" + payload.provider + " | model=" + payload.model + " | tier=" + payload.route_tier + " | failover=" + payload.failover_used + " | latency=" + payload.latency_ms + "ms | cost=$" + payload.cost_usd;
                }}
              }}
            }}
          }}
          await loadMetrics();
          await loadTraces();
        }} catch (_err) {{
          metaEl.textContent = "Stream failed.";
        }} finally {{
          sendBtn.disabled = false;
        }}
      }});

      checkExistingSession();
    }})();
  </script>
</body>
</html>
"""
