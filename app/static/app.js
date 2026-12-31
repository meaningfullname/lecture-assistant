// ---------- helpers ----------
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// Мини-markdown: **жирный**, `код`, списки, абзацы. Сначала экранируем HTML.
function md(text) {
  const inline = (s) => esc(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
  const out = [];
  let list = null;
  for (const raw of String(text).split("\n")) {
    const line = raw.trim();
    const ul = line.match(/^[-*•]\s+(.*)/);
    const ol = line.match(/^\d+[.)]\s+(.*)/);
    if (ul || ol) {
      const type = ul ? "ul" : "ol";
      if (!list || list.type !== type) { if (list) out.push(`</${list.type}>`); list = { type }; out.push(`<${type}>`); }
      out.push(`<li>${inline((ul || ol)[1])}</li>`);
      continue;
    }
    if (list) { out.push(`</${list.type}>`); list = null; }
    if (line) out.push(`<p>${inline(line)}</p>`);
  }
  if (list) out.push(`</${list.type}>`);
  return out.join("");
}

async function api(path, body) {
  const res = await fetch(path, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : {});
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join("; ") : data.detail;
    throw new Error(detail || `Ошибка ${res.status}`);
  }
  return data;
}

// ---------- tabs ----------
let monitorTimer = null;
document.querySelectorAll(".tab").forEach((btn) => btn.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${btn.dataset.tab}`));
  clearInterval(monitorTimer);
  if (btn.dataset.tab === "monitor") { loadMetrics(); monitorTimer = setInterval(loadMetrics, 5000); }
}));

// ---------- health ----------
async function loadHealth() {
  const box = $("#status"), txt = $("#status-text");
  try {
    const h = await api("/api/health");
    const sc = $("#slides-count");
    if (sc) sc.textContent = h.index_slides;
    box.className = "status " + (h.gemini_configured ? "ok" : "warn");
    txt.textContent = h.gemini_configured ? (h.active_model || "gemini") : "без gemini";
  } catch {
    box.className = "status bad"; txt.textContent = "сервер недоступен";
  }
}

// ---------- chat ----------
const chat = $("#chat"), form = $("#composer"), input = $("#question"), send = $("#send");

function addTurn(question) {
  $("#intro")?.remove();
  const el = document.createElement("div");
  el.className = "turn";
  el.innerHTML = `<p class="q">${esc(question)}</p><div class="thinking">ищу в лекциях</div>`;
  chat.appendChild(el);
  chat.scrollTop = chat.scrollHeight;
  return el;
}

function renderAnswer(el, question, r) {
  const status = r.mode === "fallback" ? `<span class="warn">без генерации</span>`
    : r.found ? `<span class="ok">по лекциям</span>` : `<span>нет в лекциях</span>`;
  const sources = r.sources?.length ? `
    <div class="sources">
      ${r.sources.map((s) => `
        <div class="source" tabindex="0">
          <div class="source-head"><span class="lec">${esc(s.lecture)}</span>
            <span class="sl">слайд ${s.slide}</span><span class="ttl">${esc(s.title)}</span></div>
          <div class="source-excerpt">${esc(s.excerpt)}</div>
        </div>`).join("")}
    </div>` : "";
  el.innerHTML = `
    <p class="q">${esc(question)}</p>
    <div class="a ${r.found ? "" : "notfound"}">${md(r.answer)}</div>
    ${r.warning ? `<div class="warning">${esc(r.warning)}</div>` : ""}
    ${sources}
    <div class="meta">${status}<span>${r.latency_ms} мс${r.cached ? " · из кэша" : ""}</span>${r.model ? `<span>${esc(r.model)}</span>` : ""}</div>`;
  el.querySelectorAll(".source").forEach((s) => {
    const toggle = () => s.classList.toggle("open");
    s.addEventListener("click", toggle);
    s.addEventListener("keydown", (e) => { if (e.key === "Enter") toggle(); });
  });
}

async function ask(question) {
  question = question.trim();
  if (!question) return;
  input.value = ""; autosize(); send.disabled = true;
  const turn = addTurn(question);
  try {
    renderAnswer(turn, question, await api("/api/ask", { question }));
  } catch (e) {
    turn.innerHTML = `<p class="q">${esc(question)}</p><div class="warning">${esc(e.message)}</div>`;
  } finally {
    send.disabled = false; input.focus();
    chat.scrollTop = chat.scrollHeight;
    loadHealth();
  }
}

function autosize() { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 160) + "px"; }
input.addEventListener("input", autosize);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
});
form.addEventListener("submit", (e) => { e.preventDefault(); if (!send.disabled) ask(input.value); });
document.querySelectorAll(".example").forEach((c) => c.addEventListener("click", () => ask(c.textContent)));

// ---------- quiz ----------
const quizState = { right: 0, total: 0 };
async function loadLectures() {
  const list = await api("/api/lectures");
  const lc = $("#lectures-count");
  if (lc) lc.textContent = list.length;
  const sel = $("#quiz-lecture");
  list.forEach((l) => sel.insertAdjacentHTML("beforeend", `<option value="${esc(l.lecture)}">${esc(l.lecture)}</option>`));
}

async function newQuiz() {
  const box = $("#quiz-box"), btn = $("#quiz-new");
  btn.disabled = true;
  box.className = "quiz-card empty";
  box.innerHTML = `<div class="thinking">составляю вопрос</div>`;
  try {
    const q = await api("/api/quiz", { lecture: $("#quiz-lecture").value || null });
    box.className = "quiz-card";
    box.innerHTML = `
      <div class="quiz-src">${esc(q.lecture)} · слайды ${q.slides.join(", ")}</div>
      <p class="quiz-q">${esc(q.question)}</p>
      <div class="options">${q.options.map((o, i) => `
        <button class="option" data-i="${i}"><span class="letter">${"ABCD"[i]}</span><span>${esc(o)}</span></button>`).join("")}
      </div>`;
    box.querySelectorAll(".option").forEach((opt) => opt.addEventListener("click", () => {
      const i = +opt.dataset.i, ok = i === q.correct_index;
      quizState.total++; if (ok) quizState.right++;
      $("#quiz-score").textContent = `${quizState.right} / ${quizState.total}`;
      box.querySelectorAll(".option").forEach((b) => {
        b.disabled = true;
        if (+b.dataset.i === q.correct_index) b.classList.add("correct");
        else if (b === opt) b.classList.add("wrong");
      });
      box.insertAdjacentHTML("beforeend", `<div class="explain"><b>${ok ? "Верно." : "Неверно."}</b> ${esc(q.explanation)}</div>`);
    }));
  } catch (e) {
    box.className = "quiz-card empty";
    box.innerHTML = `<p class="warning">${esc(e.message)}</p>`;
  } finally {
    btn.disabled = false;
  }
}
$("#quiz-new").addEventListener("click", newQuiz);

// ---------- monitoring ----------
const fmtUptime = (s) => s < 3600 ? `работает ${Math.floor(s / 60)} мин` : `работает ${Math.floor(s / 3600)} ч ${Math.floor((s % 3600) / 60)} мин`;
const pct = (x) => `${Math.round((x || 0) * 100)}<small> %</small>`;

async function loadMetrics() {
  let m;
  try { m = await api("/api/metrics"); } catch { return; }
  $("#uptime").textContent = fmtUptime(m.uptime_s);
  const kpis = [
    ["Вопросов", m.questions],
    ["Квизов", m.quizzes],
    ["Среднее время", m.latency_ms.avg != null ? `${m.latency_ms.avg}<small> мс</small>` : "—"],
    ["Нет в лекциях", pct(m.not_found_rate)],
    ["Ошибок", m.errors],
  ];
  $("#kpis").innerHTML = kpis.map(([l, v]) => `<div class="kpi"><div class="label">${l}</div><div class="value">${v}</div></div>`).join("");

  const max = Math.max(1, ...m.top_lectures.map(([, n]) => n));
  $("#bars").innerHTML = m.top_lectures.length ? m.top_lectures.map(([name, n]) => `
    <div class="bar-row"><div>${esc(name)}
      <div class="bar-track"><div class="bar-fill" style="width:${(n / max) * 100}%"></div></div></div>
      <b>${n}</b></div>`).join("") : `<div class="empty-note">Пока нет ответов.</div>`;

  const L = m.latency_ms;
  $("#latency").innerHTML = [
    ["Медиана, p50", L.p50 != null ? `${L.p50} мс` : "—"],
    ["p95", L.p95 != null ? `${L.p95} мс` : "—"],
    ["Gemini, среднее", m.llm_latency_avg_ms != null ? `${m.llm_latency_avg_ms} мс` : "—"],
    ["Из кэша", m.cached_answers ?? 0],
    ["Без генерации", m.fallback_answers],
  ].map(([k, v]) => `<div class="lat-row"><span>${k}</span><b>${v}</b></div>`).join("");

  const labels = { ask: "вопрос", quiz: "квиз", llm: "llm" };
  $("#recent tbody").innerHTML = m.recent.map((r) => {
    const res = r.status === "error" ? `<span class="res-err">ошибка</span>`
      : r.endpoint === "ask" ? (r.found ? `<span class="res-ok">найдено</span>` : `<span class="res-none">нет в лекциях</span>`)
      : `<span class="res-ok">ok</span>`;
    return `<tr><td class="time">${new Date(r.ts * 1000).toLocaleTimeString("ru-RU")}</td><td>${labels[r.endpoint] || r.endpoint}</td>
      <td class="q">${esc(r.question || r.top_lecture || "")}</td><td>${res}</td><td class="num">${r.latency_ms ?? "—"}</td></tr>`;
  }).join("") || `<tr><td colspan="5" class="empty-note">Пока пусто.</td></tr>`;
}

// ---------- init ----------
loadHealth();
loadLectures().catch(() => {});
input.focus();

// Ссылки вида /?q=вопрос (сразу задать вопрос) и /?tab=monitor (открыть вкладку)
const params = new URLSearchParams(location.search);
if (params.get("tab")) document.querySelector(`.tab[data-tab="${CSS.escape(params.get("tab"))}"]`)?.click();
if (params.get("q")) ask(params.get("q"));
