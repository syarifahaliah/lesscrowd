const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const USER_KEY = "lesscrowd_user", SESSION_KEY = "lesscrowd_session";
const userId = localStorage.getItem(USER_KEY) || (() => { const u = "u_" + Math.random().toString(36).slice(2, 10); localStorage.setItem(USER_KEY, u); return u; })();
let sessionId = sessionStorage.getItem(SESSION_KEY) || "";
let mode = "lesscrowd", profile = { skills: [] }, jobs = [], levelFilter = "all", market = "MY";

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const text = await r.text();
  let j;
  try { j = JSON.parse(text); } catch { throw new Error(`Server error ${r.status}. Check the Terminal window for details.`); }
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

/* ------------------------------------------------------------ small, safe Markdown */
const inline = (s) => esc(s)
  .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
  .replace(/(^|[^*])\*(?!\s)(.+?)\*(?!\*)/g, "$1<i>$2</i>")
  .replace(/`([^`]+)`/g, "<code>$1</code>");
/* job lines: "Title at Company - Low (job 123)" -> name + coloured level pill; the job number is hidden */
const JOB_ID_TAIL = /\s*[\[(]\s*(?:job(?:_id)?\s*#?\s*)?\d{6,12}\s*[\])]/gi;
function jobLine(s) {
  const m = s.match(/^(.*?)\s*[-–—:]\s*(Low|Medium|High)(?:\s+competition)?\s*[.]?\s*(?:[\[(]\s*(?:job(?:_id)?\s*#?\s*)?\d{6,12}\s*[\])])?\s*$/i);
  if (!m) return null;
  const lvl = m[2][0].toUpperCase() + m[2].slice(1).toLowerCase();
  return `<span class="jl-name">${inline(m[1].replace(JOB_ID_TAIL, ""))}</span><span class="lvl ${lvl.toLowerCase()}">${lvl}</span>`;
}
function md(text) {
  const out = []; let list = null;
  const close = () => { if (list) { out.push(`</${list}>`); list = null; } };
  const lines = String(text).split("\n");
  const isItem = (l) => /^\s*(?:[-*•]|\d+[.)])\s+/.test(l) || !!jobLine(l.trim());
  lines.forEach((raw, i) => {
    const line = raw.trimEnd();
    let m;
    if (!line.trim() && list) {             // a blank line between list items keeps the list together
      const next = lines.slice(i + 1).find((l) => l.trim());
      if (next && isItem(next)) return;
    }
    const item = (t) => { const j = jobLine(t); return j ? `<li class="job-line">${j}</li>` : `<li>${inline(t.replace(JOB_ID_TAIL, ""))}</li>`; };
    if ((m = line.match(/^\s*[-*•]\s+(.*)$/))) { if (list !== "ul") { close(); out.push("<ul>"); list = "ul"; } out.push(item(m[1])); }
    else if ((m = line.match(/^\s*(\d+)[.)]\s+(.*)$/))) { if (list !== "ol") { close(); out.push(`<ol start="${m[1]}">`); list = "ol"; } out.push(item(m[2])); }
    else if (jobLine(line.trim())) { if (list !== "ol") { close(); out.push("<ol>"); list = "ol"; } out.push(item(line.trim())); }
    else if (!line.trim()) { close(); }
    else if ((m = line.match(/^#{1,4}\s*(.*)$/))) { close(); out.push(`<p><b>${inline(m[1])}</b></p>`); }
    else if (/^\(?verification removed/i.test(line.trim())) { /* shown as a badge instead */ }
    else { close(); out.push(`<p>${inline(line.replace(JOB_ID_TAIL, ""))}</p>`); }
  });
  close();
  return out.join("");
}

/* ------------------------------------------------------------ crowd illustrations */
function drawCrowd(el, n, size, you) {
  const w = el.clientWidth || 300, h = el.clientHeight || 80, dots = [];
  for (let i = 0; i < n; i++) {
    const d = document.createElement("i");
    const x = Math.random() * (w * 0.55), y = Math.random() * (h - size);
    d.style.left = `${x}px`; d.style.top = `${y}px`;
    el.appendChild(d); dots.push(d);
  }
  if (you) {
    const me = document.createElement("i"); me.className = "you";
    me.style.left = `${w * 0.3}px`; me.style.top = `${h / 2 - 10}px`;
    el.appendChild(me);
    // the one orchestrated moment: you step out of the crowd
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
      me.animate([{ left: `${w * 0.3}px` }, { left: `${w * 0.82}px` }],
        { duration: 1400, delay: 350, easing: "cubic-bezier(.2,.8,.2,1)", fill: "forwards" });
    } else { me.style.left = `${w * 0.82}px`; }
  }
}

/* ------------------------------------------------------------ messages */
function addMsg(role, html, cls = "") {
  $("#welcome")?.remove();
  const el = document.createElement("div");
  el.className = "msg " + role;
  el.innerHTML = (role === "bot" ? `<img class="avatar" src="/static/logo.svg" alt="">` : "") + `<div class="bubble ${cls}">${html}</div>`;
  $("#messages").appendChild(el);
  $("#messages").scrollTop = $("#messages").scrollHeight;
  return el;
}

function metaHtml(res) {
  const v = res.verification || {}, tags = [];
  if (res.mode === "plain_rag") tags.push(`<span class="tag rag">Plain RAG · not verified</span>`);
  else tags.push(v.verified ? `<span class="tag ok">✓ Numbers verified</span>` : `<span class="tag warn" title="Sentences with figures that could not be traced to the data were removed">${v.n_removed ? `Removed ${v.n_removed} unverified ${v.n_removed === 1 ? "figure" : "figures"}` : "Level corrected by verifier"}</span>`);
  const toolNames = { search_jobs: "Job search", compute_stats: "Exact statistics", predict_competition: "Competition model",
    recall_profile: "Your profile", update_profile: "Saved skills", retrieve_top_k: "Top-5 retrieval" };
  (res.trace || []).forEach((s) => s.tool && tags.push(`<span class="tag">${esc(toolNames[s.tool] || s.tool)}</span>`));
  tags.push(`<span>${res.seconds}s</span>`);
  const thumbs = res.message_id ? `<span class="thumbs" data-id="${res.message_id}"><button data-r="1" aria-label="Helpful">👍</button><button data-r="-1" aria-label="Not helpful">👎</button></span>` : "";
  const trace = `<details class="trace"><summary>How this answer was made</summary><pre>${esc(JSON.stringify(
    { steps: (res.trace || []).map((s) => ({ tool: s.tool, input: s.args, result: s.observation })), verification: v }, null, 2))}</pre></details>`;
  return `<div class="meta">${tags.join("")}${thumbs}</div>${trace}`;
}

/* ------------------------------------------------------------ profile */
function renderProfile(p) {
  if (!p) return;
  profile = p;
  $("#remoteOnly").checked = !!p.remote_only;
  $("#skills").innerHTML = (p.skills || []).length
    ? p.skills.map((s) => `<span class="skill">${esc(s)}<button type="button" data-skill="${esc(s)}" aria-label="Remove ${esc(s)}">×</button></span>`).join("")
    : `<span class="none">No skills yet. Add them here or tell me in the chat.</span>`;
  $("#seen").textContent = p.viewed_job_ids?.length ? `${p.viewed_job_ids.length} jobs already shown to you. New searches show different ones.` : "";
  renderJobs();
}
async function saveSkills(skills) { renderProfile(await api("/api/profile", { user_id: userId, skills })); }

/* ------------------------------------------------------------ jobs */
function meter(level, p) {
  const filled = p == null ? 0 : Math.max(1, Math.round(p * 10));
  const dots = Array.from({ length: 10 }, (_, i) => `<i class="${i < filled ? "f" : ""}"></i>`).join("");
  return `<div class="meter ${esc(level)}" title="Predicted chance this job is crowded: ${p == null ? "n/a" : Math.round(p * 100) + "%"}">
    <span class="lvl">${esc(level || "?")}</span><span class="dots">${dots}</span></div>`;
}
function renderJobs() {
  const mine = new Set((profile.skills || []).map((s) => s.toLowerCase()));
  const list = jobs.filter((j) => levelFilter === "all" || j.competition_level === levelFilter);
  $("#jobCount").textContent = jobs.length ? `${list.length} of ${jobs.length}` : "";
  if (!jobs.length) return;
  if (!list.length) { $("#jobs").innerHTML = `<div class="empty"><p>No ${levelFilter.toLowerCase()} competition jobs in this list yet.</p></div>`; return; }
  $("#jobs").innerHTML = list.map((j) => {
    const skills = (j.skills || "").split(", ").filter(Boolean)
      .map((s) => `<span class="${mine.has(s.toLowerCase()) ? "match" : ""}">${esc(s)}</span>`).join("");
    const sal = j.salary ? `<div class="salary">${j.salary_unit === "RM/month" ? "RM " + Number(j.salary).toLocaleString() + " / month"
      : "USD " + Number(j.salary).toLocaleString() + " / year"}</div>` : `<div class="salary none">Salary not stated</div>`;
    return `<article class="job ${j._new ? "new" : ""}">
      <div class="job-top"><div><h3>${esc(j.title)}</h3>
        <div class="where">${esc(j.company)}${j.location ? " · " + esc(j.location) : ""}${j.remote ? " · Remote" : ""}</div></div>
        ${meter(j.competition_level, j.p_crowded)}</div>
      ${sal}${skills ? `<div class="tags">${skills}</div>` : ""}
      <div class="job-actions">
        <button type="button" data-ask="${j.job_id}">Ask about this job</button>
        ${j.url ? `<a href="${esc(j.url)}" target="_blank" rel="noopener">View posting</a>` : ""}
      </div></article>`;
  }).join("");
  jobs.forEach((j) => delete j._new);
}
function addJobs(newJobs) {
  if (!newJobs?.length) return;
  const have = new Set(jobs.map((j) => j.job_id));
  const fresh = newJobs.filter((j) => !have.has(j.job_id)).map((j) => ({ ...j, _new: true }));
  jobs = [...fresh, ...jobs];
  renderJobs();
}

/* ------------------------------------------------------------ send */
async function send(text, shown) {
  text = (text ?? $("#input").value).trim();
  if (!text) return;
  $("#input").value = ""; autosize();
  addMsg("user", esc(shown || text));
  const wait = addMsg("bot", `<span class="typing" aria-label="Thinking"><i></i><i></i><i></i></span>`);
  $("#send").disabled = true;
  try {
    const res = await api("/api/chat", { message: text, session_id: sessionId, user_id: userId, mode });
    sessionId = res.session_id; sessionStorage.setItem(SESSION_KEY, sessionId);
    wait.querySelector(".bubble").innerHTML = md(res.answer) + metaHtml(res);
    addJobs(res.jobs); renderProfile(res.profile);
  } catch (e) {
    const b = wait.querySelector(".bubble"); b.classList.add("error");
    b.innerHTML = `<p><b>Something went wrong.</b> ${esc(e.message)}</p>`;
  } finally {
    $("#send").disabled = false; $("#messages").scrollTop = $("#messages").scrollHeight; $("#input").focus();
  }
}
function autosize() { const t = $("#input"); t.style.height = "auto"; t.style.height = Math.min(t.scrollHeight, 160) + "px"; }

/* ------------------------------------------------------------ events */
$("#form").addEventListener("submit", (e) => { e.preventDefault(); send(); });
$("#input").addEventListener("input", autosize);
$("#input").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } });
document.addEventListener("click", async (e) => {
  const starter = e.target.closest(".starter"); if (starter) return send(starter.dataset.q);
  const ask = e.target.closest("[data-ask]");
  if (ask) {
    const j = jobs.find((x) => String(x.job_id) === ask.dataset.ask) || {};
    const name = j.title ? `${j.title}${j.company ? " at " + j.company : ""}` : "this job";
    return send(`Tell me about the job "${name}" (job_id ${ask.dataset.ask}): what skills it needs and how competitive it is. Refer to it by its title, not its ID.`,
                `Tell me about ${name}: what skills it needs and how competitive it is.`);
  }
  const rm = e.target.closest("[data-skill]"); if (rm) return saveSkills(profile.skills.filter((s) => s !== rm.dataset.skill));
  const f = e.target.closest(".filter");
  if (f) { levelFilter = f.dataset.level; $$(".filter").forEach((x) => x.classList.toggle("on", x === f)); return renderJobs(); }
  const seg = e.target.closest(".segmented button");
  if (seg) { mode = seg.dataset.mode; $$(".segmented button").forEach((b) => { b.classList.toggle("on", b === seg); b.setAttribute("aria-checked", b === seg); }); return; }
  const t = e.target.closest(".thumbs button");
  if (t) {
    const box = t.parentElement; $$("button", box).forEach((x) => x.classList.remove("on")); t.classList.add("on");
    await api("/api/feedback", { message_id: Number(box.dataset.id), session_id: sessionId, rating: Number(t.dataset.r) });
  }
});
$("#addSkill").addEventListener("submit", (e) => {
  e.preventDefault();
  const v = $("#skillInput").value.trim(); if (!v) return;
  $("#skillInput").value = "";
  if (!profile.skills.map((s) => s.toLowerCase()).includes(v.toLowerCase())) saveSkills([...profile.skills, v]);
});
$("#remoteOnly").addEventListener("change", async (e) => renderProfile(await api("/api/profile", { user_id: userId, remote_only: e.target.checked })));
$("#clearProfile").addEventListener("click", async () => {
  await api("/api/profile/clear", { user_id: userId }); jobs = [];
  $("#jobs").innerHTML = `<div class="empty"><p>Ask for recommendations and your matched jobs will appear here.</p></div>`;
  renderProfile(await api(`/api/profile?user_id=${userId}`));
});

/* ------------------------------------------------------------ start */
(async () => {
  drawCrowd($(".crowd-hero"), 22, 14, true);
  $$(".crowd-mini").forEach((el) => drawCrowd(el, 9, 9, false));
  try {
    const h = await api("/api/health");
    market = h.market;
    $("#status").className = "status ok";
    $("#status span").textContent = `${h.market === "MY" ? "JobStreet Malaysia" : "LinkedIn"} · ${h.pool_size} jobs · ${h.llm}`;
    $("#dataNote").textContent = h.market === "MY"
      ? "Jobs: JobStreet Malaysia, March–June 2024. Competition levels are estimates from a model trained on LinkedIn data, because JobStreet does not publish applicant counts."
      : "Jobs: LinkedIn postings, April 2024, mostly US employers. Remote does not always mean an employer hires from Malaysia.";
  } catch { $("#status").className = "status err"; $("#status span").textContent = "Server offline"; }
  renderProfile(await api(`/api/profile?user_id=${userId}`));
})();
