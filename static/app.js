const TOKEN_KEY = "resume_matcher_token";

const authView = document.getElementById("authView");
const appView = document.getElementById("appView");
const userNav = document.getElementById("userNav");
const currentUserLabel = document.getElementById("currentUserLabel");
const logoutBtn = document.getElementById("logoutBtn");

const showLoginTab = document.getElementById("showLoginTab");
const showRegisterTab = document.getElementById("showRegisterTab");
const loginForm = document.getElementById("loginForm");
const registerForm = document.getElementById("registerForm");
const loginError = document.getElementById("loginError");
const registerError = document.getElementById("registerError");

const pdfInput = document.getElementById("pdfInput");
const dropzone = document.getElementById("dropzone");
const uploadStatus = document.getElementById("uploadStatus");
const documentList = document.getElementById("documentList");
const clearAllBtn = document.getElementById("clearAllBtn");
const backendStatus = document.getElementById("backendStatus");
const geminiKeyInput = document.getElementById("geminiKeyInput");
const jdInput = document.getElementById("jdInput");
const loadSampleJdBtn = document.getElementById("loadSampleJdBtn");
const runMatchBtn = document.getElementById("runMatchBtn");
const matchSpinner = document.getElementById("matchSpinner");
const emptyResults = document.getElementById("emptyResults");
const matchResults = document.getElementById("matchResults");
const retrieveQueryInput = document.getElementById("retrieveQueryInput");
const runRetrieveBtn = document.getElementById("runRetrieveBtn");
const retrieveResults = document.getElementById("retrieveResults");
const chunkModal = document.getElementById("chunkModal");
const modalTitle = document.getElementById("modalTitle");
const modalBody = document.getElementById("modalBody");
const closeModalBtn = document.getElementById("closeModalBtn");

const SAMPLE_JD = `Backend & RAG Engineer
Responsibilities:
- Build document retrieval pipelines using Python, FastAPI, and FAISS or ChromaDB.
- Parse PDF resumes and technical documents with PyMuPDF and metadata filtering.
- Integrate Gemini or OpenAI APIs for structured extraction and grounded recommendations.
- Write unit and integration tests using pytest and deploy services with Docker.

Required Skills:
Python, FastAPI, FAISS, ChromaDB, PyMuPDF, Gemini API, Docker, pytest, PostgreSQL, REST API`;

function getToken() {
  return localStorage.getItem(TOKEN_KEY) || "";
}

function setToken(token) {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_KEY);
  }
}

function authHeaders(extra = {}) {
  const headers = { ...extra };
  const token = getToken();
  if (token) headers["Authorization"] = `Bearer ${token}`;
  const key = geminiKeyInput.value.trim();
  if (key) headers["x-gemini-api-key"] = key;
  return headers;
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function showAuthScreen(user = null) {
  if (user) {
    authView.classList.add("hidden");
    appView.classList.remove("hidden");
    userNav.classList.remove("hidden");
    currentUserLabel.textContent = `${user.full_name} (${user.email})`;
  } else {
    appView.classList.add("hidden");
    userNav.classList.add("hidden");
    authView.classList.remove("hidden");
    currentUserLabel.textContent = "";
    matchResults.classList.add("hidden");
    emptyResults.classList.remove("hidden");
  }
}

// Switch between Sign in and Create account tabs
showLoginTab.addEventListener("click", () => {
  showLoginTab.classList.add("active");
  showRegisterTab.classList.remove("active");
  loginForm.classList.remove("hidden");
  registerForm.classList.add("hidden");
  loginError.classList.add("hidden");
});

showRegisterTab.addEventListener("click", () => {
  showRegisterTab.classList.add("active");
  showLoginTab.classList.remove("active");
  registerForm.classList.remove("hidden");
  loginForm.classList.add("hidden");
  registerError.classList.add("hidden");
});

loginForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  loginError.classList.add("hidden");
  const email = document.getElementById("loginEmail").value.trim();
  const password = document.getElementById("loginPassword").value;

  try {
    const res = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Sign in failed.");

    setToken(data.access_token);
    showAuthScreen(data.user);
    await refreshWorkspace();
  } catch (err) {
    loginError.textContent = err.message;
    loginError.classList.remove("hidden");
  }
});

registerForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  registerError.classList.add("hidden");
  const full_name = document.getElementById("regName").value.trim();
  const email = document.getElementById("regEmail").value.trim();
  const password = document.getElementById("regPassword").value;

  try {
    const res = await fetch("/api/auth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ full_name, email, password }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Registration failed.");

    setToken(data.access_token);
    showAuthScreen(data.user);
    await refreshWorkspace();
  } catch (err) {
    registerError.textContent = err.message;
    registerError.classList.remove("hidden");
  }
});

logoutBtn.addEventListener("click", () => {
  setToken("");
  showAuthScreen(null);
});

async function checkSession() {
  const token = getToken();
  if (!token) {
    showAuthScreen(null);
    return;
  }
  try {
    const res = await fetch("/api/auth/me", { headers: authHeaders() });
    if (!res.ok) throw new Error("Session expired");
    const user = await res.json();
    showAuthScreen(user);
    await refreshWorkspace();
  } catch {
    setToken("");
    showAuthScreen(null);
  }
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, {
    ...options,
    headers: authHeaders(options.headers || {}),
  });
  if (res.status === 401) {
    setToken("");
    showAuthScreen(null);
    throw new Error("Session expired. Please sign in again.");
  }
  return res;
}

function getSelectedSections() {
  return Array.from(document.querySelectorAll("#sectionFilters input:checked")).map((el) => el.value);
}

function getSelectedDocIds() {
  return Array.from(document.querySelectorAll(".doc-select-cb:checked")).map((el) => el.value);
}

async function refreshWorkspace() {
  try {
    const [healthRes, docsRes] = await Promise.all([
      fetch("/api/health"),
      apiFetch("/api/resumes"),
    ]);
    const health = await healthRes.json();
    const docsData = await docsRes.json();
    const docCount = (docsData.documents || []).length;
    backendStatus.textContent = `${docCount} resume(s), ${docsData.total_indexed_chunks} chunks · ${health.embedding_backend}`;
    renderDocuments(docsData.documents || []);
  } catch {
    backendStatus.textContent = "Unable to connect to server.";
  }
}

function renderDocuments(docs) {
  if (!docs.length) {
    documentList.innerHTML = `<p class="muted">No resumes uploaded yet.</p>`;
    return;
  }
  documentList.innerHTML = docs
    .map((doc) => {
      const counts = Object.entries(doc.section_counts || {})
        .map(([sec, count]) => `${sec}: ${count}`)
        .join(", ");
      return `
        <div class="doc-item">
          <div class="doc-top">
            <label>
              <input type="checkbox" class="doc-select-cb" value="${escapeHtml(doc.doc_id)}" checked />
              <span>${escapeHtml(doc.filename)}</span>
            </label>
          </div>
          <div class="doc-meta">${doc.pages} page(s) · ${doc.total_chunks} chunks</div>
          <div class="doc-meta">${escapeHtml(counts)}</div>
          <div class="doc-actions">
            <button class="text-btn" type="button" onclick="inspectChunks('${escapeHtml(doc.doc_id)}', '${escapeHtml(doc.filename)}')">View sections</button>
            <button class="text-btn danger" type="button" onclick="deleteDoc('${escapeHtml(doc.doc_id)}')">Remove</button>
          </div>
        </div>
      `;
    })
    .join("");
}

async function uploadFiles(fileList) {
  if (!fileList || !fileList.length) return;
  const formData = new FormData();
  for (const file of fileList) {
    formData.append("files", file);
  }
  uploadStatus.textContent = `Uploading ${fileList.length} file(s)...`;
  try {
    const res = await apiFetch("/api/resumes/upload", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    uploadStatus.textContent = `Uploaded ${data.documents.length} PDF(s).`;
    await refreshWorkspace();
  } catch (err) {
    uploadStatus.textContent = `Error: ${err.message}`;
  }
}

window.inspectChunks = async (docId, filename) => {
  modalTitle.textContent = `Parsed sections: ${filename}`;
  modalBody.innerHTML = `<p class="muted">Loading...</p>`;
  chunkModal.classList.remove("hidden");

  try {
    const res = await apiFetch(`/api/resumes/${encodeURIComponent(docId)}/chunks`);
    const chunks = await res.json();
    modalBody.innerHTML = chunks
      .map(
        (c) => `
        <div class="entry-card">
          <span class="tag">${escapeHtml(c.metadata.section)}</span>
          <span class="muted small"> · Page ${c.metadata.page}</span>
          <div class="snippet">${escapeHtml(c.text)}</div>
        </div>
      `
      )
      .join("");
  } catch (err) {
    modalBody.innerHTML = `<p class="muted">${escapeHtml(err.message)}</p>`;
  }
};

window.deleteDoc = async (docId) => {
  await apiFetch(`/api/resumes/${encodeURIComponent(docId)}`, { method: "DELETE" });
  await refreshWorkspace();
};

clearAllBtn.addEventListener("click", async () => {
  await apiFetch("/api/resumes", { method: "DELETE" });
  uploadStatus.textContent = "Cleared all uploaded resumes.";
  await refreshWorkspace();
});

closeModalBtn.addEventListener("click", () => chunkModal.classList.add("hidden"));

pdfInput.addEventListener("change", (e) => uploadFiles(e.target.files));
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  uploadFiles(e.dataTransfer.files);
});

loadSampleJdBtn.addEventListener("click", () => {
  jdInput.value = SAMPLE_JD;
});

document.querySelectorAll(".subtab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".subtab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

runMatchBtn.addEventListener("click", async () => {
  const jd = jdInput.value.trim();
  if (jd.length < 20) {
    alert("Please paste a job description (at least 20 characters).");
    return;
  }

  runMatchBtn.disabled = true;
  matchSpinner.classList.remove("hidden");

  try {
    const sections = getSelectedSections();
    const docIds = getSelectedDocIds();
    const res = await apiFetch("/api/match", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        job_description: jd,
        sections: sections.length ? sections : null,
        doc_ids: docIds.length ? docIds : null,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Match failed");
    renderMatchResults(data);
  } catch (err) {
    alert(err.message);
  } finally {
    runMatchBtn.disabled = false;
    matchSpinner.classList.add("hidden");
  }
});

function renderTags(items, cls) {
  if (!items || !items.length) return `<span class="muted small">None</span>`;
  return items.map((item) => `<span class="tag ${cls}">${escapeHtml(item)}</span>`).join("");
}

function renderMatchResults(data) {
  emptyResults.classList.add("hidden");
  matchResults.classList.remove("hidden");

  document.getElementById("overallScore").textContent = `${data.overall_match_score}%`;
  document.getElementById("summaryRecommendation").textContent = data.summary_recommendation;
  document.getElementById("activeBackends").textContent = `Search: ${data.embedding_backend} · Analysis: ${data.llm_backend}`;

  const sectionBars = Object.entries(data.section_scores || {});
  document.getElementById("sectionScores").innerHTML = sectionBars.length
    ? sectionBars
        .map(
          ([sec, val]) => `
        <div class="bar-row">
          <span>${escapeHtml(sec)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, val)}%"></div></div>
          <span>${val}%</span>
        </div>
      `
        )
        .join("")
    : `<p class="muted small">No section scores available.</p>`;

  const gap = data.skill_gap;
  document.getElementById("skillCoverageBadge").textContent = `${gap.skill_coverage_pct}% covered`;
  document.getElementById("matchedSkills").innerHTML = renderTags(gap.matched_skills, "ok");
  document.getElementById("partialSkills").innerHTML = renderTags(gap.partial_skills, "warn");
  document.getElementById("missingSkills").innerHTML = renderTags(gap.missing_skills, "miss");

  document.getElementById("bulletRewrites").innerHTML = (data.bullet_rewrites || []).length
    ? data.bullet_rewrites
        .map(
          (b) => `
        <div class="entry-card">
          <div>
            <span class="tag">${escapeHtml(b.section)}</span>
            <span class="muted small"> · ${escapeHtml(b.filename)}</span>
          </div>
          <div class="rewrite-grid">
            <div>
              <div class="muted small">Original</div>
              <div>${escapeHtml(b.original_bullet)}</div>
            </div>
            <div>
              <div class="muted small">Suggested revision</div>
              <div><strong>${escapeHtml(b.rewritten_bullet)}</strong></div>
            </div>
          </div>
        </div>
      `
        )
        .join("")
    : `<p class="muted small">No experience or project bullets found to rewrite.</p>`;

  document.getElementById("interviewQuestions").innerHTML = (data.interview_questions || [])
    .map(
      (q, i) => `
      <div class="entry-card">
        <div>
          <span class="tag">${escapeHtml(q.category)}</span>
          <span class="muted small"> · ${escapeHtml(q.grounded_section)}</span>
        </div>
        <div style="margin-top:6px;"><strong>${i + 1}.</strong> ${escapeHtml(q.question)}</div>
        <div class="muted small" style="margin-top:4px;">${escapeHtml(q.rationale)}</div>
      </div>
    `
    )
    .join("");

  document.getElementById("requirementMatches").innerHTML = (data.requirement_matches || [])
    .map(
      (rm) => `
      <div class="entry-card">
        <div class="panel-header">
          <div>
            <span class="tag">${escapeHtml(rm.category)}</span>
            <strong> ${escapeHtml(rm.requirement)}</strong>
          </div>
          <span class="tag">${Math.round(rm.best_similarity * 100)}% match</span>
        </div>
        ${(rm.matched_chunks || [])
          .map(
            (ch) => `
          <div class="snippet">
            <div class="muted small">${escapeHtml(ch.filename)} · ${escapeHtml(ch.section)} · Page ${ch.page} · Score ${ch.similarity}</div>
            ${escapeHtml(ch.text)}
          </div>
        `
          )
          .join("")}
      </div>
    `
    )
    .join("");
}

runRetrieveBtn.addEventListener("click", async () => {
  const query = retrieveQueryInput.value.trim();
  if (query.length < 2) return;

  const sections = getSelectedSections();
  const docIds = getSelectedDocIds();
  try {
    const res = await apiFetch("/api/retrieve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        sections: sections.length ? sections : null,
        doc_ids: docIds.length ? docIds : null,
        top_k: 6,
      }),
    });
    const data = await res.json();
    retrieveResults.innerHTML = (data.results || []).length
      ? data.results
          .map(
            (ch) => `
          <div class="entry-card">
            <span class="tag">${escapeHtml(ch.section)}</span>
            <span class="muted small"> · ${escapeHtml(ch.filename)} · Page ${ch.page} · Score ${ch.similarity}</span>
            <div class="snippet">${escapeHtml(ch.text)}</div>
          </div>
        `
          )
          .join("")
      : `<p class="muted">No matching sections found.</p>`;
  } catch (err) {
    alert(err.message);
  }
});

checkSession();
