// Main SPA Controller for VOICE GUY Web Studio

import { api } from "./api.js";
import { StudioPlayer } from "./player.js";
import { MicRecorder } from "./recorder.js";

const VIEW_META = {
  console: ["Agent Console", "Direct VOICE GUY by voice or text — autonomous multi-step audio production."],
  agents: ["Voice Agents", "Create custom conversational AI voice personas with built-in or cloned voices."],
  tts: ["Speech Synthesis", "300+ free multilingual neural voices and offline Kokoro-82M studio TTS."],
  cloning: ["Voice Lab & Cloning", "Clone any voice from a short recording or audio sample and explore the voice library."],
  sfx: ["Sound Effects", "Generate stereo 44.1 kHz foley, multi-event scenes, ambience, and UI sounds from text."],
  isolator: ["Isolator & Voice Changer", "Remove background noise/music and convert speech into any built-in or cloned voice."],
  stt: ["Speech to Text (Scribe)", "Faster-Whisper transcription with speaker diarization, word timestamps, SRT & VTT."],
  studio: ["Multi-Speaker Studio", "Script multi-character podcasts and audiobooks with loudness mastering & SRT."],
  dubbing: ["Auto-Dubbing", "Translate and time-align audio or video into 19+ languages automatically."],
  history: ["History", "Replay, inspect waveforms, and download every generation."],
  api: ["API & CLI", "Drop-in ElevenLabs-compatible REST API, VOICE GUY endpoints, and CLI reference."],
};

const state = {
  view: "console",
  voices: [],
  agents: [],
  activeAgentId: "voice_guy_core",
  consoleAttachment: null,
  cloneRecordedFile: null,
  sttRecordedFile: null,
  sttLastResult: null,
  sttTab: "text",
  studioProjects: [],
  activeProject: null,
  dubPollTimer: null,
  systemStatus: null,
};

const player = new StudioPlayer();
const consoleMic = new MicRecorder();
const cloneMic = new MicRecorder();
const sttMic = new MicRecorder();

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function toast(msg, isError = false) {
  const stack = $("toast-stack");
  const el = document.createElement("div");
  el.className = `toast${isError ? " error" : ""}`;
  el.textContent = msg;
  stack.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

function downloadText(filename, content) {
  const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// ---------- Navigation ----------

function switchView(view) {
  state.view = view;
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === view);
  });
  document.querySelectorAll(".view").forEach((s) => {
    s.classList.toggle("active", s.id === `view-${view}`);
  });
  const [title, sub] = VIEW_META[view] || ["VOICE GUY", ""];
  $("topbar-title").textContent = title;
  $("topbar-subtitle").textContent = sub;
  $("sidebar").classList.remove("open");

  if (view === "history") loadHistory();
  if (view === "dubbing") loadDubbingJobs();
  if (view === "studio") loadStudioProjects();
  if (view === "cloning") renderVoiceLibrary();
  if (view === "api") renderApiSnippets();
}

// ---------- Data Bootstrapping ----------

async function loadSystemStatus() {
  try {
    const s = await api.getSystemStatus();
    state.systemStatus = s;
    const hw = s.hardware;
    $("hw-device-text").textContent = `${hw.device.toUpperCase()} · ${hw.cpu_count} cores`;
    $("clone-engine-badge").textContent = s.engines.voice_cloning.active;

    const brain = s.agent_brain;
    $("console-brain-status").textContent = brain.ollama_connected
      ? `Autonomous Planner + Local Ollama (${brain.ollama_model})`
      : "Built-in Autonomous Planner active (0 API keys). Tip: start Ollama locally to add open-ended LLM chat.";

    // Populate dubbing language dropdowns
    const langs = s.supported_dub_languages || [];
    const srcSel = $("dub-source-lang");
    const tgtSel = $("dub-target-lang");
    srcSel.innerHTML = `<option value="auto">Auto-detect</option>` + langs.map((l) => `<option value="${l.code}">${escapeHtml(l.name)}</option>`).join("");
    tgtSel.innerHTML = langs.map((l) => `<option value="${l.code}" ${l.code === "es" ? "selected" : ""}>${escapeHtml(l.name)}</option>`).join("");

    renderDiagnostics();
  } catch (err) {
    console.error(err);
  }
}

async function loadVoices() {
  try {
    const data = await api.listVoices();
    state.voices = data.voices || [];
    populateVoiceSelects();
    renderVoiceLibrary();
  } catch (err) {
    toast(`Failed to load voices: ${err.message}`, true);
  }
}

function populateVoiceSelects(filterText = "") {
  const q = filterText.trim().toLowerCase();
  const list = q
    ? state.voices.filter((v) =>
        `${v.name} ${v.voice_id} ${v.category} ${v.description} ${JSON.stringify(v.labels)}`.toLowerCase().includes(q)
      )
    : state.voices;

  const opts = list
    .slice(0, 260)
    .map((v) => {
      const tag = v.category === "cloned" ? "[Cloned] " : v.category === "offline" ? "[Offline] " : "";
      return `<option value="${escapeHtml(v.voice_id)}">${escapeHtml(tag + v.name)}</option>`;
    })
    .join("");

  const ttsSel = $("tts-voice-select");
  const prevTts = ttsSel.value;
  ttsSel.innerHTML = opts || `<option value="en-US-AndrewMultilingualNeural">Andrew (Default)</option>`;
  if (prevTts && [...ttsSel.options].some((o) => o.value === prevTts)) ttsSel.value = prevTts;

  if (!q) {
    const agentSel = $("voice-guy-select");
    const prevAg = agentSel.value;
    agentSel.innerHTML = opts;
    if (prevAg && [...agentSel.options].some((o) => o.value === prevAg)) agentSel.value = prevAg;

    const dubSel = $("dub-voice-select");
    dubSel.innerHTML = `<option value="">Auto-match native speaker</option>` + opts;

    const s2sSel = $("s2s-voice-select");
    if (s2sSel) s2sSel.innerHTML = opts;
  }
}

async function loadAgents() {
  try {
    const data = await api.listAgents();
    state.agents = data.agents || [];
    const sel = $("console-agent-select");
    sel.innerHTML = state.agents
      .map((a) => `<option value="${escapeHtml(a.agent_id)}">${escapeHtml(a.name)} — ${escapeHtml(a.role)}</option>`)
      .join("");
    if (state.agents.some((a) => a.agent_id === state.activeAgentId)) {
      sel.value = state.activeAgentId;
    } else if (state.agents.length) {
      state.activeAgentId = state.agents[0].agent_id;
    }
    renderAgentsGrid();
    await loadConsoleMessages();
  } catch (err) {
    toast(`Failed to load agents: ${err.message}`, true);
  }
}

// ---------- VIEW 1: AGENT CONSOLE ----------

async function loadConsoleMessages() {
  const feed = $("console-feed");
  const agent = state.agents.find((a) => a.agent_id === state.activeAgentId);
  const data = await api.getAgentMessages(state.activeAgentId);
  const msgs = data.messages || [];

  feed.innerHTML = "";
  if (!msgs.length && agent) {
    appendChatBubble({
      role: "assistant",
      sender: agent.name,
      content: agent.first_message || "Hello! I am VOICE GUY. Tell me what to build.",
      steps: [],
      artifacts: [],
    });
    return;
  }

  for (const m of msgs) {
    appendChatBubble({
      role: m.role,
      sender: m.role === "user" ? "You" : agent?.name || "VOICE GUY",
      content: m.content,
      steps: m.steps || [],
      artifacts: m.artifacts || [],
    });
  }
  feed.scrollTop = feed.scrollHeight;
}

function appendChatBubble({ role, sender, content, steps = [], artifacts = [] }) {
  const feed = $("console-feed");
  const wrap = document.createElement("div");
  wrap.className = `chat-msg ${role}`;

  let html = `<div class="msg-role">${escapeHtml(sender)}</div><div class="msg-body">${escapeHtml(content)}</div>`;

  if (steps.length) {
    html += `<div class="step-trace">` + steps
      .map((s) => `<div class="step-row"><span class="step-tool">${escapeHtml(s.tool)}</span><span>${escapeHtml(s.detail)}</span></div>`)
      .join("") + `</div>`;
  }

  if (artifacts.length) {
    html += `<div class="artifact-strip">`;
    artifacts.forEach((art, idx) => {
      if (art.type === "audio" || art.type === "video") {
        html += `<div class="artifact-card">
          <div><strong>${escapeHtml(art.title || "Audio Output")}</strong>${art.duration_sec ? ` <span class="mono-muted">${art.duration_sec}s</span>` : ""}</div>
          <button type="button" class="btn btn-primary btn-sm" data-play-art="${idx}">Play</button>
          <a class="btn btn-secondary btn-sm" href="${escapeHtml(art.audio_url)}" download>Download</a>
          ${art.srt_url ? `<a class="btn btn-ghost btn-sm" href="${escapeHtml(art.srt_url)}" target="_blank">SRT</a>` : ""}
        </div>`;
      } else if (art.type === "transcript") {
        html += `<div class="artifact-card">
          <div><strong>${escapeHtml(art.title)}</strong></div>
          <button type="button" class="btn btn-secondary btn-sm" data-dl-srt="${idx}">Download .SRT</button>
        </div>`;
      }
    });
    html += `</div>`;
  }

  wrap.innerHTML = html;

  wrap.querySelectorAll("[data-play-art]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const art = artifacts[Number(btn.dataset.playArt)];
      if (art?.audio_url) {
        player.playTrack({
          url: art.audio_url,
          title: art.title || "VOICE GUY Output",
          subtitle: sender,
          historyItemId: art.history_item_id || "",
        });
      }
    });
  });

  wrap.querySelectorAll("[data-dl-srt]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const art = artifacts[Number(btn.dataset.dlSrt)];
      if (art?.srt) downloadText("transcript.srt", art.srt);
    });
  });

  feed.appendChild(wrap);
  feed.scrollTop = feed.scrollHeight;
}

async function sendConsoleTurn(text, micFile = null) {
  const sendBtn = $("btn-console-send");
  const input = $("console-input");
  const agent = state.agents.find((a) => a.agent_id === state.activeAgentId);

  const previewUser = text || (micFile ? "[Voice command recorded...]" : state.consoleAttachment ? `[Attached: ${state.consoleAttachment.name}]` : "");
  if (!previewUser) return;

  appendChatBubble({ role: "user", sender: "You", content: previewUser });
  sendBtn.disabled = true;
  sendBtn.textContent = "Working...";

  try {
    const fd = new FormData();
    fd.append("message", text || "");
    fd.append("session_id", "default");
    fd.append("speak_reply", $("console-speak-reply").checked ? "true" : "false");
    if (micFile) fd.append("audio", micFile);
    if (state.consoleAttachment) fd.append("attachment", state.consoleAttachment);

    const res = await api.converseAgent(state.activeAgentId, fd);
    input.value = "";
    state.consoleAttachment = null;
    $("console-attachment-bar").hidden = true;
    $("console-file-input").value = "";

    appendChatBubble({
      role: "assistant",
      sender: res.agent_name || agent?.name || "VOICE GUY",
      content: res.reply,
      steps: res.steps || [],
      artifacts: res.artifacts || [],
    });

    if (res.audio_url) {
      const firstAudio = (res.artifacts || []).find((a) => a.audio_url === res.audio_url) || {};
      player.playTrack({
        url: res.audio_url,
        title: firstAudio.title || `${res.agent_name} Reply`,
        subtitle: "VOICE GUY",
        historyItemId: firstAudio.history_item_id || "",
      });
    }
    // Refresh voices if agent cloned a new voice
    if ((res.steps || []).some((s) => s.tool === "create_cloned_voice")) {
      loadVoices();
    }
  } catch (err) {
    toast(err.message, true);
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = "Run Agent";
  }
}

// ---------- VIEW 2: CONVERSATIONAL VOICE AGENTS ----------

function renderAgentsGrid() {
  const box = $("agents-list");
  box.innerHTML = state.agents
    .map(
      (a) => `
      <div class="item-card ${a.agent_id === state.activeAgentId ? "selected" : ""}">
        <div class="item-main">
          <div class="item-title">
            <span>${escapeHtml(a.name)}</span>
            <span class="badge">${escapeHtml(a.language || "en")}</span>
          </div>
          <div class="item-sub">${escapeHtml(a.role)} &middot; Voice: ${escapeHtml(a.voice_id)}</div>
        </div>
        <div class="form-actions">
          <button class="btn btn-primary btn-sm" data-talk-agent="${escapeHtml(a.agent_id)}">Talk</button>
          <button class="btn btn-secondary btn-sm" data-edit-agent="${escapeHtml(a.agent_id)}">Edit</button>
          ${a.agent_id !== "voice_guy_core" ? `<button class="btn btn-danger btn-sm" data-del-agent="${escapeHtml(a.agent_id)}">Delete</button>` : ""}
        </div>
      </div>`
    )
    .join("");

  box.querySelectorAll("[data-talk-agent]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.activeAgentId = btn.dataset.talkAgent;
      $("console-agent-select").value = state.activeAgentId;
      switchView("console");
      await loadConsoleMessages();
    });
  });

  box.querySelectorAll("[data-edit-agent]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const a = state.agents.find((x) => x.agent_id === btn.dataset.editAgent);
      if (!a) return;
      $("agent-edit-id").value = a.agent_id;
      $("agent-form-title").textContent = `Edit Agent: ${a.name}`;
      $("agent-name").value = a.name;
      $("agent-role").value = a.role || "";
      $("voice-guy-select").value = a.voice_id || "en-US-AvaMultilingualNeural";
      $("agent-language").value = a.language || "en";
      $("agent-speed").value = a.speed ?? 1.0;
      $("agent-speed-val").textContent = Number(a.speed ?? 1.0).toFixed(2);
      $("agent-pitch").value = a.pitch ?? 0.0;
      $("agent-pitch-val").textContent = Number(a.pitch ?? 0.0).toFixed(1);
      $("agent-first-msg").value = a.first_message || "";
      $("agent-system-prompt").value = a.system_prompt || "";
      $("agent-knowledge").value = a.knowledge || "";
    });
  });

  box.querySelectorAll("[data-del-agent]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await api.deleteAgent(btn.dataset.delAgent);
        toast("Voice agent deleted.");
        await loadAgents();
      } catch (err) {
        toast(err.message, true);
      }
    });
  });
}

function resetAgentForm() {
  $("agent-edit-id").value = "";
  $("agent-form-title").textContent = "Create Conversational Voice Agent";
  $("agent-editor-form").reset();
  $("agent-speed-val").textContent = "1.0";
  $("agent-pitch-val").textContent = "0";
}

// ---------- VIEW 3: SPEECH SYNTHESIS (TTS) ----------

async function runTTS() {
  const text = $("tts-text").value.trim();
  if (!text) {
    toast("Enter text to synthesize.", true);
    return;
  }
  const btn = $("btn-tts-generate");
  btn.disabled = true;
  btn.textContent = "Synthesizing...";
  try {
    const voiceId = $("tts-voice-select").value;
    const fmt = $("tts-format").value;
    const res = await api.synthesizeSpeech(voiceId, {
      text,
      output_format: fmt,
      engine: $("tts-engine-select").value,
      voice_settings: {
        speed: parseFloat($("tts-speed").value),
        pitch: parseFloat($("tts-pitch").value),
        stability: parseFloat($("tts-stability").value),
        similarity_boost: parseFloat($("tts-similarity").value),
        expression: $("tts-expression-select")?.value || "neutral",
      },
    });
    const voiceLabel = $("tts-voice-select").selectedOptions[0]?.textContent || voiceId;
    player.playTrack({
      url: res.historyItemId ? `/v1/history/${res.historyItemId}/audio` : res.url,
      title: text.slice(0, 52) + (text.length > 52 ? "..." : ""),
      subtitle: `${voiceLabel} · ${res.engine} · ${res.durationSec}s`,
      historyItemId: res.historyItemId,
      filename: `voice_guy_${res.historyItemId || "tts"}.${fmt}`,
    });
    toast(`Speech ready (${res.durationSec}s via ${res.engine})`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate Speech";
  }
}

// ---------- VIEW 4: VOICE LAB & CLONING ----------

function renderVoiceLibrary() {
  const cat = $("library-cat-filter").value;
  const q = $("library-search").value.trim().toLowerCase();
  const list = state.voices.filter((v) => {
    if (cat && v.category !== cat) return false;
    if (q && !`${v.name} ${v.voice_id} ${v.description} ${JSON.stringify(v.labels)}`.toLowerCase().includes(q)) return false;
    return true;
  });

  const container = $("voice-library-list");
  if (!list.length) {
    container.innerHTML = `<p class="muted-copy">No matching voices found.</p>`;
    return;
  }

  container.innerHTML = list
    .slice(0, 120)
    .map((v) => {
      const catBadge =
        v.category === "cloned"
          ? `<span class="badge badge-accent">Cloned</span>`
          : v.category === "offline"
          ? `<span class="badge badge-success">Offline</span>`
          : `<span class="badge">${escapeHtml(v.labels?.locale || v.labels?.accent || "Neural")}</span>`;
      const f0 = v.labels?.f0_hz ? ` · F0 ${v.labels.f0_hz} Hz` : "";
      return `
        <div class="item-card">
          <div class="item-main">
            <div class="item-title">
              <span>${escapeHtml(v.name)}</span>
              ${catBadge}
              ${v.labels?.gender ? `<span class="badge">${escapeHtml(v.labels.gender)}</span>` : ""}
            </div>
            <div class="item-sub">${escapeHtml(v.description || v.voice_id)}${escapeHtml(f0)}</div>
          </div>
          <div class="form-actions">
            <button class="btn btn-secondary btn-sm" data-preview-voice="${escapeHtml(v.voice_id)}" data-preview-name="${escapeHtml(v.name)}">Preview</button>
            <button class="btn btn-primary btn-sm" data-use-voice="${escapeHtml(v.voice_id)}">Use</button>
            ${v.category === "cloned" ? `<button class="btn btn-danger btn-sm" data-del-voice="${escapeHtml(v.voice_id)}">Delete</button>` : ""}
          </div>
        </div>`;
    })
    .join("");

  container.querySelectorAll("[data-preview-voice]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const vid = btn.dataset.previewVoice;
      player.playTrack({
        url: `/v1/voices/${encodeURIComponent(vid)}/preview?t=${Date.now()}`,
        title: `Preview: ${btn.dataset.previewName}`,
        subtitle: vid,
      });
    });
  });

  container.querySelectorAll("[data-use-voice]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const vid = btn.dataset.useVoice;
      $("tts-voice-search").value = "";
      populateVoiceSelects("");
      $("tts-voice-select").value = vid;
      switchView("tts");
      toast("Voice selected in Speech Synthesis.");
    });
  });

  container.querySelectorAll("[data-del-voice]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await api.deleteVoice(btn.dataset.delVoice);
        toast("Cloned voice removed.");
        await loadVoices();
      } catch (err) {
        toast(err.message, true);
      }
    });
  });
}

// ---------- VIEW 5: SOUND EFFECTS ----------

async function runSFX(e) {
  e.preventDefault();
  const prompt = $("sfx-prompt").value.trim();
  if (!prompt) return;
  const btn = $("btn-sfx-generate");
  btn.disabled = true;
  btn.textContent = "Synthesizing SFX...";
  try {
    const fmt = $("sfx-format").value;
    const res = await api.generateSFX({
      text: prompt,
      duration_seconds: parseFloat($("sfx-duration").value),
      prompt_influence: parseFloat($("sfx-influence").value),
      output_format: fmt,
    });
    const audioUrl = res.historyItemId ? `/v1/history/${res.historyItemId}/audio` : res.url;
    player.playTrack({
      url: audioUrl,
      title: `SFX: ${prompt.slice(0, 48)}`,
      subtitle: `${res.engine} · layers: ${res.layers.join(", ") || "stereo"} · ${res.durationSec}s`,
      historyItemId: res.historyItemId,
      filename: `sfx_${res.historyItemId || "clip"}.${fmt}`,
    });
    const box = $("sfx-result-box");
    box.hidden = false;
    box.innerHTML = `<span>Generated <strong>${res.durationSec}s</strong> stereo SFX (${escapeHtml(res.layers.join(", "))})</span>
      <a class="btn btn-secondary btn-sm" href="${audioUrl}" download="sfx.${fmt}">Download .${fmt.toUpperCase()}</a>`;
  } catch (err) {
    toast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate Sound Effect";
  }
}

// ---------- VIEW 6: SPEECH TO TEXT ----------

function renderSTTOutput() {
  const res = state.sttLastResult;
  if (!res) return;
  $("stt-meta").textContent = `Language: ${res.language_code} (${Math.round((res.language_probability || 1) * 100)}%) · Duration: ${res.duration_sec}s · Words: ${(res.words || []).length} · Engine: ${res.engine}`;
  if (state.sttTab === "text") $("stt-output").textContent = res.text || "(No speech detected)";
  else if (state.sttTab === "srt") $("stt-output").textContent = res.srt || "";
  else if (state.sttTab === "vtt") $("stt-output").textContent = res.vtt || "";
  else {
    $("stt-output").textContent = (res.segments || [])
      .map((s) => `[${s.start.toFixed(2)}s → ${s.end.toFixed(2)}s]  ${s.text}`)
      .join("\n");
  }
}

// ---------- VIEW 7: MULTI-SPEAKER STUDIO ----------

async function loadStudioProjects() {
  try {
    const data = await api.listStudioProjects();
    state.studioProjects = data.projects || [];
    const box = $("studio-projects-list");
    if (!state.studioProjects.length) {
      box.innerHTML = `<p class="muted-copy">No projects yet. Click "+ New" or ask Agent Console to build a podcast!</p>`;
      return;
    }
    box.innerHTML = state.studioProjects
      .map(
        (p) => `
        <div class="item-card ${state.activeProject?.project_id === p.project_id ? "selected" : ""}" data-open-proj="${escapeHtml(p.project_id)}" style="cursor:pointer;">
          <div class="item-main">
            <div class="item-title">${escapeHtml(p.name)}</div>
            <div class="item-sub">${p.block_count} lines</div>
          </div>
          <button class="btn btn-ghost btn-sm" data-del-proj="${escapeHtml(p.project_id)}">&times;</button>
        </div>`
      )
      .join("");

    box.querySelectorAll("[data-open-proj]").forEach((el) => {
      el.addEventListener("click", (e) => {
        if (e.target.dataset.delProj) return;
        openStudioProject(el.dataset.openProj);
      });
    });

    box.querySelectorAll("[data-del-proj]").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        await api.deleteStudioProject(btn.dataset.delProj);
        if (state.activeProject?.project_id === btn.dataset.delProj) {
          state.activeProject = null;
          $("studio-blocks-container").innerHTML = "";
        }
        loadStudioProjects();
      });
    });

    if (!state.activeProject && state.studioProjects.length) {
      openStudioProject(state.studioProjects[0].project_id);
    }
  } catch (err) {
    toast(err.message, true);
  }
}

async function openStudioProject(projectId) {
  const proj = await api.getStudioProject(projectId);
  state.activeProject = proj;
  $("studio-project-title").textContent = proj.name;
  $("studio-project-desc").textContent = proj.description || "Multi-speaker dialogue script";
  $("studio-bg-bar").hidden = false;
  $("studio-bg-status").textContent = proj.bg_music_path ? "Background bed attached" : "No background bed";
  $("studio-render-result").hidden = true;
  renderStudioBlocks();
  // Highlight sidebar selection
  document.querySelectorAll("[data-open-proj]").forEach((el) => {
    el.classList.toggle("selected", el.dataset.openProj === projectId);
  });
}

function renderStudioBlocks() {
  const container = $("studio-blocks-container");
  const blocks = state.activeProject?.blocks || [];
  if (!blocks.length) {
    container.innerHTML = `<p class="muted-copy">Click "+ Add Speaker Line" to start building your multi-speaker script.</p>`;
    return;
  }

  const voiceOpts = state.voices.slice(0, 140);
  container.innerHTML = blocks
    .map(
      (b, idx) => `
      <div class="block-card" data-block-idx="${idx}">
        <div class="block-top">
          <input type="text" class="input-text input-text-sm blk-speaker" value="${escapeHtml(b.speaker_name)}" placeholder="Speaker" />
          <select class="input-select input-select-sm blk-voice">
            ${voiceOpts.map((v) => `<option value="${escapeHtml(v.voice_id)}" ${v.voice_id === b.voice_id ? "selected" : ""}>${escapeHtml(v.name)}</option>`).join("")}
          </select>
          <input type="number" class="input-text input-text-sm blk-pause" value="${b.pause_ms ?? 350}" min="0" max="5000" step="50" title="Pause after line (ms)" />
          <input type="number" class="input-text input-text-sm blk-speed" value="${b.speed ?? 1.0}" min="0.5" max="2.0" step="0.05" title="Speed" />
          <button type="button" class="btn btn-danger btn-sm blk-remove">&times;</button>
        </div>
        <textarea class="input-textarea blk-text" rows="2" placeholder="Dialogue line...">${escapeHtml(b.text)}</textarea>
      </div>`
    )
    .join("");

  container.querySelectorAll(".blk-remove").forEach((btn, idx) => {
    btn.addEventListener("click", () => {
      syncStudioBlocksFromDOM();
      state.activeProject.blocks.splice(idx, 1);
      renderStudioBlocks();
    });
  });
}

function syncStudioBlocksFromDOM() {
  if (!state.activeProject) return [];
  const cards = [...document.querySelectorAll("#studio-blocks-container .block-card")];
  state.activeProject.blocks = cards.map((card, idx) => ({
    block_id: state.activeProject.blocks[idx]?.block_id || undefined,
    speaker_name: card.querySelector(".blk-speaker").value.trim() || "Narrator",
    voice_id: card.querySelector(".blk-voice").value,
    pause_ms: parseInt(card.querySelector(".blk-pause").value || "350", 10),
    speed: parseFloat(card.querySelector(".blk-speed").value || "1.0"),
    text: card.querySelector(".blk-text").value,
  }));
  return state.activeProject.blocks;
}

// ---------- VIEW 8: AUTO-DUBBING ----------

async function loadDubbingJobs() {
  try {
    const data = await api.listDubbing();
    const jobs = data.dubs || [];
    const box = $("dubbing-jobs-list");
    if (!jobs.length) {
      box.innerHTML = `<p class="muted-copy">No dubbing jobs yet. Upload an audio or video clip on the left.</p>`;
      return;
    }

    const hasActive = jobs.some((j) => j.status === "queued" || j.status === "processing");
    box.innerHTML = jobs
      .map((j) => {
        const pct = Math.round((j.progress || 0) * 100);
        const statusCls = j.status === "dubbed" ? "badge-success" : j.status === "failed" ? "badge-accent" : "";
        return `
          <div class="item-card" style="flex-direction:column; align-items:stretch;">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
              <div class="item-title">
                <span>${escapeHtml(j.name)}</span>
                <span class="badge">${escapeHtml(j.source_lang)} &rarr; ${escapeHtml(j.target_lang)}</span>
                <span class="badge ${statusCls}">${escapeHtml(j.status)}</span>
              </div>
              <div class="form-actions">
                ${
                  j.status === "dubbed"
                    ? `<button class="btn btn-primary btn-sm" data-play-dub="${escapeHtml(j.dubbing_id)}" data-dub-lang="${escapeHtml(j.target_lang)}" data-dub-name="${escapeHtml(j.name)}">Play</button>
                       <a class="btn btn-secondary btn-sm" href="/v1/dubbing/${escapeHtml(j.dubbing_id)}/audio/${escapeHtml(j.target_lang)}" download>Download</a>
                       <a class="btn btn-ghost btn-sm" href="/v1/dubbing/${escapeHtml(j.dubbing_id)}/srt" target="_blank">SRT</a>`
                    : ""
                }
              </div>
            </div>
            <div class="item-sub">${escapeHtml(j.error || j.stage || "")} (${pct}%)</div>
            ${j.status === "processing" || j.status === "queued" ? `<div class="progress-track"><div class="progress-fill" style="width:${pct}%"></div></div>` : ""}
          </div>`;
      })
      .join("");

    box.querySelectorAll("[data-play-dub]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.playDub;
        const lang = btn.dataset.dubLang;
        player.playTrack({
          url: `/v1/dubbing/${encodeURIComponent(id)}/audio/${encodeURIComponent(lang)}`,
          title: `Dubbed (${lang}): ${btn.dataset.dubName}`,
          subtitle: "Auto-Dubbing",
        });
      });
    });

    clearTimeout(state.dubPollTimer);
    if (hasActive && state.view === "dubbing") {
      state.dubPollTimer = setTimeout(loadDubbingJobs, 2200);
    }
  } catch (err) {
    console.error(err);
  }
}

// ---------- VIEW 9: HISTORY ----------

async function loadHistory() {
  try {
    const type = $("history-type-filter").value;
    const data = await api.listHistory(type);
    const items = data.history || [];
    const box = $("history-list");
    if (!items.length) {
      box.innerHTML = `<p class="muted-copy">No generations recorded yet.</p>`;
      return;
    }

    box.innerHTML = items
      .map(
        (it) => `
        <div class="item-card">
          <div class="item-main">
            <div class="item-title">
              <span>${escapeHtml(it.title)}</span>
              <span class="badge">${escapeHtml(it.item_type)}</span>
              <span class="mono-muted">${it.duration_sec}s</span>
            </div>
            <div class="item-sub">${escapeHtml(it.voice_name)} · ${escapeHtml(it.engine)}</div>
          </div>
          <div class="form-actions">
            ${it.audio_url ? `<button class="btn btn-primary btn-sm" data-play-hist="${escapeHtml(it.history_item_id)}">Play</button>` : ""}
            ${it.audio_url ? `<a class="btn btn-secondary btn-sm" href="${escapeHtml(it.audio_url)}" download>Download</a>` : ""}
            <button class="btn btn-danger btn-sm" data-del-hist="${escapeHtml(it.history_item_id)}">Delete</button>
          </div>
        </div>`
      )
      .join("");

    box.querySelectorAll("[data-play-hist]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const it = items.find((x) => x.history_item_id === btn.dataset.playHist);
        if (!it) return;
        player.playTrack({
          url: it.audio_url,
          title: it.title,
          subtitle: `${it.voice_name} · ${it.engine}`,
          historyItemId: it.history_item_id,
          filename: `${it.history_item_id}.${it.output_format || "mp3"}`,
        });
      });
    });

    box.querySelectorAll("[data-del-hist]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await api.deleteHistory(btn.dataset.delHist);
        loadHistory();
      });
    });
  } catch (err) {
    toast(err.message, true);
  }
}

// ---------- VIEW 10: API & DIAGNOSTICS ----------

function renderApiSnippets() {
  const origin = window.location.origin;
  $("snippet-agent").textContent = `curl -X POST "${origin}/v1/agents/voice_guy_core/chat" \\
  -H "Content-Type: application/json" \\
  -d '{"message": "Narrate a trailer about Mars with thunder sound effects"}'`;

  $("snippet-tts").textContent = `# Drop-in ElevenLabs-compatible endpoint (works with official ElevenLabs voice IDs too!)
curl -X POST "${origin}/v1/text-to-speech/pNInz6obpgDQGcFmaJgB" \\
  -H "Content-Type: application/json" \\
  -d '{"text": "Hello from VOICE GUY — 100% free and open source.", "voice_settings": {"speed": 1.0}}' \\
  --output speech.mp3`;

  $("snippet-sfx").textContent = `curl -X POST "${origin}/v1/sound-generation" \\
  -H "Content-Type: application/json" \\
  -d '{"text": "heavy rain and distant thunder", "duration_seconds": 5}' \\
  --output storm.mp3`;
}

function renderDiagnostics() {
  const s = state.systemStatus;
  if (!s) return;
  const rows = [
    ["Hardware Device", `${s.hardware.device.toUpperCase()} (${s.hardware.device_name})`],
    ["CPU Cores & OS", `${s.hardware.cpu_count} cores · ${s.hardware.platform}`],
    ["FFmpeg / FFprobe", s.hardware.ffmpeg ? "Installed & Active" : "Missing"],
    ["TTS — Edge-TTS", "Active (300+ multilingual voices, zero API key)"],
    ["TTS — Kokoro-82M Offline", s.engines.tts_kokoro.available ? (s.engines.tts_kokoro.weights_downloaded ? "Ready Offline" : "Installed (weights auto-download on use)") : "Not installed"],
    ["Instant Voice Cloning", `Active: ${s.engines.voice_cloning.active}`],
    ["Speech-to-Text (Scribe)", `Faster-Whisper (${s.hardware.whisper_compute_type})`],
    ["Sound Effects", s.engines.sfx.neural_audioldm2 ? "Procedural DSP + Neural AudioLDM2" : "Procedural 44.1kHz Stereo DSP"],
    ["Agent Brain", s.agent_brain.ollama_connected ? `Built-in Planner + Ollama (${s.agent_brain.ollama_model})` : "Built-in Autonomous Planner"],
    ["Data Directory", s.data_dir],
  ];
  $("system-diag-grid").innerHTML = rows
    .map(
      ([k, v]) => `
      <div class="item-card">
        <span style="font-weight:600; font-size:13px;">${escapeHtml(k)}</span>
        <span class="mono-muted">${escapeHtml(v)}</span>
      </div>`
    )
    .join("");
}

// ---------- Event Wiring ----------

function wireDropzone(zoneId, inputId, browseBtnId, onFiles) {
  const zone = $(zoneId);
  const input = $(inputId);
  const browseBtn = $(browseBtnId);
  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    input.click();
  });
  zone.addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    if (input.files?.length) onFiles(input.files);
  });
  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("dragover");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("dragover");
    if (e.dataTransfer?.files?.length) {
      input.files = e.dataTransfer.files;
      onFiles(e.dataTransfer.files);
    }
  });
}

function bindEvents() {
  // Navigation
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.addEventListener("click", () => switchView(b.dataset.view));
  });
  $("btn-open-sidebar").addEventListener("click", () => $("sidebar").classList.add("open"));
  $("btn-close-sidebar").addEventListener("click", () => $("sidebar").classList.remove("open"));
  $("btn-refresh-all").addEventListener("click", () => {
    loadSystemStatus();
    loadVoices();
    loadAgents();
    toast("Refreshed VOICE GUY state.");
  });

  // Console
  $("console-agent-select").addEventListener("change", async (e) => {
    state.activeAgentId = e.target.value;
    await loadConsoleMessages();
  });
  $("btn-clear-console").addEventListener("click", async () => {
    await api.clearAgentMessages(state.activeAgentId);
    await loadConsoleMessages();
  });
  $("console-chips").querySelectorAll(".chip").forEach((c) => {
    c.addEventListener("click", () => {
      $("console-input").value = c.dataset.prompt;
      sendConsoleTurn(c.dataset.prompt);
    });
  });
  $("console-file-input").addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (f) {
      state.consoleAttachment = f;
      $("console-attachment-name").textContent = `Attached: ${f.name}`;
      $("console-attachment-bar").hidden = false;
    }
  });
  $("btn-remove-attachment").addEventListener("click", () => {
    state.consoleAttachment = null;
    $("console-attachment-bar").hidden = true;
    $("console-file-input").value = "";
  });
  $("console-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendConsoleTurn($("console-input").value.trim());
  });
  $("btn-console-mic").addEventListener("click", async () => {
    const btn = $("btn-console-mic");
    if (!consoleMic.isRecording) {
      try {
        await consoleMic.start();
        btn.classList.add("recording");
        toast("Listening... click mic again to send voice command.");
      } catch (err) {
        toast(err.message, true);
      }
    } else {
      const file = await consoleMic.stop();
      btn.classList.remove("recording");
      if (file) await sendConsoleTurn($("console-input").value.trim(), file);
    }
  });

  // Voice Agents Editor
  $("btn-new-agent").addEventListener("click", resetAgentForm);
  $("btn-reset-agent-form").addEventListener("click", resetAgentForm);
  $("agent-speed").addEventListener("input", (e) => ($("agent-speed-val").textContent = Number(e.target.value).toFixed(2)));
  $("agent-pitch").addEventListener("input", (e) => ($("agent-pitch-val").textContent = Number(e.target.value).toFixed(1)));
  $("agent-editor-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      name: $("agent-name").value.trim(),
      role: $("agent-role").value.trim() || "Custom Voice Agent",
      voice_id: $("voice-guy-select").value,
      language: $("agent-language").value.trim() || "en",
      speed: parseFloat($("agent-speed").value),
      pitch: parseFloat($("agent-pitch").value),
      first_message: $("agent-first-msg").value.trim(),
      system_prompt: $("agent-system-prompt").value.trim(),
      knowledge: $("agent-knowledge").value.trim(),
    };
    const editId = $("agent-edit-id").value;
    try {
      if (editId) {
        await api.updateAgent(editId, payload);
        toast("Voice agent updated.");
      } else {
        await api.createAgent(payload);
        toast("New voice agent created!");
      }
      resetAgentForm();
      await loadAgents();
    } catch (err) {
      toast(err.message, true);
    }
  });

  // TTS
  $("tts-text").addEventListener("input", (e) => {
    $("tts-char-count").textContent = `${e.target.value.length} chars`;
  });
  $("btn-tts-sample").addEventListener("click", () => {
    const sample = "Welcome to VOICE GUY — your autonomous, open-source AI voice studio. Generate lifelike speech, clone any voice instantly, craft stereo sound effects, and dub videos across languages completely free.";
    $("tts-text").value = sample;
    $("tts-char-count").textContent = `${sample.length} chars`;
  });
  $("tts-voice-search").addEventListener("input", (e) => populateVoiceSelects(e.target.value));
  $("tts-speed").addEventListener("input", (e) => ($("tts-speed-val").textContent = Number(e.target.value).toFixed(2)));
  $("tts-pitch").addEventListener("input", (e) => ($("tts-pitch-val").textContent = Number(e.target.value).toFixed(1)));
  $("tts-stability").addEventListener("input", (e) => ($("tts-stability-val").textContent = Number(e.target.value).toFixed(2)));
  $("tts-similarity").addEventListener("input", (e) => ($("tts-sim-val").textContent = Number(e.target.value).toFixed(2)));
  $("btn-tts-generate").addEventListener("click", runTTS);
  $("btn-tts-preview-voice").addEventListener("click", () => {
    const vid = $("tts-voice-select").value;
    const label = $("tts-voice-select").selectedOptions[0]?.textContent || vid;
    player.playTrack({
      url: `/v1/voices/${encodeURIComponent(vid)}/preview?t=${Date.now()}`,
      title: `Voice Preview: ${label}`,
      subtitle: vid,
    });
  });

  // Cloning & Voice Library
  wireDropzone("clone-dropzone", "clone-files", "btn-clone-browse", (files) => {
    $("clone-files-label").textContent = `${files.length} file(s): ${[...files].map((f) => f.name).join(", ")}`;
  });
  $("btn-clone-record").addEventListener("click", async () => {
    const btn = $("btn-clone-record");
    if (!cloneMic.isRecording) {
      try {
        await cloneMic.start();
        btn.textContent = "Stop Recording";
        $("clone-record-status").textContent = "Recording sample...";
      } catch (err) {
        toast(err.message, true);
      }
    } else {
      const file = await cloneMic.stop();
      btn.textContent = "Record Sample with Mic";
      if (file) {
        state.cloneRecordedFile = file;
        $("clone-record-status").textContent = `Captured: ${file.name}`;
      }
    }
  });
  $("clone-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const files = [...($("clone-files").files || [])];
    if (state.cloneRecordedFile) files.push(state.cloneRecordedFile);
    if (!files.length) {
      toast("Upload or record at least one audio sample.", true);
      return;
    }
    const btn = $("btn-clone-submit");
    btn.disabled = true;
    btn.textContent = "Cloning Voice...";
    try {
      const fd = new FormData();
      fd.append("name", $("clone-name").value.trim());
      fd.append("description", $("clone-desc").value.trim());
      files.forEach((f) => fd.append("files", f));
      const res = await api.cloneVoice(fd);
      const prof = res.voice?.profile || {};
      toast(`Cloned '${res.voice?.name}' (${prof.gender_estimate || "Custom"}, F0 ${prof.median_f0_hz || "?"} Hz)`);
      $("clone-form").reset();
      state.cloneRecordedFile = null;
      $("clone-files-label").textContent = "WAV, MP3, M4A, OGG supported";
      $("clone-record-status").textContent = "";
      await loadVoices();
    } catch (err) {
      toast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Clone Voice Instantly";
    }
  });
  $("library-cat-filter").addEventListener("change", renderVoiceLibrary);
  $("library-search").addEventListener("input", renderVoiceLibrary);

  // SFX
  $("sfx-duration").addEventListener("input", (e) => ($("sfx-dur-val").textContent = Number(e.target.value).toFixed(1)));
  $("sfx-influence").addEventListener("input", (e) => ($("sfx-inf-val").textContent = Number(e.target.value).toFixed(2)));
  $("sfx-chips").querySelectorAll(".chip").forEach((c) => {
    c.addEventListener("click", () => ($("sfx-prompt").value = c.dataset.sfx));
  });
  $("sfx-form").addEventListener("submit", runSFX);

  // Inline acting tags quick insert
  $("tts-tag-chips")?.querySelectorAll(".chip").forEach((c) => {
    c.addEventListener("click", () => {
      const ta = $("tts-text");
      ta.value = `${ta.value}${ta.value && !ta.value.endsWith(" ") ? " " : ""}${c.dataset.tag}`;
      $("tts-char-count").textContent = `${ta.value.length} chars`;
      ta.focus();
    });
  });

  // Voice Isolator & Speech-to-Speech
  wireDropzone("iso-dropzone", "iso-file", "btn-iso-browse", (files) => {
    $("iso-file-label").textContent = files[0].name;
  });
  $("iso-strength")?.addEventListener("input", (e) => ($("iso-strength-val").textContent = Number(e.target.value).toFixed(2)));
  $("iso-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = $("iso-file").files?.[0];
    if (!f) return toast("Select a noisy audio or video file first.", true);
    const btn = $("btn-iso-run");
    btn.disabled = true;
    btn.textContent = "Isolating Vocals...";
    try {
      const fd = new FormData();
      fd.append("audio", f);
      fd.append("strength", $("iso-strength").value);
      const res = await api.isolateVoice(fd);
      const audioUrl = res.historyItemId ? `/v1/history/${res.historyItemId}/audio` : res.url;
      player.playTrack({ url: audioUrl, title: `Isolated: ${f.name}`, subtitle: `${res.engine} · ${res.durationSec}s`, historyItemId: res.historyItemId });
      const box = $("iso-result-box");
      box.hidden = false;
      box.innerHTML = `<span>Clean vocals isolated (<strong>${res.durationSec}s</strong> via ${escapeHtml(res.engine)})</span>
        <a class="btn btn-secondary btn-sm" href="${audioUrl}" download="isolated.mp3">Download MP3</a>`;
    } catch (err) {
      toast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Isolate Clean Vocals";
    }
  });

  wireDropzone("s2s-dropzone", "s2s-file", "btn-s2s-browse", (files) => {
    $("s2s-file-label").textContent = files[0].name;
  });
  $("s2s-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = $("s2s-file").files?.[0];
    if (!f) return toast("Select a speech recording first.", true);
    const btn = $("btn-s2s-run");
    btn.disabled = true;
    btn.textContent = "Converting Voice...";
    try {
      const fd = new FormData();
      fd.append("audio", f);
      fd.append("expression", $("s2s-expression").value);
      const vid = $("s2s-voice-select").value;
      const res = await api.speechToSpeech(vid, fd);
      const audioUrl = res.historyItemId ? `/v1/history/${res.historyItemId}/audio` : res.url;
      player.playTrack({ url: audioUrl, title: `Voice Changed: ${f.name}`, subtitle: `${res.engine} · ${res.durationSec}s`, historyItemId: res.historyItemId });
      const box = $("s2s-result-box");
      box.hidden = false;
      box.innerHTML = `<span>Converted voice (<strong>${res.durationSec}s</strong>)</span>
        <a class="btn btn-secondary btn-sm" href="${audioUrl}" download="voice_changed.mp3">Download MP3</a>`;
    } catch (err) {
      toast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Convert Voice";
    }
  });

  // STT
  wireDropzone("stt-dropzone", "stt-file", "btn-stt-browse", (files) => {
    $("stt-file-label").textContent = files[0].name;
  });
  $("btn-stt-record").addEventListener("click", async () => {
    const btn = $("btn-stt-record");
    if (!sttMic.isRecording) {
      try {
        await sttMic.start();
        btn.textContent = "Stop Recording";
        $("stt-record-status").textContent = "Recording...";
      } catch (err) {
        toast(err.message, true);
      }
    } else {
      const file = await sttMic.stop();
      btn.textContent = "Record with Mic";
      if (file) {
        state.sttRecordedFile = file;
        $("stt-record-status").textContent = `Captured: ${file.name}`;
      }
    }
  });
  $("stt-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = $("stt-file").files?.[0] || state.sttRecordedFile;
    if (!file) {
      toast("Select or record an audio/video file first.", true);
      return;
    }
    const btn = $("btn-stt-run");
    btn.disabled = true;
    btn.textContent = "Transcribing...";
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("model_id", $("stt-model").value);
      fd.append("diarize", $("stt-diarize")?.checked ? "true" : "false");
      const lang = $("stt-lang").value.trim();
      if (lang) fd.append("language_code", lang);
      state.sttLastResult = await api.transcribe(fd);
      renderSTTOutput();
      toast("Transcription complete!");
    } catch (err) {
      toast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Transcribe Media";
    }
  });
  $("stt-output-tabs").querySelectorAll(".tab-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.sttTab = pill.dataset.sttTab;
      $("stt-output-tabs").querySelectorAll(".tab-pill").forEach((p) => p.classList.toggle("active", p === pill));
      renderSTTOutput();
    });
  });
  $("btn-stt-copy").addEventListener("click", () => {
    navigator.clipboard?.writeText($("stt-output").textContent || "");
    toast("Copied transcript to clipboard.");
  });
  $("btn-stt-download-srt").addEventListener("click", () => {
    if (state.sttLastResult?.srt) downloadText("transcript.srt", state.sttLastResult.srt);
  });
  $("btn-stt-download-vtt").addEventListener("click", () => {
    if (state.sttLastResult?.vtt) downloadText("transcript.vtt", state.sttLastResult.vtt);
  });

  // Studio
  $("btn-create-project").addEventListener("click", async () => {
    const name = window.prompt("New Studio Project name:", "Episode 1 — AI Voices");
    if (!name?.trim()) return;
    const proj = await api.createStudioProject({ name: name.trim(), description: "Multi-speaker script" });
    await api.saveStudioBlocks(proj.project_id, [
      { speaker_name: "Host (Aria)", voice_id: "en-US-AvaMultilingualNeural", text: "Welcome to VOICE GUY Studio! Let's record a multi-speaker episode.", pause_ms: 400, speed: 1.0 },
      { speaker_name: "Co-Host (Andrew)", voice_id: "en-US-AndrewMultilingualNeural", text: "Sounds great — each speaker has their own voice, speed, and pause timing.", pause_ms: 350, speed: 1.0 },
    ]);
    await loadStudioProjects();
    await openStudioProject(proj.project_id);
  });
  $("btn-studio-add-block").addEventListener("click", () => {
    if (!state.activeProject) {
      toast("Create or select a project first.", true);
      return;
    }
    syncStudioBlocksFromDOM();
    state.activeProject.blocks.push({
      speaker_name: "Speaker",
      voice_id: state.voices[0]?.voice_id || "en-US-AndrewMultilingualNeural",
      text: "",
      pause_ms: 350,
      speed: 1.0,
    });
    renderStudioBlocks();
  });
  $("btn-studio-save").addEventListener("click", async () => {
    if (!state.activeProject) return;
    const blocks = syncStudioBlocksFromDOM();
    state.activeProject = await api.saveStudioBlocks(state.activeProject.project_id, blocks);
    toast("Studio script saved.");
    loadStudioProjects();
  });
  $("btn-studio-upload-bg").addEventListener("click", async () => {
    if (!state.activeProject) return;
    const f = $("studio-bg-file").files?.[0];
    if (!f) return toast("Choose an audio file first.", true);
    const fd = new FormData();
    fd.append("file", f);
    await api.uploadStudioBackground(state.activeProject.project_id, fd);
    $("studio-bg-status").textContent = `Attached: ${f.name}`;
    toast("Background music bed attached.");
  });
  $("btn-studio-render").addEventListener("click", async () => {
    if (!state.activeProject) return toast("Create or select a project first.", true);
    const btn = $("btn-studio-render");
    btn.disabled = true;
    btn.textContent = "Rendering...";
    try {
      const blocks = syncStudioBlocksFromDOM();
      await api.saveStudioBlocks(state.activeProject.project_id, blocks);
      const res = await api.renderStudioProject(state.activeProject.project_id);
      player.playTrack({
        url: res.audio_url,
        title: `Studio: ${state.activeProject.name}`,
        subtitle: `${res.block_count} lines · ${res.duration_sec}s mastered`,
        historyItemId: res.history_item_id,
        filename: `${state.activeProject.name.replace(/\W+/g, "_")}.mp3`,
      });
      const box = $("studio-render-result");
      box.hidden = false;
      box.innerHTML = `<span>Mastered <strong>${res.duration_sec}s</strong> across ${res.block_count} speaker lines.</span>
        <div class="form-actions">
          <a class="btn btn-secondary btn-sm" href="${res.audio_url}" download>Download MP3</a>
          <a class="btn btn-secondary btn-sm" href="${res.srt_url}" target="_blank">Download SRT</a>
        </div>`;
      toast("Studio project rendered & mastered!");
    } catch (err) {
      toast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Render & Master";
    }
  });

  // Dubbing
  wireDropzone("dub-dropzone", "dub-file", "btn-dub-browse", (files) => {
    $("dub-file-label").textContent = files[0].name;
  });
  $("dub-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = $("dub-file").files?.[0];
    if (!file) return toast("Choose an audio or video file to dub.", true);
    const btn = $("btn-dub-start");
    btn.disabled = true;
    btn.textContent = "Starting...";
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("source_lang", $("dub-source-lang").value);
      fd.append("target_lang", $("dub-target-lang").value);
      fd.append("voice_id", $("dub-voice-select").value);
      fd.append("clone_voice", $("dub-clone-voice").checked ? "true" : "false");
      await api.createDubbing(fd);
      toast("Auto-Dubbing job started!");
      loadDubbingJobs();
    } catch (err) {
      toast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Start Auto-Dubbing";
    }
  });
  $("btn-refresh-dubs").addEventListener("click", loadDubbingJobs);

  // History
  $("history-type-filter").addEventListener("change", loadHistory);
  $("btn-refresh-history").addEventListener("click", loadHistory);
}

// ---------- Init ----------

async function init() {
  bindEvents();
  await Promise.all([loadSystemStatus(), loadVoices(), loadAgents()]);
  renderApiSnippets();
}

init();
