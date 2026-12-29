// Clean API client for VOICE GUY

async function handleResponse(resp) {
  if (!resp.ok) {
    let msg = `Request failed (${resp.status})`;
    try {
      const data = await resp.json();
      msg = data.detail || data.message || msg;
    } catch {
      const txt = await resp.text();
      if (txt) msg = txt;
    }
    throw new Error(msg);
  }
  return resp;
}

export const api = {
  async getSystemStatus() {
    const r = await handleResponse(await fetch("/v1/system/status"));
    return r.json();
  },

  async listVoices(params = {}) {
    const q = new URLSearchParams(params).toString();
    const r = await handleResponse(await fetch(`/v1/voices${q ? `?${q}` : ""}`));
    return r.json();
  },

  async cloneVoice(formData) {
    const r = await handleResponse(await fetch("/v1/voices/add", { method: "POST", body: formData }));
    return r.json();
  },

  async deleteVoice(voiceId) {
    const r = await handleResponse(await fetch(`/v1/voices/${encodeURIComponent(voiceId)}`, { method: "DELETE" }));
    return r.json();
  },

  async synthesizeSpeech(voiceId, payload) {
    const r = await handleResponse(
      await fetch(`/v1/text-to-speech/${encodeURIComponent(voiceId)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
    );
    const blob = await r.blob();
    return {
      blob,
      url: URL.createObjectURL(blob),
      historyItemId: r.headers.get("X-History-Item-Id") || "",
      engine: r.headers.get("X-Engine") || "",
      durationSec: parseFloat(r.headers.get("X-Duration-Sec") || "0"),
    };
  },

  async generateSFX(payload) {
    const r = await handleResponse(
      await fetch("/v1/sound-generation", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
    );
    const blob = await r.blob();
    return {
      blob,
      url: URL.createObjectURL(blob),
      historyItemId: r.headers.get("X-History-Item-Id") || "",
      engine: r.headers.get("X-Engine") || "",
      durationSec: parseFloat(r.headers.get("X-Duration-Sec") || "0"),
      layers: (r.headers.get("X-SFX-Layers") || "").split(",").filter(Boolean),
    };
  },

  async transcribe(formData) {
    const r = await handleResponse(await fetch("/v1/speech-to-text", { method: "POST", body: formData }));
    return r.json();
  },

  async isolateVoice(formData) {
    const r = await handleResponse(await fetch("/v1/audio-isolation", { method: "POST", body: formData }));
    const blob = await r.blob();
    return {
      blob,
      url: URL.createObjectURL(blob),
      historyItemId: r.headers.get("X-History-Item-Id") || "",
      engine: r.headers.get("X-Engine") || "",
      durationSec: parseFloat(r.headers.get("X-Duration-Sec") || "0"),
    };
  },

  async speechToSpeech(voiceId, formData) {
    const r = await handleResponse(
      await fetch(`/v1/speech-to-speech/${encodeURIComponent(voiceId)}`, { method: "POST", body: formData })
    );
    const blob = await r.blob();
    return {
      blob,
      url: URL.createObjectURL(blob),
      historyItemId: r.headers.get("X-History-Item-Id") || "",
      engine: r.headers.get("X-Engine") || "",
      durationSec: parseFloat(r.headers.get("X-Duration-Sec") || "0"),
    };
  },

  // Voice Agents
  async listAgents() {
    const r = await handleResponse(await fetch("/v1/agents"));
    return r.json();
  },

  async createAgent(payload) {
    const r = await handleResponse(
      await fetch("/v1/agents", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
    );
    return r.json();
  },

  async updateAgent(agentId, payload) {
    const r = await handleResponse(
      await fetch(`/v1/agents/${encodeURIComponent(agentId)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
    );
    return r.json();
  },

  async deleteAgent(agentId) {
    const r = await handleResponse(await fetch(`/v1/agents/${encodeURIComponent(agentId)}`, { method: "DELETE" }));
    return r.json();
  },

  async getAgentMessages(agentId, sessionId = "default") {
    const r = await handleResponse(
      await fetch(`/v1/agents/${encodeURIComponent(agentId)}/messages?session_id=${encodeURIComponent(sessionId)}`)
    );
    return r.json();
  },

  async clearAgentMessages(agentId, sessionId = "default") {
    const r = await handleResponse(
      await fetch(`/v1/agents/${encodeURIComponent(agentId)}/messages?session_id=${encodeURIComponent(sessionId)}`, {
        method: "DELETE",
      })
    );
    return r.json();
  },

  async converseAgent(agentId, formData) {
    const r = await handleResponse(
      await fetch(`/v1/agents/${encodeURIComponent(agentId)}/converse`, { method: "POST", body: formData })
    );
    return r.json();
  },

  // Multi-Speaker Studio
  async listStudioProjects() {
    const r = await handleResponse(await fetch("/v1/studio/projects"));
    return r.json();
  },

  async createStudioProject(payload) {
    const r = await handleResponse(
      await fetch("/v1/studio/projects", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
    );
    return r.json();
  },

  async getStudioProject(projectId) {
    const r = await handleResponse(await fetch(`/v1/studio/projects/${encodeURIComponent(projectId)}`));
    return r.json();
  },

  async deleteStudioProject(projectId) {
    const r = await handleResponse(await fetch(`/v1/studio/projects/${encodeURIComponent(projectId)}`, { method: "DELETE" }));
    return r.json();
  },

  async saveStudioBlocks(projectId, blocks) {
    const r = await handleResponse(
      await fetch(`/v1/studio/projects/${encodeURIComponent(projectId)}/blocks`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ blocks }),
      })
    );
    return r.json();
  },

  async uploadStudioBackground(projectId, formData) {
    const r = await handleResponse(
      await fetch(`/v1/studio/projects/${encodeURIComponent(projectId)}/background`, {
        method: "POST",
        body: formData,
      })
    );
    return r.json();
  },

  async renderStudioProject(projectId, payload = { output_format: "mp3", master_loudness: true }) {
    const r = await handleResponse(
      await fetch(`/v1/studio/projects/${encodeURIComponent(projectId)}/render`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
    );
    return r.json();
  },

  // Dubbing
  async createDubbing(formData) {
    const r = await handleResponse(await fetch("/v1/dubbing", { method: "POST", body: formData }));
    return r.json();
  },

  async listDubbing() {
    const r = await handleResponse(await fetch("/v1/dubbing"));
    return r.json();
  },

  // History & Waveforms
  async listHistory(itemType = "") {
    const q = itemType ? `?item_type=${encodeURIComponent(itemType)}` : "";
    const r = await handleResponse(await fetch(`/v1/history${q}`));
    return r.json();
  },

  async getWaveform(historyItemId) {
    const r = await handleResponse(await fetch(`/v1/history/${encodeURIComponent(historyItemId)}/waveform?bars=76`));
    return r.json();
  },

  async deleteHistory(historyItemId) {
    const r = await handleResponse(await fetch(`/v1/history/${encodeURIComponent(historyItemId)}`, { method: "DELETE" }));
    return r.json();
  },
};
