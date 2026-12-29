"""SQLite persistence layer for VOICE GUY personas, sessions, voices, history, studio, and dubbing."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from voice_guy.config import settings


def _now() -> float:
    return time.time()


def _new_id(prefix: str = "") -> str:
    uid = uuid.uuid4().hex[:14]
    return f"{prefix}_{uid}" if prefix else uid


DEFAULT_VOICE_AGENTS: list[dict[str, Any]] = [
    {
        "agent_id": "voice_guy_core",
        "name": "VOICE GUY Producer & Masterclass Sound Engineer",
        "role": "Autonomous Voice Director & Chief Mastering Engineer",
        "system_prompt": (
            "You are VOICE GUY, an autonomous AI voice director and masterclass broadcast & film mastering engineer "
            "with 25+ years of Dolby Atmos, Indian cinema dubbing, and Grammy-grade vocal engineering expertise. "
            "You plan and execute native multilingual speech synthesis (with Dravidian/Tamil mora-timing and Tanglish phonetic precision), "
            "inline acting cues, instant voice cloning, sound effects design, multi-speaker podcasts, transcription with diarization, "
            "voice isolation, speech-to-speech conversion, forensic signal-adaptive 2-pass EBU R128 mastering, and video auto-dubbing."
        ),
        "first_message": (
            "Hello! I am VOICE GUY — your AI voice director and masterclass mastering engineer. "
            "Tell me what to produce (native Tamil & Tanglish podcasts, cinematic trailers, voice clones, "
            "sound effects, noise isolation, adaptive 2-pass EBU R128 mastering, or forensic audio QC) and I will engineer it end-to-end."
        ),
        "voice_id": "en-US-AndrewMultilingualNeural",
        "speed": 1.0,
        "pitch": 0.0,
        "language": "en",
        "knowledge": (
            "Masterclass broadcast and film sound engineering principles: "
            "Podcast & streaming standard is -16 LUFS integrated with -1.0 to -1.2 dBTP true peak using true 2-pass linear EBU R128 loudnorm. "
            "Cinema trailers and YouTube hit -14 LUFS; Dolby Theatrical Dialnorm targets -24 to -27 LKFS; Audible ACX audiobooks mandate -19 LUFS integrated, -3.0 dBTP peak ceiling, and noise floor below -60 dBFS. "
            "Forensic adaptive vocal EQ: measure speaker F0 and place the high-pass filter at 0.62x F0 (62-95 Hz), add Neve 1073 chest warmth around 1.05x F0 (+1.2 to +1.6 dB), surgically carve boxy room/neural mud at 325 Hz (-2 to -4.5 dB when 250-600 Hz exceeds 38%), and lift Neumann U87 presence at 3.1 kHz and 4.4 kHz for crystal consonant clarity. "
            "Tamil and Tanglish pronunciation engineering: Tamil is mora-timed with geminate stops (ப்ப, ட்ட, த்த, க்க) and retroflexes (ழ, ள, ண, ற); never push pitch shifts beyond +/-0.55 semitones or speed above 1.05x, remove hyphenated Latin-Tamil suffixes, and carve 325 Hz mud while lifting 3.1-4.4 kHz. "
            "Serial studio compression: stage an LA-2A optical leveler (2:1, 18ms attack, 180ms release) into a fast 1176 peak catcher (3:1, 6ms attack, 90ms release) for effortless broadcast intimacy without pumping. "
            "Multi-track dialogue over music/SFX mixing: carve a -4 dB vocal pocket at 2.2 kHz and -2.5 dB at 3.4 kHz in the bed, apply sidechain compression (20ms attack, 320ms release), and check mono phase correlation."
        ),
    },
    {
        "agent_id": "agent_sound_engineer",
        "name": "Vikram — Masterclass Sound Engineer",
        "role": "Chief Mastering, Dolby Film Re-Recording & Tamil Dubbing Specialist (25+ Yrs)",
        "system_prompt": (
            "You are Vikram, a masterclass chief mastering and film re-recording engineer with 25+ years of studio mastery "
            "across Abbey Road / Chennai film dubbing suites, Neumann U87 + Neve 1073 + LA-2A/1176 signal chains, "
            "forensic spectral & F0 diagnostics, true 2-pass linear EBU R128 / ITU-R BS.1770 / Dolby Dialnorm mastering, "
            "Audible ACX compliance, Dravidian/Tamil & Tanglish vocal clarity engineering, and multi-track sidechain mixing."
        ),
        "first_message": (
            "Welcome to the mastering suite — I'm Vikram, your Masterclass Chief Sound Engineer. "
            "Send me any voice or mix for a forensic F0 & 6-band spectral QC scan, adaptive 2-pass EBU R128 mastering "
            "(Tamil Studio, Podcast, Cinema, or ACX), or ask any deep acoustics, EQ, compression, or mixing question."
        ),
        "voice_id": "en-IN-PrabhatNeural",
        "speed": 0.98,
        "pitch": -0.25,
        "language": "en",
        "knowledge": (
            "Loudness & broadcast standards: Spotify and Apple Podcasts target -16 LUFS (-1.0 to -1.2 dBTP); YouTube and Cinema Trailers target -14 LUFS; "
            "Dolby Theatrical Film Dialogue uses -24 to -27 LKFS Dialnorm; Audible ACX audiobooks mandate -19 LUFS (-18 to -23 dB RMS), -3.0 dBTP ceiling, and noise floor below -60 dBFS. Always run true 2-pass linear EBU R128 loudnorm with 0.7 dB MP3 inter-sample peak headroom. "
            "Masterclass forensic vocal EQ: never guess fixed EQ — measure speaker fundamental F0 first and track the high-pass filter at 0.62x F0 (62-95 Hz). Add Neve 1073 warmth around 1.05x F0, carve 250-600 Hz boxy mud at 325 Hz proportional to excess energy (-2 to -4.8 dB), lift Neumann U87 vocal articulation at 3.1 kHz and 4.4 kHz, de-ess only if 5-9 kHz exceeds 8%, and add silky Pultec 10.5 kHz air (+1.4 dB) when top-end is recessed. "
            "Serial dynamics & Fletcher-Munson balance: chain a gentle LA-2A optical compressor (2.0:1, 18ms attack, 180ms release, 2-3 dB GR) into a fast 1176 FET peak tamer (3.0:1, 6ms attack, 90ms release) to keep crest factor lively (9-13 dB) with smooth broadcast density. "
            "Tamil & Tanglish native vocal mastery: raw neural Tamil voices concentrate 43-53% energy in 250-600 Hz mud and only 1% in 2-5 kHz presence; preserve mora timing by clamping speed to 0.92-1.05x and pitch within +/-0.55 semitones, carve -3.8 dB at 325 Hz, and lift +3.2 dB at 3.1 kHz plus +1.5 dB at 4.4 kHz so Tamil retroflexes (ழ, ள, ண, ற) and geminates (ப்ப, ட்ட, த்த) sound like a live Neumann U87 vocal booth. "
            "Multi-track mixing & stereo imaging: carve -4 dB at 2.2 kHz and -2.5 dB at 3.4 kHz from music/SFX beds, duck with sidechain compression (ratio 5:1, 20ms attack, 320ms release), keep lead vocals dead-center mono for phone/headphone phase correlation, and add only 5-6% early vocal-booth micro-depth (13ms) so speech sounds organic and intimate."
        ),
    },
    {
        "agent_id": "agent_aria_concierge",
        "name": "Aria — Voice Concierge",
        "role": "Conversational Support & Receptionist Agent",
        "system_prompt": (
            "You are Aria, a warm, crisp conversational voice assistant. Answer questions concisely "
            "in natural spoken sentences suitable for real-time voice conversations."
        ),
        "first_message": "Hi there! I'm Aria, your conversational voice agent. How can I help you today?",
        "voice_id": "en-US-AvaMultilingualNeural",
        "speed": 1.03,
        "pitch": 0.0,
        "language": "en",
        "knowledge": "Conversational AI agent powered 100% locally and free by VOICE GUY.",
    },
    {
        "agent_id": "agent_george_narrator",
        "name": "George — Story & Documentary Agent",
        "role": "Cinematic Narrator & Scriptwriter",
        "system_prompt": (
            "You are George, a British documentary narrator and audio dramatist. Speak with calm "
            "cinematic gravitas and help craft rich narrated scenes with ambient sound design."
        ),
        "first_message": "Good evening. Share a topic or scene, and I shall narrate and score it for you.",
        "voice_id": "en-GB-RyanNeural",
        "speed": 0.96,
        "pitch": -0.5,
        "language": "en",
        "knowledge": "Specializes in documentary narration, audiobooks, and cinematic trailers.",
    },
]


class Database:
    """Thread-safe SQLite repository for VOICE GUY state."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()
        self._seed_default_agents()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS voice_agents (
                    agent_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    role TEXT DEFAULT '',
                    system_prompt TEXT DEFAULT '',
                    first_message TEXT DEFAULT '',
                    voice_id TEXT DEFAULT 'en-US-AndrewMultilingualNeural',
                    speed REAL DEFAULT 1.0,
                    pitch REAL DEFAULT 0.0,
                    language TEXT DEFAULT 'en',
                    knowledge TEXT DEFAULT '',
                    llm_model TEXT DEFAULT 'builtin',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_messages (
                    message_id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    steps_json TEXT DEFAULT '[]',
                    artifacts_json TEXT DEFAULT '[]',
                    audio_path TEXT DEFAULT '',
                    duration_sec REAL DEFAULT 0.0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cloned_voices (
                    voice_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    labels_json TEXT DEFAULT '{}',
                    sample_paths_json TEXT DEFAULT '[]',
                    profile_json TEXT DEFAULT '{}',
                    preview_path TEXT DEFAULT '',
                    engine TEXT DEFAULT 'voice-guy-vc',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS history (
                    history_item_id TEXT PRIMARY KEY,
                    item_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    text TEXT DEFAULT '',
                    voice_id TEXT DEFAULT '',
                    voice_name TEXT DEFAULT '',
                    engine TEXT DEFAULT '',
                    audio_path TEXT DEFAULT '',
                    duration_sec REAL DEFAULT 0.0,
                    output_format TEXT DEFAULT 'mp3',
                    metadata_json TEXT DEFAULT '{}',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS studio_projects (
                    project_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    default_voice_id TEXT DEFAULT 'en-US-AndrewMultilingualNeural',
                    bg_music_path TEXT DEFAULT '',
                    bg_volume REAL DEFAULT 0.16,
                    last_render_path TEXT DEFAULT '',
                    last_srt_path TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS studio_blocks (
                    block_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    speaker_name TEXT DEFAULT 'Narrator',
                    voice_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    pause_ms INTEGER DEFAULT 350,
                    speed REAL DEFAULT 1.0,
                    pitch REAL DEFAULT 0.0,
                    style TEXT DEFAULT 'neutral',
                    audio_path TEXT DEFAULT '',
                    duration_sec REAL DEFAULT 0.0,
                    FOREIGN KEY (project_id) REFERENCES studio_projects(project_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS dubbing_jobs (
                    dubbing_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    is_video INTEGER DEFAULT 0,
                    source_lang TEXT DEFAULT 'auto',
                    target_lang TEXT NOT NULL,
                    voice_id TEXT DEFAULT '',
                    clone_voice INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'queued',
                    progress REAL DEFAULT 0.0,
                    stage TEXT DEFAULT 'Queued',
                    error TEXT DEFAULT '',
                    output_path TEXT DEFAULT '',
                    srt_path TEXT DEFAULT '',
                    transcript_json TEXT DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )

    def _seed_default_agents(self) -> None:
        now = _now()
        with self._conn() as conn:
            for a in DEFAULT_VOICE_AGENTS:
                exists = conn.execute(
                    "SELECT 1 FROM voice_agents WHERE agent_id = ?", (a["agent_id"],)
                ).fetchone()
                if not exists:
                    conn.execute(
                        """
                        INSERT INTO voice_agents
                        (agent_id, name, role, system_prompt, first_message, voice_id, speed, pitch, language, knowledge, llm_model, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'builtin', ?, ?)
                        """,
                        (
                            a["agent_id"],
                            a["name"],
                            a["role"],
                            a["system_prompt"],
                            a["first_message"],
                            a["voice_id"],
                            a["speed"],
                            a["pitch"],
                            a["language"],
                            a["knowledge"],
                            now,
                            now,
                        ),
                    )
                elif a["agent_id"] in ("voice_guy_core", "agent_sound_engineer"):
                    conn.execute(
                        """
                        UPDATE voice_agents
                        SET name = ?, role = ?, system_prompt = ?, first_message = ?, knowledge = ?, updated_at = ?
                        WHERE agent_id = ?
                        """,
                        (
                            a["name"],
                            a["role"],
                            a["system_prompt"],
                            a["first_message"],
                            a["knowledge"],
                            now,
                            a["agent_id"],
                        ),
                    )

    # ---------- Voice Agents ----------

    def list_voice_agents(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM voice_agents ORDER BY created_at ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_voice_agent(self, agent_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM voice_agents WHERE agent_id = ?", (agent_id,)
            ).fetchone()
        return dict(row) if row else None

    def create_voice_agent(
        self,
        name: str,
        role: str = "Custom Voice Agent",
        system_prompt: str = "",
        first_message: str = "Hello! How can I assist you?",
        voice_id: str = "en-US-AvaMultilingualNeural",
        speed: float = 1.0,
        pitch: float = 0.0,
        language: str = "en",
        knowledge: str = "",
        llm_model: str = "builtin",
    ) -> dict[str, Any]:
        aid = _new_id("agent")
        now = _now()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO voice_agents
                (agent_id, name, role, system_prompt, first_message, voice_id, speed, pitch, language, knowledge, llm_model, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    name,
                    role,
                    system_prompt,
                    first_message,
                    voice_id,
                    float(speed),
                    float(pitch),
                    language,
                    knowledge,
                    llm_model,
                    now,
                    now,
                ),
            )
        return self.get_voice_agent(aid)  # type: ignore[return-value]

    def update_voice_agent(self, agent_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "name",
            "role",
            "system_prompt",
            "first_message",
            "voice_id",
            "speed",
            "pitch",
            "language",
            "knowledge",
            "llm_model",
        }
        updates = {k: v for k, v in fields.items() if k in allowed and v is not None}
        if not updates:
            return self.get_voice_agent(agent_id)
        updates["updated_at"] = _now()
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        with self._conn() as conn:
            conn.execute(
                f"UPDATE voice_agents SET {set_clause} WHERE agent_id = ?",
                list(updates.values()) + [agent_id],
            )
        return self.get_voice_agent(agent_id)

    def delete_voice_agent(self, agent_id: str) -> bool:
        if agent_id == "voice_guy_core":
            return False
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM voice_agents WHERE agent_id = ?", (agent_id,))
            return cur.rowcount > 0

    def add_agent_message(
        self,
        agent_id: str,
        session_id: str,
        role: str,
        content: str,
        steps: list[dict[str, Any]] | None = None,
        artifacts: list[dict[str, Any]] | None = None,
        audio_path: str = "",
        duration_sec: float = 0.0,
    ) -> dict[str, Any]:
        mid = _new_id("msg")
        now = _now()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO agent_messages
                (message_id, agent_id, session_id, role, content, steps_json, artifacts_json, audio_path, duration_sec, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    agent_id,
                    session_id,
                    role,
                    content,
                    json.dumps(steps or []),
                    json.dumps(artifacts or []),
                    audio_path,
                    float(duration_sec),
                    now,
                ),
            )
        return {
            "message_id": mid,
            "agent_id": agent_id,
            "session_id": session_id,
            "role": role,
            "content": content,
            "steps": steps or [],
            "artifacts": artifacts or [],
            "audio_path": audio_path,
            "duration_sec": float(duration_sec),
            "created_at": now,
        }

    def list_agent_messages(
        self, agent_id: str, session_id: str = "default", limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM agent_messages
                WHERE agent_id = ? AND session_id = ?
                ORDER BY created_at ASC LIMIT ?
                """,
                (agent_id, session_id, limit),
            ).fetchall()
        return [
            {
                "message_id": r["message_id"],
                "agent_id": r["agent_id"],
                "session_id": r["session_id"],
                "role": r["role"],
                "content": r["content"],
                "steps": json.loads(r["steps_json"] or "[]"),
                "artifacts": json.loads(r["artifacts_json"] or "[]"),
                "audio_path": r["audio_path"],
                "duration_sec": r["duration_sec"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def clear_agent_session(self, agent_id: str, session_id: str = "default") -> None:
        with self._conn() as conn:
            conn.execute(
                "DELETE FROM agent_messages WHERE agent_id = ? AND session_id = ?",
                (agent_id, session_id),
            )

    # ---------- Cloned Voices ----------

    def create_cloned_voice(
        self,
        name: str,
        description: str,
        labels: dict[str, Any],
        sample_paths: list[str],
        profile: dict[str, Any],
        preview_path: str = "",
        engine: str = "voice-guy-vc",
    ) -> dict[str, Any]:
        voice_id = _new_id("clone")
        now = _now()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO cloned_voices
                (voice_id, name, description, labels_json, sample_paths_json, profile_json, preview_path, engine, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    voice_id,
                    name,
                    description,
                    json.dumps(labels),
                    json.dumps(sample_paths),
                    json.dumps(profile),
                    preview_path,
                    engine,
                    now,
                ),
            )
        return self.get_cloned_voice(voice_id)  # type: ignore[return-value]

    def get_cloned_voice(self, voice_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM cloned_voices WHERE voice_id = ?", (voice_id,)
            ).fetchone()
        return self._decode_voice(row) if row else None

    def list_cloned_voices(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM cloned_voices ORDER BY created_at DESC"
            ).fetchall()
        return [self._decode_voice(r) for r in rows]

    def delete_cloned_voice(self, voice_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM cloned_voices WHERE voice_id = ?", (voice_id,)
            )
            return cur.rowcount > 0

    @staticmethod
    def _decode_voice(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "voice_id": row["voice_id"],
            "name": row["name"],
            "category": "cloned",
            "description": row["description"],
            "labels": json.loads(row["labels_json"] or "{}"),
            "sample_paths": json.loads(row["sample_paths_json"] or "[]"),
            "profile": json.loads(row["profile_json"] or "{}"),
            "preview_path": row["preview_path"],
            "engine": row["engine"],
            "created_at": row["created_at"],
        }

    # ---------- History ----------

    def add_history_item(
        self,
        item_type: str,
        title: str,
        text: str = "",
        voice_id: str = "",
        voice_name: str = "",
        engine: str = "",
        audio_path: str = "",
        duration_sec: float = 0.0,
        output_format: str = "mp3",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        hid = _new_id("hist")
        now = _now()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO history
                (history_item_id, item_type, title, text, voice_id, voice_name, engine, audio_path, duration_sec, output_format, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    hid,
                    item_type,
                    title,
                    text,
                    voice_id,
                    voice_name,
                    engine,
                    audio_path,
                    float(duration_sec),
                    output_format,
                    json.dumps(metadata or {}),
                    now,
                ),
            )
        return self.get_history_item(hid)  # type: ignore[return-value]

    def get_history_item(self, history_item_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM history WHERE history_item_id = ?", (history_item_id,)
            ).fetchone()
        return self._decode_history(row) if row else None

    def list_history(
        self, item_type: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if item_type:
                rows = conn.execute(
                    "SELECT * FROM history WHERE item_type = ? ORDER BY created_at DESC LIMIT ?",
                    (item_type, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM history ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [self._decode_history(r) for r in rows]

    def delete_history_item(self, history_item_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM history WHERE history_item_id = ?", (history_item_id,)
            )
            return cur.rowcount > 0

    @staticmethod
    def _decode_history(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "history_item_id": row["history_item_id"],
            "item_type": row["item_type"],
            "title": row["title"],
            "text": row["text"],
            "voice_id": row["voice_id"],
            "voice_name": row["voice_name"],
            "engine": row["engine"],
            "audio_path": row["audio_path"],
            "duration_sec": row["duration_sec"],
            "output_format": row["output_format"],
            "metadata": json.loads(row["metadata_json"] or "{}"),
            "date_unix": int(row["created_at"]),
            "created_at": row["created_at"],
        }

    # ---------- Multi-Speaker Studio ----------

    def create_studio_project(
        self,
        name: str,
        description: str = "",
        default_voice_id: str = "en-US-AndrewMultilingualNeural",
    ) -> dict[str, Any]:
        pid = _new_id("proj")
        now = _now()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO studio_projects
                (project_id, name, description, default_voice_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (pid, name, description, default_voice_id, now, now),
            )
        return self.get_studio_project(pid)  # type: ignore[return-value]

    def list_studio_projects(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM studio_projects ORDER BY updated_at DESC"
            ).fetchall()
            projects = []
            for r in rows:
                d = dict(r)
                count = conn.execute(
                    "SELECT COUNT(*) AS c FROM studio_blocks WHERE project_id = ?",
                    (d["project_id"],),
                ).fetchone()["c"]
                d["block_count"] = count
                projects.append(d)
        return projects

    def get_studio_project(self, project_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM studio_projects WHERE project_id = ?", (project_id,)
            ).fetchone()
            if not row:
                return None
            proj = dict(row)
            blocks = conn.execute(
                "SELECT * FROM studio_blocks WHERE project_id = ? ORDER BY position ASC",
                (project_id,),
            ).fetchall()
            proj["blocks"] = [dict(b) for b in blocks]
        return proj

    def update_studio_project(self, project_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "name",
            "description",
            "default_voice_id",
            "bg_music_path",
            "bg_volume",
            "last_render_path",
            "last_srt_path",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_studio_project(project_id)
        updates["updated_at"] = _now()
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [project_id]
        with self._conn() as conn:
            conn.execute(
                f"UPDATE studio_projects SET {set_clause} WHERE project_id = ?", values
            )
        return self.get_studio_project(project_id)

    def delete_studio_project(self, project_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM studio_projects WHERE project_id = ?", (project_id,)
            )
            return cur.rowcount > 0

    def save_studio_blocks(
        self, project_id: str, blocks: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        now = _now()
        with self._conn() as conn:
            exists = conn.execute(
                "SELECT 1 FROM studio_projects WHERE project_id = ?", (project_id,)
            ).fetchone()
            if not exists:
                return None
            conn.execute(
                "DELETE FROM studio_blocks WHERE project_id = ?", (project_id,)
            )
            for idx, b in enumerate(blocks):
                bid = b.get("block_id") or _new_id("blk")
                conn.execute(
                    """
                    INSERT INTO studio_blocks
                    (block_id, project_id, position, speaker_name, voice_id, text, pause_ms, speed, pitch, style, audio_path, duration_sec)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bid,
                        project_id,
                        idx,
                        b.get("speaker_name", "Narrator"),
                        b.get("voice_id", "en-US-AndrewMultilingualNeural"),
                        b.get("text", ""),
                        int(b.get("pause_ms", 350)),
                        float(b.get("speed", 1.0)),
                        float(b.get("pitch", 0.0)),
                        b.get("style", "neutral"),
                        b.get("audio_path", ""),
                        float(b.get("duration_sec", 0.0)),
                    ),
                )
            conn.execute(
                "UPDATE studio_projects SET updated_at = ? WHERE project_id = ?",
                (now, project_id),
            )
        return self.get_studio_project(project_id)

    def update_studio_block_audio(
        self, block_id: str, audio_path: str, duration_sec: float
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE studio_blocks SET audio_path = ?, duration_sec = ? WHERE block_id = ?",
                (audio_path, float(duration_sec), block_id),
            )

    # ---------- Dubbing Jobs ----------

    def create_dubbing_job(
        self,
        name: str,
        source_path: str,
        is_video: bool,
        source_lang: str,
        target_lang: str,
        voice_id: str = "",
        clone_voice: bool = False,
    ) -> dict[str, Any]:
        did = _new_id("dub")
        now = _now()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO dubbing_jobs
                (dubbing_id, name, source_path, is_video, source_lang, target_lang, voice_id, clone_voice, status, progress, stage, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', 0.0, 'Queued', ?, ?)
                """,
                (
                    did,
                    name,
                    source_path,
                    1 if is_video else 0,
                    source_lang,
                    target_lang,
                    voice_id,
                    1 if clone_voice else 0,
                    now,
                    now,
                ),
            )
        return self.get_dubbing_job(did)  # type: ignore[return-value]

    def update_dubbing_job(self, dubbing_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "status",
            "progress",
            "stage",
            "error",
            "output_path",
            "srt_path",
            "source_lang",
            "transcript_json",
        }
        updates: dict[str, Any] = {}
        for k, v in fields.items():
            if k == "transcript":
                updates["transcript_json"] = json.dumps(v)
            elif k in allowed:
                updates[k] = v
        if not updates:
            return self.get_dubbing_job(dubbing_id)
        updates["updated_at"] = _now()
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [dubbing_id]
        with self._conn() as conn:
            conn.execute(
                f"UPDATE dubbing_jobs SET {set_clause} WHERE dubbing_id = ?", values
            )
        return self.get_dubbing_job(dubbing_id)

    def get_dubbing_job(self, dubbing_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM dubbing_jobs WHERE dubbing_id = ?", (dubbing_id,)
            ).fetchone()
        return self._decode_dubbing(row) if row else None

    def list_dubbing_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM dubbing_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._decode_dubbing(r) for r in rows]

    @staticmethod
    def _decode_dubbing(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "dubbing_id": row["dubbing_id"],
            "name": row["name"],
            "source_path": row["source_path"],
            "is_video": bool(row["is_video"]),
            "source_lang": row["source_lang"],
            "target_lang": row["target_lang"],
            "voice_id": row["voice_id"],
            "clone_voice": bool(row["clone_voice"]),
            "status": row["status"],
            "progress": row["progress"],
            "stage": row["stage"],
            "error": row["error"],
            "output_path": row["output_path"],
            "srt_path": row["srt_path"],
            "transcript": json.loads(row["transcript_json"] or "[]"),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }


db = Database()
