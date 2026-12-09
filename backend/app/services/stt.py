"""STT 服务：阿里云百炼 Qwen3-ASR 实时大模型语音识别（qwen3-asr-flash-realtime）。

通过 Realtime WebSocket 协议实现边说边出字，并自动注入简历姓名、学校、技术栈与当前题干语料，
显著提升中文人名、院校与中英混读技术专有名词的识别准确率。不加载任何本地离线模型。
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
from pathlib import Path
import time
from urllib.parse import urlencode
import wave

import httpx2
from sqlalchemy import select
from sqlalchemy.orm import Session
import websockets

from app.config import settings
from app.models import InterviewSession, Resume, UserLlmSetting
from app.services.llm.manager import decrypt_key

logger = logging.getLogger(__name__)

_SAMPLE_RATE = 16000
_CHUNK_BYTES = 3200  # 100ms of 16kHz 16-bit mono PCM
_DEFAULT_TECH_CORPUS = (
    "技术面试口语回答：Redis、MySQL、PostgreSQL、Kafka、Docker、Kubernetes、LangGraph、"
    "Checkpointer、Tool Calling、GraphRAG、FastAPI、Spring Boot、MyBatis、Lua、Caffeine、"
    "MVCC、B+树、高并发、延迟双删、幂等性、分布式锁、消息队列、缓存穿透、缓存击穿、研一、研二、研三。"
)


def resolve_dashscope_api_key(db: Session | None = None, user_id: int | None = None) -> str:
    """解析阿里云百炼语音识别 API Key。

    优先级：
    1. 环境变量 DASHSCOPE_API_KEY（推荐独立配置）；
    2. 当前用户在「模型设置」中保存的百炼 / 通义千问 Key；
    3. 系统默认 LLM 配置若指向 dashscope.aliyuncs.com，则自动复用其 Key。
    """
    explicit = str(getattr(settings, "dashscope_api_key", "") or "").strip()
    if explicit:
        return explicit

    if db is not None and user_id is not None:
        setting = db.scalars(
            select(UserLlmSetting).where(UserLlmSetting.user_id == user_id)
        ).first()
        if setting is not None and not bool(setting.is_default) and setting.api_key_encrypted:
            provider = str(setting.provider or "").strip().lower()
            custom_url = str(getattr(setting, "custom_base_url", "") or "").strip().lower()
            if provider == "qwen" or "dashscope.aliyuncs.com" in custom_url:
                try:
                    key = decrypt_key(setting.api_key_encrypted).strip()
                    if key:
                        return key
                except Exception:  # noqa: BLE001
                    logger.warning("failed to decrypt user dashscope key user_id=%s", user_id)

    base_url = str(settings.deepseek_base_url or "").strip().lower()
    if "dashscope.aliyuncs.com" in base_url and str(settings.deepseek_api_key or "").strip():
        return str(settings.deepseek_api_key).strip()
    return ""


def get_asr_model() -> str:
    return str(
        getattr(settings, "dashscope_asr_model", "qwen3-asr-flash-realtime")
        or "qwen3-asr-flash-realtime"
    ).strip()


def get_asr_refine_model() -> str:
    return str(
        getattr(settings, "dashscope_asr_refine_model", "qwen3.8-omni-flash")
        or "qwen3.8-omni-flash"
    ).strip()


def pcm16_to_wav_bytes(pcm_bytes: bytes, *, sample_rate: int = _SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def transcribe_pcm_with_omni(
    pcm_bytes: bytes,
    *,
    api_key: str,
    corpus_text: str = "",
    model: str | None = None,
) -> str:
    """使用 Qwen3.8-Omni-Flash 全模态大模型直接对整段 16kHz PCM 进行高精度上下文转写。"""
    if len(pcm_bytes) < int(0.35 * _SAMPLE_RATE * 2):
        return ""
    m = (model or get_asr_refine_model()).strip()
    if not m:
        return ""
    wav_bytes = pcm16_to_wav_bytes(pcm_bytes)
    b64_wav = base64.b64encode(wav_bytes).decode("ascii")
    sys_prompt = (
        "你是高精度中文与技术术语语音转写引擎。请严格逐字转写音频中的原话，保留自然标点与正确的英文大小写。"
        "绝对不要回答问题、不要总结、不要添加任何解释或前后缀；如果音频里没有人声或听不清，只返回空字符串。"
    )
    if corpus_text.strip():
        sys_prompt += f"\n参考专有名词与当前面试上下文（仅用于同音词消歧，不要凭空编造未说出的词）：{corpus_text.strip()[:700]}"

    t0 = time.perf_counter()
    resp = httpx2.post(
        "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": m,
            "enable_thinking": False,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": f"data:audio/wav;base64,{b64_wav}",
                                "format": "wav",
                            },
                        },
                        {"type": "text", "text": "逐字转写这段录音。"},
                    ],
                },
            ],
        },
        timeout=15.0,
    )
    resp.raise_for_status()
    data = resp.json()
    text = str((((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
    logger.info(
        "stt_omni_refine model=%s duration=%.2fs chars=%d elapsed=%.2fs",
        m,
        len(pcm_bytes) / (_SAMPLE_RATE * 2),
        len(text),
        time.perf_counter() - t0,
    )
    return text


def get_asr_ws_url(model: str | None = None) -> str:
    base = str(
        getattr(settings, "dashscope_asr_ws_url", "wss://dashscope.aliyuncs.com/api-ws/v1/realtime")
        or "wss://dashscope.aliyuncs.com/api-ws/v1/realtime"
    ).strip()
    m = model or get_asr_model()
    if "model=" in base:
        return base
    sep = "&" if "?" in base else "?"
    return f"{base}{sep}{urlencode({'model': m})}"


def get_asr_ws_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "OpenAI-Beta": "realtime=v1",
    }


def build_session_corpus(
    db: Session | None,
    *,
    user_id: int | None = None,
    session_id: int | None = None,
    extra_prompt: str = "",
) -> str:
    """提取当前面试的简历姓名/学校/技术栈与当前题干，作为 Qwen3-ASR 语料上下文。"""
    parts: list[str] = []
    if db is not None and user_id is not None:
        session = None
        if session_id is not None and session_id > 0:
            cand = db.get(InterviewSession, session_id)
            if cand is not None and cand.user_id == user_id:
                session = cand
        resume = None
        if session is not None and session.resume_id:
            resume = db.get(Resume, session.resume_id)
        if resume is None:
            resume = db.scalars(
                select(Resume)
                .where(Resume.user_id == user_id, Resume.deleted_at.is_(None))
                .order_by(Resume.id.desc())
                .limit(1)
            ).first()
        if resume is not None:
            if resume.profile_json:
                try:
                    prof = json.loads(resume.profile_json)
                    if isinstance(prof, dict):
                        for k in ("name", "school", "education", "major", "degree"):
                            v = prof.get(k)
                            if isinstance(v, str) and v.strip():
                                parts.append(v.strip())
                            elif isinstance(v, list):
                                parts.extend(str(x).strip() for x in v[:4] if str(x or "").strip())
                        skills = prof.get("skills") or prof.get("tech_stack") or []
                        if isinstance(skills, list):
                            parts.extend(str(x).strip() for x in skills[:20] if str(x or "").strip())
                        projects = prof.get("projects") or []
                        if isinstance(projects, list):
                            for pr in projects[:4]:
                                if isinstance(pr, dict) and pr.get("name"):
                                    parts.append(str(pr["name"]).strip())
                except json.JSONDecodeError:
                    pass
            if resume.raw_text:
                # 取简历前 260 字，通常直接包含姓名、院校、学历与专业
                snippet = " ".join(resume.raw_text.split())[:260]
                if snippet:
                    parts.append(snippet)
        if session is not None:
            for meta_val in (getattr(session, "target_role", ""), getattr(session, "target_company", "")):
                if str(meta_val or "").strip():
                    parts.append(str(meta_val).strip())
            if session.state_json:
                try:
                    st = json.loads(session.state_json)
                    plan = st.get("plan") or []
                    cur = int(st.get("cursor") or 0)
                    if isinstance(plan, list) and 0 <= cur < len(plan) and isinstance(plan[cur], dict):
                        topic = str(plan[cur].get("topic") or "").strip()
                        q_text = str(plan[cur].get("text") or "").strip()[:140]
                        if topic:
                            parts.append(topic)
                        if q_text:
                            parts.append(q_text)
                except (json.JSONDecodeError, ValueError, TypeError):
                    pass

    if extra_prompt and extra_prompt.strip():
        parts.append(extra_prompt.strip()[:120])
    parts.append(_DEFAULT_TECH_CORPUS)

    # 去重拼接，控制在 900 字以内
    seen: set[str] = set()
    compact: list[str] = []
    for p in parts:
        clean = str(p or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            compact.append(clean)
    return " ".join(compact)[:900]


def build_session_update_payload(
    *,
    corpus_text: str = "",
    sample_rate: int = _SAMPLE_RATE,
    use_server_vad: bool = True,
) -> dict:
    transcription: dict = {"language": "zh"}
    if corpus_text.strip():
        transcription["corpus"] = {"text": corpus_text.strip()[:900]}
    session_cfg: dict = {
        "input_audio_format": "pcm",
        "sample_rate": int(sample_rate),
        "input_audio_transcription": transcription,
    }
    if use_server_vad:
        session_cfg["turn_detection"] = {
            "type": "server_vad",
            "threshold": 0.2,
            "silence_duration_ms": 900,
        }
    else:
        session_cfg["turn_detection"] = None
    return {
        "type": "session.update",
        "session": session_cfg,
    }


def _decode_to_pcm16(audio_path: Path) -> bytes:
    """将上传的音频文件解码为 16kHz 单声道 16-bit little-endian PCM 字节流。"""
    import av
    import numpy as np

    with av.open(str(audio_path)) as container:
        if not container.streams.audio:
            return b""
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=_SAMPLE_RATE)
        chunks = []
        for frame in container.decode(stream):
            for out in resampler.resample(frame) or []:
                chunks.append(out.to_ndarray())
        for out in resampler.resample(None) or []:
            chunks.append(out.to_ndarray())
    if not chunks:
        return b""
    return np.concatenate(chunks, axis=1).astype("<i2").reshape(-1).tobytes()


async def _transcribe_pcm_qwen_realtime(
    pcm_bytes: bytes,
    *,
    api_key: str,
    corpus_text: str = "",
) -> str:
    if not pcm_bytes:
        return ""
    model = get_asr_model()
    ws_url = get_asr_ws_url(model)
    finals: list[str] = []
    last_partial = ""

    async with websockets.connect(
        ws_url,
        additional_headers=get_asr_ws_headers(api_key),
        open_timeout=10,
        close_timeout=5,
    ) as ws:
        await asyncio.wait_for(ws.recv(), timeout=10)  # session.created
        await ws.send(
            json.dumps(
                build_session_update_payload(
                    corpus_text=corpus_text,
                    use_server_vad=False,
                ),
                ensure_ascii=False,
            )
        )

        async def sender() -> None:
            for i in range(0, len(pcm_bytes), _CHUNK_BYTES):
                b64 = base64.b64encode(pcm_bytes[i : i + _CHUNK_BYTES]).decode("ascii")
                await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": b64}))
                await asyncio.sleep(0.01)
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            await ws.send(json.dumps({"type": "session.finish"}))

        async def receiver() -> None:
            nonlocal last_partial
            async for raw in ws:
                ev = json.loads(raw)
                et = str(ev.get("type") or "")
                if et == "conversation.item.input_audio_transcription.text":
                    last_partial = f"{ev.get('text') or ''}{ev.get('stash') or ''}".strip()
                elif et == "conversation.item.input_audio_transcription.completed":
                    tr = str(ev.get("transcript") or "").strip()
                    if tr:
                        finals.append(tr)
                    last_partial = ""
                elif et == "session.finished":
                    break
                elif et == "error":
                    err = ev.get("error") or {}
                    msg = err.get("message") if isinstance(err, dict) else str(err)
                    raise RuntimeError(msg or "Qwen3-ASR 识别失败")

        await asyncio.gather(sender(), receiver())

    if not finals and last_partial:
        finals.append(last_partial)
    return "".join(finals).strip()


def transcribe(
    audio_path: Path,
    *,
    api_key: str = "",
    corpus_text: str = "",
    language: str = "zh",
    prompt: str = "",
) -> str:
    """将整段音频文件通过阿里云百炼 Qwen3-ASR 转为文字（兼容非流式上传接口）。"""
    key = (api_key or "").strip() or resolve_dashscope_api_key()
    if not key:
        raise RuntimeError("未配置阿里云百炼 API Key，请在 .env.local 设置 DASHSCOPE_API_KEY")
    t0 = time.perf_counter()
    pcm = _decode_to_pcm16(audio_path)
    if len(pcm) < int(0.15 * _SAMPLE_RATE * 2):
        return ""
    corpus = corpus_text.strip() or (f"{prompt.strip()} {_DEFAULT_TECH_CORPUS}".strip())
    # 优先用最新一代原生全模态模型 Qwen3.8-Omni-Flash 整段精转，失败时回退 Qwen3-ASR Realtime
    text = ""
    if get_asr_refine_model():
        try:
            text = transcribe_pcm_with_omni(pcm, api_key=key, corpus_text=corpus)
        except Exception:  # noqa: BLE001
            logger.warning("omni transcribe failed, falling back to qwen3-asr-realtime", exc_info=True)
    if not text:
        text = asyncio.run(_transcribe_pcm_qwen_realtime(pcm, api_key=key, corpus_text=corpus))
    logger.info(
        "stt_file_done model=%s duration=%.2fs chars=%d elapsed=%.2fs",
        get_asr_refine_model() or get_asr_model(),
        len(pcm) / (_SAMPLE_RATE * 2),
        len(text),
        time.perf_counter() - t0,
    )
    return text
