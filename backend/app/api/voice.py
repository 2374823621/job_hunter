"""语音接口：阿里云百炼 Qwen3-ASR 实时流式转写（WebSocket）+ 整段上传兜底 + 语音合成。"""
from __future__ import annotations

import asyncio
import base64
from contextlib import suppress
import json
import logging
from pathlib import Path
import tempfile
import time
import uuid

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
import websockets

from app.api.deps import authenticate_token, get_current_user
from app.config import settings
from app.db import SessionLocal, get_db
from app.models import User
from app.services.stt import (
    build_session_corpus,
    build_session_update_payload,
    get_asr_model,
    get_asr_refine_model,
    get_asr_ws_headers,
    get_asr_ws_url,
    resolve_dashscope_api_key,
    transcribe,
    transcribe_pcm_with_omni,
)
from app.services.tts import synthesize

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/voice", tags=["voice"])
ws_router = APIRouter(tags=["voice-ws"])

_VOICE_OFF = HTTPException(
    status_code=status.HTTP_404_NOT_FOUND,
    detail="当前环境未开放语音，请使用文字作答",
)
_MAX_STREAM_BYTES = 16000 * 2 * 190  # 最长约 3 分钟 16kHz 16-bit PCM


def _require_voice() -> None:
    if not settings.voice_on:
        raise _VOICE_OFF


ALLOWED_AUDIO = {".webm", ".mp3", ".wav", ".m4a", ".ogg"}
MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10MB 上限


@router.get("/status")
def voice_status() -> dict:
    has_key = bool(resolve_dashscope_api_key())
    return {
        "enabled": settings.voice_on,
        "streaming": settings.voice_on,
        "provider": "dashscope",
        "model": get_asr_model(),
        "refine_model": get_asr_refine_model(),
        "configured": has_key,
    }


@router.post("/transcribe")
def transcribe_audio(
    file: UploadFile = File(...),
    prompt: str = Query(default=""),
    session_id: int | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    _require_voice()
    api_key = resolve_dashscope_api_key(db, current_user.id)
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="未配置阿里云百炼 API Key，请在 .env.local 配置 DASHSCOPE_API_KEY 或在模型设置填写百炼 Key",
        )
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_AUDIO:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="不支持的音频格式"
        )
    content = file.file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="音频为空")
    if len(content) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="音频超过 10MB，请分段录制")

    corpus_text = build_session_corpus(
        db, user_id=current_user.id, session_id=session_id, extra_prompt=prompt
    )
    tmp = Path(tempfile.gettempdir()) / f"{uuid.uuid4().hex}{suffix}"
    tmp.write_bytes(content)
    try:
        text = transcribe(tmp, api_key=api_key, corpus_text=corpus_text, prompt=prompt.strip())
    except Exception:
        logger.exception(
            "voice transcribe failed user_id=%s suffix=%s bytes=%d",
            current_user.id,
            suffix,
            len(content),
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail="语音转写失败，请改用文字输入"
        )
    finally:
        tmp.unlink(missing_ok=True)

    if not text:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="没有识别到语音内容")
    return {"text": text}


@router.get("/tts")
def text_to_speech(
    text: str,
    current_user: User = Depends(get_current_user),
) -> StreamingResponse:
    _require_voice()
    text = text.strip()
    if not text or len(text) > 500:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="文本长度不合法")
    try:
        audio = synthesize(text)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail="语音合成失败，请使用文字模式"
        )
    return StreamingResponse(iter([audio]), media_type="audio/mpeg")


def _auth_and_prepare(token: str, session_id: int | None) -> tuple[int, str, str]:
    with SessionLocal() as db:
        user = authenticate_token(db, token)
        key = resolve_dashscope_api_key(db, user.id)
        corpus = build_session_corpus(db, user_id=user.id, session_id=session_id)
        return int(user.id), key, corpus


async def _ws_send_json(ws: WebSocket, payload: dict) -> None:
    await ws.send_text(json.dumps(payload, ensure_ascii=False))


@ws_router.websocket("/ws/voice/asr")
async def voice_asr_stream(
    websocket: WebSocket,
    token: str = Query(default=""),
    session_id: int | None = Query(default=None),
) -> None:
    """浏览器 16kHz PCM 二进制流 ↔ 阿里云百炼 Qwen3-ASR 实时语音识别（边说边出字 + 简历上下文）。"""
    await websocket.accept()
    if not settings.voice_on:
        await _ws_send_json(websocket, {"type": "error", "message": "当前环境未开放语音"})
        await websocket.close(code=4404)
        return

    try:
        user_id, api_key, corpus_text = await asyncio.to_thread(_auth_and_prepare, token, session_id)
    except HTTPException as exc:
        await _ws_send_json(websocket, {"type": "error", "message": str(exc.detail)})
        await websocket.close(code=4401 if exc.status_code == 401 else 4403)
        return

    if not api_key:
        await _ws_send_json(
            websocket,
            {
                "type": "error",
                "message": "未配置阿里云百炼 API Key，请在 .env.local 配置 DASHSCOPE_API_KEY 或在模型设置填写百炼 Key",
            },
        )
        await websocket.close(code=4400)
        return

    model = get_asr_model()
    refine_model = get_asr_refine_model()
    ws_url = get_asr_ws_url(model)
    t0 = time.perf_counter()
    total_bytes = 0
    final_chars = 0
    pcm_buffer = bytearray()
    _MAX_REFINE_BYTES = 16000 * 2 * 90  # 90 秒内停录自动用 Qwen3.8-Omni-Flash 精转校对

    try:
        async with websockets.connect(
            ws_url,
            additional_headers=get_asr_ws_headers(api_key),
            open_timeout=10,
            close_timeout=5,
        ) as ds_ws:
            created_raw = await asyncio.wait_for(ds_ws.recv(), timeout=10)
            created = json.loads(created_raw)
            if created.get("type") != "session.created":
                err = created.get("error") or created
                await _ws_send_json(websocket, {"type": "error", "message": f"语音识别启动失败：{err}"})
                await websocket.close(code=1011)
                return

            await ds_ws.send(
                json.dumps(
                    build_session_update_payload(
                        corpus_text=corpus_text,
                        use_server_vad=True,
                    ),
                    ensure_ascii=False,
                )
            )
            await _ws_send_json(websocket, {"type": "ready", "model": model})

            finish_sent = False

            async def send_finish() -> None:
                nonlocal finish_sent
                if not finish_sent:
                    finish_sent = True
                    with suppress(Exception):
                        await ds_ws.send(json.dumps({"type": "session.finish"}))

            async def browser_to_dashscope() -> None:
                nonlocal total_bytes
                try:
                    while True:
                        msg = await websocket.receive()
                        mtype = msg.get("type")
                        if mtype == "websocket.disconnect":
                            await send_finish()
                            return
                        raw_bytes = msg.get("bytes")
                        if raw_bytes:
                            total_bytes += len(raw_bytes)
                            if total_bytes > _MAX_STREAM_BYTES:
                                await send_finish()
                                return
                            if len(pcm_buffer) + len(raw_bytes) <= _MAX_REFINE_BYTES:
                                pcm_buffer.extend(raw_bytes)
                            b64 = base64.b64encode(raw_bytes).decode("ascii")
                            await ds_ws.send(
                                json.dumps({"type": "input_audio_buffer.append", "audio": b64})
                            )
                            continue
                        raw_text = msg.get("text")
                        if raw_text:
                            try:
                                cmd = json.loads(raw_text)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(cmd, dict) and cmd.get("type") in {"stop", "finish"}:
                                await send_finish()
                                return
                except WebSocketDisconnect:
                    await send_finish()
                except Exception:  # noqa: BLE001
                    await send_finish()

            async def dashscope_to_browser() -> None:
                nonlocal final_chars
                async for raw in ds_ws:
                    data = json.loads(raw)
                    ev = str(data.get("type") or "")
                    if ev == "conversation.item.input_audio_transcription.text":
                        live = f"{data.get('text') or ''}{data.get('stash') or ''}"
                        await _ws_send_json(websocket, {"type": "partial", "text": live})
                    elif ev == "conversation.item.input_audio_transcription.completed":
                        transcript = str(data.get("transcript") or "")
                        final_chars += len(transcript.strip())
                        await _ws_send_json(websocket, {"type": "final", "text": transcript})
                    elif ev == "session.finished":
                        # 停录后用最新一代原生全模态模型 Qwen3.8-Omni-Flash 做高精度最终校对（超时/失败无缝保留实时稿）
                        if refine_model and 16000 * 2 * 0.4 <= len(pcm_buffer) <= _MAX_REFINE_BYTES:
                            try:
                                refined = await asyncio.wait_for(
                                    asyncio.to_thread(
                                        transcribe_pcm_with_omni,
                                        bytes(pcm_buffer),
                                        api_key=api_key,
                                        corpus_text=corpus_text,
                                        model=refine_model,
                                    ),
                                    timeout=12.0,
                                )
                                if refined:
                                    final_chars = len(refined)
                                    await _ws_send_json(
                                        websocket,
                                        {"type": "replace", "text": refined, "model": refine_model},
                                    )
                            except Exception:  # noqa: BLE001
                                logger.warning(
                                    "omni final refine skipped user_id=%s session_id=%s",
                                    user_id,
                                    session_id,
                                    exc_info=True,
                                )
                        await _ws_send_json(websocket, {"type": "done"})
                        return
                    elif ev == "error":
                        err = data.get("error") or {}
                        err_msg = err.get("message") if isinstance(err, dict) else str(err)
                        logger.warning(
                            "qwen3 asr error user_id=%s session_id=%s err=%s",
                            user_id,
                            session_id,
                            err_msg,
                        )
                        await _ws_send_json(
                            websocket, {"type": "error", "message": f"语音识别失败：{err_msg}"}
                        )
                        return

            t_up = asyncio.create_task(browser_to_dashscope())
            t_down = asyncio.create_task(dashscope_to_browser())
            done, pending = await asyncio.wait({t_up, t_down}, return_when=asyncio.FIRST_COMPLETED)
            if t_up in done and t_down in pending:
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(t_down, timeout=16.0)
            for p in pending:
                if not p.done():
                    p.cancel()
                    with suppress(asyncio.CancelledError):
                        await p

            logger.info(
                "voice_asr_stream_done user_id=%s session_id=%s model=%s audio_s=%.2f chars=%d elapsed=%.2fs",
                user_id,
                session_id,
                model,
                total_bytes / (16000 * 2),
                final_chars,
                time.perf_counter() - t0,
            )
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        logger.exception("voice_asr_stream error user_id=%s session_id=%s", user_id, session_id)
        with suppress(Exception):
            await _ws_send_json(websocket, {"type": "error", "message": f"语音连接失败：{str(exc)[:120]}"})
    finally:
        with suppress(Exception):
            await websocket.close()
