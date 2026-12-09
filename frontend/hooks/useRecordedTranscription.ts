"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { canUseMicrophone, micBlockedMessage } from "@/lib/mic";
import { voiceAsrWsUrl } from "@/lib/ws";

export const MAX_RECORDING_SECONDS = 180;

type Phase = "idle" | "requesting" | "recording" | "transcribing";

type StreamSession = {
  ws?: WebSocket;
  stream?: MediaStream;
  audioCtx?: AudioContext;
  source?: MediaStreamAudioSourceNode;
  processor?: ScriptProcessorNode;
  muteGain?: GainNode;
  timer?: ReturnType<typeof setTimeout>;
  tick?: ReturnType<typeof setInterval>;
  finishTimeout?: ReturnType<typeof setTimeout>;
  ready: boolean;
  stopping: boolean;
  pendingChunks: ArrayBuffer[];
  committed: string;
  partial: string;
};

const TARGET_RATE = 16000;
const CHUNK_SAMPLES = 1600; // 100ms @ 16kHz = 3200 bytes PCM16

function downsampleToPcm16(input: Float32Array, inputRate: number): Int16Array {
  if (inputRate === TARGET_RATE) {
    const out = new Int16Array(input.length);
    for (let i = 0; i < input.length; i += 1) {
      const s = Math.max(-1, Math.min(1, input[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }
  const ratio = inputRate / TARGET_RATE;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Int16Array(outLen);
  for (let i = 0; i < outLen; i += 1) {
    const start = Math.floor(i * ratio);
    const end = Math.min(input.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    let count = 0;
    for (let j = start; j < end; j += 1) {
      sum += input[j];
      count += 1;
    }
    const avg = count > 0 ? sum / count : input[start] || 0;
    const s = Math.max(-1, Math.min(1, avg));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

function stopAudioCapture(session: StreamSession) {
  if (session.processor) {
    session.processor.onaudioprocess = null;
    try { session.processor.disconnect(); } catch {}
    session.processor = undefined;
  }
  if (session.source) {
    try { session.source.disconnect(); } catch {}
    session.source = undefined;
  }
  if (session.muteGain) {
    try { session.muteGain.disconnect(); } catch {}
    session.muteGain = undefined;
  }
  if (session.audioCtx) {
    try { void session.audioCtx.close(); } catch {}
    session.audioCtx = undefined;
  }
  if (session.stream) {
    session.stream.getTracks().forEach(track => track.stop());
    session.stream = undefined;
  }
}

function release(session: StreamSession) {
  clearTimeout(session.timer);
  clearInterval(session.tick);
  clearTimeout(session.finishTimeout);
  stopAudioCapture(session);
  if (session.ws) {
    session.ws.onopen = session.ws.onmessage = session.ws.onerror = session.ws.onclose = null;
    if (session.ws.readyState === WebSocket.OPEN || session.ws.readyState === WebSocket.CONNECTING) {
      try { session.ws.close(); } catch {}
    }
    session.ws = undefined;
  }
  session.pendingChunks = [];
}

/** Real-time WebSocket streaming ASR via DashScope (16kHz PCM, live partial + final updates). */
export function useRecordedTranscription(
  onLiveText: (text: string) => void,
  sessionId?: string | number
) {
  const [phase, setPhase] = useState<Phase>("idle");
  const [hint, setHint] = useState("");
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const active = useRef<StreamSession | null>(null);
  const callback = useRef(onLiveText);
  callback.current = onLiveText;
  const sessionIdRef = useRef(sessionId);
  sessionIdRef.current = sessionId;

  const cancel = useCallback(() => {
    const session = active.current;
    active.current = null;
    if (session) release(session);
    setElapsedSeconds(0);
    setPhase("idle");
  }, []);

  const stop = useCallback(() => {
    const session = active.current;
    if (!session || session.stopping) return;
    session.stopping = true;
    clearTimeout(session.timer);
    clearInterval(session.tick);
    stopAudioCapture(session);
    setPhase("transcribing");
    setHint("正在完成最后一句识别…");

    const finalize = (message: string) => {
      if (active.current !== session) return;
      active.current = null;
      release(session);
      setElapsedSeconds(0);
      setPhase("idle");
      setHint(message);
    };

    if (session.ws && session.ws.readyState === WebSocket.OPEN) {
      try {
        session.ws.send(JSON.stringify({ type: "stop" }));
      } catch {
        const finalText = (session.committed + session.partial).trim();
        finalize(finalText ? "文字已填入，请确认后发送" : "未识别到语音内容，请重试");
        return;
      }
      session.finishTimeout = setTimeout(() => {
        const finalText = (session.committed + session.partial).trim();
        finalize(finalText ? "文字已填入，请确认后发送" : "未识别到语音内容，请重试");
      }, 14000);
    } else {
      const finalText = (session.committed + session.partial).trim();
      finalize(finalText ? "文字已填入，请确认后发送" : "未识别到语音内容，请重试");
    }
  }, []);

  const start = useCallback(async () => {
    if (active.current) return;
    setHint("");
    setElapsedSeconds(0);
    if (!canUseMicrophone()) {
      setHint(micBlockedMessage());
      return;
    }
    const AudioCtxCtor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtxCtor) {
      setHint("当前浏览器不支持实时音频采集，请更换 Edge 或 Chrome");
      return;
    }

    const session: StreamSession = {
      ready: false,
      stopping: false,
      pendingChunks: [],
      committed: "",
      partial: "",
    };
    active.current = session;
    setPhase("requesting");

    const finish = (message: string) => {
      if (active.current !== session) return;
      active.current = null;
      release(session);
      setElapsedSeconds(0);
      setPhase("idle");
      setHint(message);
    };

    try {
      // Enable echo cancellation & noise suppression for laptop mics; disable AGC to prevent startup clipping.
      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: false,
            channelCount: 1,
          },
        });
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      }
      if (active.current !== session) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      session.stream = stream;

      const ws = new WebSocket(voiceAsrWsUrl(sessionIdRef.current));
      ws.binaryType = "arraybuffer";
      session.ws = ws;

      // Prefer native browser 16kHz AudioContext resampling (far cleaner than manual box-averaging).
      let audioCtx: AudioContext;
      try {
        audioCtx = new AudioCtxCtor({ sampleRate: TARGET_RATE });
      } catch {
        audioCtx = new AudioCtxCtor();
      }
      if (audioCtx.state === "suspended") {
        await audioCtx.resume();
      }
      session.audioCtx = audioCtx;

      const source = audioCtx.createMediaStreamSource(stream);
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      const muteGain = audioCtx.createGain();
      muteGain.gain.value = 0;
      session.source = source;
      session.processor = processor;
      session.muteGain = muteGain;

      let pcmCarry = new Int16Array(0);
      processor.onaudioprocess = event => {
        if (active.current !== session || session.stopping) return;
        const input = event.inputBuffer.getChannelData(0);
        const pcm16 = downsampleToPcm16(input, audioCtx.sampleRate);
        const merged = new Int16Array(pcmCarry.length + pcm16.length);
        merged.set(pcmCarry, 0);
        merged.set(pcm16, pcmCarry.length);

        let offset = 0;
        while (offset + CHUNK_SAMPLES <= merged.length) {
          const slice = merged.slice(offset, offset + CHUNK_SAMPLES);
          offset += CHUNK_SAMPLES;
          const buf = slice.buffer;
          if (session.ready && ws.readyState === WebSocket.OPEN) {
            ws.send(buf);
          } else if (session.pendingChunks.length < 40) {
            session.pendingChunks.push(buf);
          }
        }
        pcmCarry = merged.slice(offset);
      };

      source.connect(processor);
      processor.connect(muteGain);
      muteGain.connect(audioCtx.destination);

      ws.onmessage = event => {
        if (active.current !== session || typeof event.data !== "string") return;
        let msg: { type?: string; text?: string; message?: string };
        try {
          msg = JSON.parse(event.data);
        } catch {
          return;
        }
        if (msg.type === "ready") {
          session.ready = true;
          for (const buf of session.pendingChunks) {
            if (ws.readyState === WebSocket.OPEN) ws.send(buf);
          }
          session.pendingChunks = [];
          const startedAt = Date.now();
          setPhase("recording");
          setHint("实时识别中，边说边出字，再点停止结束");
          session.tick = setInterval(() => {
            setElapsedSeconds(Math.min(MAX_RECORDING_SECONDS, Math.floor((Date.now() - startedAt) / 1000)));
          }, 500);
          session.timer = setTimeout(stop, MAX_RECORDING_SECONDS * 1000);
          return;
        }
        if (msg.type === "partial") {
          session.partial = msg.text || "";
          const combined = (session.committed + session.partial).trim();
          if (combined) callback.current(combined);
          return;
        }
        if (msg.type === "final") {
          const t = msg.text || "";
          session.committed += t;
          session.partial = "";
          const combined = session.committed.trim();
          if (combined) callback.current(combined);
          return;
        }
        if (msg.type === "replace") {
          const refined = (msg.text || "").trim();
          if (refined) {
            session.committed = refined;
            session.partial = "";
            callback.current(refined);
          }
          return;
        }
        if (msg.type === "done") {
          const finalText = (session.committed + session.partial).trim();
          if (finalText) callback.current(finalText);
          finish(finalText ? "文字已实时填入，请确认后发送" : "未识别到语音内容，请重试");
          return;
        }
        if (msg.type === "error") {
          finish(msg.message || "语音识别失败，请重试或改用文字输入");
        }
      };

      ws.onerror = () => {
        finish("语音服务连接失败，请检查网络或百炼 API Key 配置");
      };

      ws.onclose = () => {
        if (active.current !== session) return;
        const finalText = (session.committed + session.partial).trim();
        if (session.stopping) {
          finish(finalText ? "文字已实时填入，请确认后发送" : "未识别到语音内容，请重试");
        } else if (!session.ready) {
          finish("语音识别连接中断，请检查百炼 API Key 配置后重试");
        } else {
          finish(finalText ? "识别已结束，请确认文字后发送" : "语音连接已断开");
        }
      };
    } catch (cause) {
      const name = cause instanceof DOMException ? cause.name : "";
      finish(
        name === "NotAllowedError" || name === "PermissionDeniedError"
          ? "麦克风权限被拒绝，请在浏览器地址栏允许后重试"
          : "无法开始录音，请检查麦克风或更换浏览器"
      );
    }
  }, [stop]);

  useEffect(() => () => {
    const session = active.current;
    active.current = null;
    if (session) release(session);
  }, []);

  return {
    phase,
    hint,
    elapsedSeconds,
    canRetry: false,
    retry: start,
    start,
    stop,
    cancel,
    clearHint: () => setHint(""),
  };
}
