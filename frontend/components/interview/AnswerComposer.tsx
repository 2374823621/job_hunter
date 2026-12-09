"use client";

import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";

import { IconSend } from "@/components/ui";
import { MAX_RECORDING_SECONDS, useRecordedTranscription } from "@/hooks/useRecordedTranscription";
import { canUseMicrophone, micBlockedMessage } from "@/lib/mic";
import { appendSpeechDraft } from "@/lib/speech-draft";

export type AnswerComposerHandle = { focus: () => void };

type Props = {
  value: string;
  onChange: (text: string) => void;
  onSend: () => void;
  disabled?: boolean;
  sending?: boolean;
  voiceEnabled?: boolean;
  sessionId?: string | number;
};

const ERROR_HINT = /失败|拒绝|超时|无法|不支持|为空|超过|不可用|未识别|没有识别/;

const AnswerComposer = forwardRef<AnswerComposerHandle, Props>(function AnswerComposer(
  { value, onChange, onSend, disabled = false, sending = false, voiceEnabled = false, sessionId }, ref
) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const valueRef = useRef(value);
  valueRef.current = value;
  const speechBaseRef = useRef("");
  const [microphone, setMicrophone] = useState({ available: false, hint: "正在检查麦克风…" });
  const micAvailable = microphone.available;

  useEffect(() => {
    setMicrophone({ available: canUseMicrophone(), hint: micBlockedMessage() });
  }, []);

  useImperativeHandle(ref, () => ({ focus: () => textareaRef.current?.focus() }));

  function updateDraft(text: string) {
    valueRef.current = text;
    onChange(text);
  }

  const recording = useRecordedTranscription(
    text => updateDraft(appendSpeechDraft(speechBaseRef.current, text)),
    sessionId
  );
  const voiceBusy = recording.phase !== "idle";
  const canSend = !disabled && !sending && !voiceBusy && !!value.trim();
  const hintIsError = ERROR_HINT.test(recording.hint);

  useEffect(() => {
    if (disabled || sending || !voiceEnabled) recording.cancel();
  }, [disabled, sending, voiceEnabled, recording.cancel]);

  function toggleVoice() {
    if (
      disabled ||
      sending ||
      !micAvailable ||
      recording.phase === "requesting" ||
      recording.phase === "transcribing"
    ) {
      return;
    }
    if (recording.phase === "recording") {
      recording.stop();
      return;
    }
    speechBaseRef.current = valueRef.current;
    void recording.start();
  }

  const voiceLabel = recording.canRetry ? "重试转写" : {
    idle: "开始录音",
    requesting: "连接中…",
    recording: "停止录音",
    transcribing: "收尾中…",
  }[recording.phase];
  const elapsed = `${Math.floor(recording.elapsedSeconds / 60)}:${String(recording.elapsedSeconds % 60).padStart(2, "0")}`;
  const voiceHint = !micAvailable
    ? microphone.hint
    : recording.phase === "recording"
      ? "实时识别中，边说边出字，点击停止结束"
      : recording.phase === "requesting"
        ? "正在连接阿里云百炼实时语音…"
        : recording.phase === "transcribing"
          ? "正在完成最后一句识别…"
          : recording.hint || `最长 ${MAX_RECORDING_SECONDS / 60} 分钟，实时流式转文字`;

  return (
    <div
      className="answer-composer relative z-20 w-full rounded-2xl border border-zinc-200 bg-white p-3 shadow-sm dark:border-zinc-700 dark:bg-zinc-900"
      onMouseDown={event => {
        const el = event.target as HTMLElement;
        if (el.closest("button, textarea, a, input")) return;
        event.preventDefault();
        textareaRef.current?.focus();
      }}
    >
      <textarea
        ref={textareaRef}
        value={value}
        onChange={event => updateDraft(event.target.value)}
        onKeyDown={event => {
          if (event.nativeEvent.isComposing || event.keyCode === 229) return;
          if (event.key === "Enter" && (!event.shiftKey || event.ctrlKey || event.metaKey)) {
            event.preventDefault();
            if (canSend) onSend();
          }
        }}
        rows={3}
        disabled={disabled || sending}
        aria-label="回答输入框"
        placeholder={
          voiceEnabled
            ? "输入文字或录音作答，检查后发送"
            : "输入回答，Enter 发送"
        }
        className="answer-input relative z-10 w-full resize-none bg-white text-sm text-zinc-900 caret-zinc-900 outline-none placeholder:text-zinc-400 [transform:translateZ(0)] dark:bg-zinc-900 dark:text-zinc-50 dark:caret-zinc-50"
      />
      <div className="answer-toolbar mt-2 flex items-end justify-between gap-2">
        <div className="answer-tools flex flex-wrap items-center gap-2">
          {voiceEnabled ? (
            <>
              <button
                type="button"
                onClick={recording.canRetry ? recording.retry : toggleVoice}
                disabled={
                  disabled ||
                  sending ||
                  (!micAvailable && !recording.canRetry) ||
                  recording.phase === "requesting" ||
                  recording.phase === "transcribing"
                }
                className={`inline-flex min-h-9 shrink-0 items-center gap-1.5 rounded-lg px-3 text-sm font-medium text-white transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 disabled:opacity-50 ${
                  recording.phase === "recording"
                    ? "bg-red-700 hover:bg-red-800"
                    : "bg-sky-700 hover:bg-sky-800"
                }`}
                aria-pressed={recording.phase === "recording"}
              >
                {recording.canRetry ? (
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M3 12a9 9 0 1 1 2.6 6.4M3 5v7h7" />
                  </svg>
                ) : (
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                  {recording.phase === "recording"
                    ? <rect x="6" y="6" width="12" height="12" rx="2" />
                    : <path d="M12 14a3 3 0 0 0 3-3V6a3 3 0 1 0-6 0v5a3 3 0 0 0 3 3Zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.92V21h2v-3.08A7 7 0 0 0 19 11h-2Z" />}
                  </svg>
                )}
                {voiceLabel}
              </button>
              {voiceBusy || recording.canRetry ? (
                <button
                  type="button"
                  onClick={recording.cancel}
                  className="min-h-9 text-xs text-slate-700 underline-offset-4 hover:underline dark:text-slate-200"
                >
                  {recording.phase === "requesting" ? "取消" : "丢弃录音"}
                </button>
              ) : null}
              <span
                role="status"
                aria-live="polite"
                className={`basis-full text-xs ${hintIsError ? "text-red-700 dark:text-red-300" : "text-slate-700 dark:text-slate-200"}`}
              >
                {recording.phase === "recording" ? (
                  <span aria-hidden="true" className="mr-1.5 font-medium tabular-nums">{elapsed} / {MAX_RECORDING_SECONDS / 60}:00</span>
                ) : null}
                {voiceHint}
              </span>
            </>
          ) : null}
        </div>
        <button
          type="button"
          onClick={() => {
            if (canSend) onSend();
          }}
          disabled={!canSend}
          title={voiceBusy ? "请先停止语音，确认文字后再发送" : "发送回答"}
          className="answer-send inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-sky-600 px-4 py-2 text-sm font-medium text-white hover:bg-sky-500 disabled:opacity-40"
        >
          <IconSend className="h-4 w-4" />
          发送
        </button>
      </div>
    </div>
  );
});

export default AnswerComposer;
