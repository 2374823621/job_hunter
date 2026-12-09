import json
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import logging
from typing import Any, Callable, Iterator, Optional, Protocol

logger = logging.getLogger(__name__)
_TOOL_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="llm-tool")

from openai import OpenAI

from app.config import settings
from app.observability.metrics import metrics_registry
from app.services.llm.manager import estimate_cost
from app.services.llm_alert import maybe_alert_llm_failure

_client: OpenAI | None = None

UsageCallback = Callable[[str, str, int, int, float], None]  # provider, model, in, out, cost_yuan


class LlmPort(Protocol):
    def chat_json(self, system: str, user: str) -> dict: ...
    def chat_json_many(self, calls: list[tuple[str, str]]) -> list[dict]: ...
    def chat_text(self, system: str, user: str) -> str: ...
    def chat_stream(self, system: str, user: str) -> Iterator[str]: ...


def get_openai_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            timeout=60,
            max_retries=0,
        )
    return _client


def _new_client(base_url: str, api_key: str) -> OpenAI:
    # SDK 要求非空凭据；无鉴权兼容服务使用无敏感信息的占位值。
    # 禁用 SDK 内部自动重试，避免与 chat_json 外层重试叠加成 3x3=9 次长耗时阻塞。
    return OpenAI(api_key=api_key or "local-no-auth", base_url=base_url, timeout=90, max_retries=0)


class OpenAiLlm:
    """多 provider 适配器：chat_json/chat_json_many/chat_text/chat_stream + usage 记录。

    provider 参数决定 base_url/model/api_key；on_usage 回调用于用量统计。
    """

    def __init__(
        self,
        client: OpenAI | None = None,
        *,
        provider: str = "deepseek",
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        input_price_per_m: float = 1.0,
        output_price_per_m: float = 2.0,
        on_usage: UsageCallback | None = None,
        used_platform_key: bool = False,
    ) -> None:
        self.provider = provider
        self.model = model or settings.deepseek_model
        self._input_price = input_price_per_m
        self._output_price = output_price_per_m
        self.on_usage = on_usage
        if client is not None:
            self._client = client
        elif base_url is not None and api_key is not None:
            self._client = _new_client(base_url, api_key)
        else:
            self._client = get_openai_client()
        # 未显式传入自定义 Key 时走系统默认客户端，视为平台 Key
        self._used_platform_key = used_platform_key if (base_url is not None and api_key is not None) else True

    def _record(self, usage) -> None:
        if not usage or not self.on_usage:
            return
        inp = getattr(usage, "prompt_tokens", 0) or 0
        out = getattr(usage, "completion_tokens", 0) or 0
        cost = estimate_cost(inp, out, self._input_price, self._output_price)
        self.on_usage(self.provider, self.model, inp, out, cost)

    def _record_llm_metric(self, duration_ms: float, *, error: bool = False) -> None:
        metrics_registry.record_llm(
            error=error, duration_ms=duration_ms, model=self.model
        )

    def _on_llm_error(self, exc: Exception) -> None:
        try:
            maybe_alert_llm_failure(
                exc,
                provider=self.provider,
                model=self.model,
                used_platform_key=self._used_platform_key,
            )
        except Exception:
            pass

    def chat_json(
        self,
        system: str,
        user: str,
        *,
        max_retries: int = 2,
        timeout: float | None = None,
    ) -> dict:
        last_err: Exception | None = None
        for _ in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "response_format": {"type": "json_object"},
                    # 规划/追问需一定多样性；过高易破坏 JSON 稳定
                    "temperature": 0.5,
                }
                if timeout is not None:
                    kwargs["timeout"] = timeout
                resp = self._client.chat.completions.create(**kwargs)
                self._record(resp.usage)
                parsed = _parse_json(resp.choices[0].message.content or "")
                self._record_llm_metric((time.perf_counter() - t0) * 1000)
                return parsed
            except Exception as e:  # noqa: BLE001
                self._record_llm_metric((time.perf_counter() - t0) * 1000, error=True)
                self._on_llm_error(e)
                last_err = e
        raise last_err  # type: ignore[misc]

    def chat_json_many(self, calls: list[tuple[str, str]]) -> list[dict]:
        if not calls:
            return []
        with ThreadPoolExecutor(max_workers=min(len(calls), 4)) as pool:
            futures = [pool.submit(self.chat_json, s, u) for s, u in calls]
            return [f.result() for f in futures]

    def chat_text(self, system: str, user: str) -> str:
        t0 = time.perf_counter()
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.7,
            )
            self._record(resp.usage)
            self._record_llm_metric((time.perf_counter() - t0) * 1000)
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            self._record_llm_metric((time.perf_counter() - t0) * 1000, error=True)
            self._on_llm_error(e)
            raise

    def chat_stream(self, system: str, user: str) -> Iterator[str]:
        t0 = time.perf_counter()
        err = False
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.7,
                stream=True,
                stream_options={"include_usage": True},
            )
            for chunk in resp:
                if chunk.usage:
                    self._record(chunk.usage)
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as e:
            err = True
            self._on_llm_error(e)
            raise
        finally:
            self._record_llm_metric((time.perf_counter() - t0) * 1000, error=err)

    def _run_tool_loop(
        self,
        system: str,
        user: str,
        *,
        tools: list[dict[str, Any]],
        tool_handlers: dict[str, Callable[..., Any]],
        expect_json: bool = True,
        max_tool_rounds: int = 2,
        max_tool_calls: int = 3,
        tool_timeout_s: float = 8.0,
        temperature: float = 0.5,
        extra_messages: list[dict[str, Any]] | None = None,
    ) -> tuple[Any, list[dict[str, Any]]]:
        """Execute a real OpenAI-protocol tool-calling loop with strict allowlist & fallback."""
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        if extra_messages:
            messages.extend(extra_messages)
        messages.append({"role": "user", "content": user})

        trace: list[dict[str, Any]] = []
        total_calls = 0

        for round_idx in range(max_tool_rounds + 1):
            t0 = time.perf_counter()
            allow_tools_now = bool(tools) and round_idx < max_tool_rounds and total_calls < max_tool_calls
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
            }
            if allow_tools_now:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            elif expect_json:
                kwargs["response_format"] = {"type": "json_object"}

            try:
                resp = self._client.chat.completions.create(**kwargs)
                self._record(resp.usage)
                self._record_llm_metric((time.perf_counter() - t0) * 1000)
            except Exception as exc:  # noqa: BLE001
                self._record_llm_metric((time.perf_counter() - t0) * 1000, error=True)
                if allow_tools_now:
                    logger.warning(
                        "llm tool_calling failed/unsupported provider=%s model=%s err=%s; falling back",
                        self.provider,
                        self.model,
                        str(exc)[:200],
                    )
                    trace.append(
                        {
                            "tool_name": "__protocol__",
                            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                            "result_count": 0,
                            "ok": False,
                            "adopted": False,
                            "error": f"tool_protocol_fallback:{str(exc)[:160]}",
                        }
                    )
                    if expect_json:
                        return self.chat_json(system, user), trace
                    return self.chat_text(system, user), trace
                self._on_llm_error(exc)
                raise

            msg = resp.choices[0].message
            raw_tool_calls = getattr(msg, "tool_calls", None) or []
            if raw_tool_calls and allow_tools_now:
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments or "{}",
                            },
                        }
                        for tc in raw_tool_calls
                    ],
                }
                messages.append(assistant_msg)
                for tc in raw_tool_calls:
                    t_tool0 = time.perf_counter()
                    t_name = str(getattr(tc.function, "name", "") or "")
                    t_args_raw = str(getattr(tc.function, "arguments", "") or "{}")
                    if total_calls >= max_tool_calls:
                        out_obj: Any = {"error": "max_tool_calls_exceeded"}
                        trace.append(
                            {
                                "tool_name": t_name,
                                "duration_ms": 0.0,
                                "result_count": 0,
                                "ok": False,
                                "adopted": False,
                                "error": "max_tool_calls_exceeded",
                            }
                        )
                    elif t_name not in tool_handlers:
                        out_obj = {"error": f"tool_not_allowed:{t_name}"}
                        trace.append(
                            {
                                "tool_name": t_name,
                                "duration_ms": 0.0,
                                "result_count": 0,
                                "ok": False,
                                "adopted": False,
                                "error": "tool_not_allowed",
                            }
                        )
                    else:
                        total_calls += 1
                        try:
                            parsed_args = json.loads(t_args_raw) if t_args_raw.strip() else {}
                            if not isinstance(parsed_args, dict):
                                parsed_args = {}
                        except json.JSONDecodeError:
                            parsed_args = {}
                        fut = _TOOL_EXECUTOR.submit(tool_handlers[t_name], **parsed_args)
                        try:
                            out_obj = fut.result(timeout=tool_timeout_s)
                            dur_ms = round((time.perf_counter() - t_tool0) * 1000, 2)
                            rcount = _count_tool_results(out_obj)
                            ok_flag = not (isinstance(out_obj, dict) and out_obj.get("error"))
                            trace.append(
                                {
                                    "tool_name": t_name,
                                    "duration_ms": dur_ms,
                                    "result_count": rcount,
                                    "ok": ok_flag,
                                    "adopted": False,
                                    "error": str(out_obj.get("error")) if isinstance(out_obj, dict) and out_obj.get("error") else "",
                                }
                            )
                            logger.info(
                                "llm_tool_call tool=%s duration_ms=%.2f result_count=%d ok=%s",
                                t_name,
                                dur_ms,
                                rcount,
                                ok_flag,
                            )
                        except FuturesTimeoutError:
                            fut.cancel()
                            dur_ms = round((time.perf_counter() - t_tool0) * 1000, 2)
                            out_obj = {"error": "tool_timeout"}
                            trace.append(
                                {
                                    "tool_name": t_name,
                                    "duration_ms": dur_ms,
                                    "result_count": 0,
                                    "ok": False,
                                    "adopted": False,
                                    "error": "tool_timeout",
                                }
                            )
                            logger.warning("llm_tool_call timeout tool=%s duration_ms=%.2f", t_name, dur_ms)
                        except Exception as exc:  # noqa: BLE001
                            dur_ms = round((time.perf_counter() - t_tool0) * 1000, 2)
                            out_obj = {"error": f"tool_failed:{str(exc)[:160]}"}
                            trace.append(
                                {
                                    "tool_name": t_name,
                                    "duration_ms": dur_ms,
                                    "result_count": 0,
                                    "ok": False,
                                    "adopted": False,
                                    "error": str(exc)[:160],
                                }
                            )
                            logger.warning("llm_tool_call failed tool=%s err=%s", t_name, str(exc)[:160])

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(out_obj, ensure_ascii=False, default=str)[:8000],
                        }
                    )
                continue

            content = (msg.content or "").strip()
            if expect_json:
                try:
                    return _parse_json(content), trace
                except Exception:  # noqa: BLE001
                    # Ask once more strictly for JSON if the final tool-round reply wasn't clean JSON.
                    if round_idx < max_tool_rounds:
                        messages.append({"role": "assistant", "content": content})
                        messages.append({"role": "user", "content": "请严格只输出要求的 JSON 对象，不要附带额外解释。"})
                        continue
                    return self.chat_json(system, user), trace
            return content, trace

        # Exhausted rounds: force final non-tool completion
        if expect_json:
            return self.chat_json(system, user), trace
        return self.chat_text(system, user), trace

    def chat_json_with_tools(
        self,
        system: str,
        user: str,
        *,
        tools: list[dict[str, Any]],
        tool_handlers: dict[str, Callable[..., Any]],
        max_tool_rounds: int = 2,
        max_tool_calls: int = 3,
        tool_timeout_s: float = 8.0,
    ) -> tuple[dict, list[dict[str, Any]]]:
        return self._run_tool_loop(
            system,
            user,
            tools=tools,
            tool_handlers=tool_handlers,
            expect_json=True,
            max_tool_rounds=max_tool_rounds,
            max_tool_calls=max_tool_calls,
            tool_timeout_s=tool_timeout_s,
            temperature=0.5,
        )

    def chat_text_with_tools(
        self,
        system: str,
        user: str,
        *,
        tools: list[dict[str, Any]],
        tool_handlers: dict[str, Callable[..., Any]],
        max_tool_rounds: int = 2,
        max_tool_calls: int = 4,
        tool_timeout_s: float = 8.0,
        extra_messages: list[dict[str, Any]] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        return self._run_tool_loop(
            system,
            user,
            tools=tools,
            tool_handlers=tool_handlers,
            expect_json=False,
            max_tool_rounds=max_tool_rounds,
            max_tool_calls=max_tool_calls,
            tool_timeout_s=tool_timeout_s,
            temperature=0.4,
            extra_messages=extra_messages,
        )


class StreamingLlm:
    """装饰 LlmPort：chat_text 逐 token 转发给 on_token（SSE 用），其余方法原样透传。

    引擎逻辑不变，只换 llm 实现即可把面试官消息流式推给客户端。
    """

    def __init__(self, inner: LlmPort, on_token: Callable[[str], None]) -> None:
        self._inner = inner
        self._on_token = on_token

    def chat_json(self, system: str, user: str, **kwargs) -> dict:
        return self._inner.chat_json(system, user, **kwargs)

    def chat_json_many(self, calls: list[tuple[str, str]]) -> list[dict]:
        return self._inner.chat_json_many(calls)

    def chat_text(self, system: str, user: str) -> str:
        parts: list[str] = []
        for token in self._inner.chat_stream(system, user):
            parts.append(token)
            self._on_token(token)
        return "".join(parts).strip()

    def chat_stream(self, system: str, user: str) -> Iterator[str]:
        yield from self._inner.chat_stream(system, user)

    def chat_json_with_tools(
        self,
        system: str,
        user: str,
        *,
        tools: list[dict[str, Any]],
        tool_handlers: dict[str, Callable[..., Any]],
        max_tool_rounds: int = 2,
        max_tool_calls: int = 3,
        tool_timeout_s: float = 8.0,
    ) -> tuple[dict, list[dict[str, Any]]]:
        if hasattr(self._inner, "chat_json_with_tools"):
            return self._inner.chat_json_with_tools(
                system,
                user,
                tools=tools,
                tool_handlers=tool_handlers,
                max_tool_rounds=max_tool_rounds,
                max_tool_calls=max_tool_calls,
                tool_timeout_s=tool_timeout_s,
            )
        return self._inner.chat_json(system, user), []

    def chat_text_with_tools(
        self,
        system: str,
        user: str,
        *,
        tools: list[dict[str, Any]],
        tool_handlers: dict[str, Callable[..., Any]],
        max_tool_rounds: int = 2,
        max_tool_calls: int = 4,
        tool_timeout_s: float = 8.0,
        extra_messages: list[dict[str, Any]] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        if hasattr(self._inner, "chat_text_with_tools"):
            return self._inner.chat_text_with_tools(
                system,
                user,
                tools=tools,
                tool_handlers=tool_handlers,
                max_tool_rounds=max_tool_rounds,
                max_tool_calls=max_tool_calls,
                tool_timeout_s=tool_timeout_s,
                extra_messages=extra_messages,
            )
        return self._inner.chat_text(system, user), []

    def emit_tokens(self, text: str) -> None:
        """将已生成的面试官话术分片推给客户端（八股/追问等非 chat_text 路径）。"""
        if not text:
            return
        step = 2
        for i in range(0, len(text), step):
            self._on_token(text[i : i + step])


def _count_tool_results(out_obj: Any) -> int:
    if isinstance(out_obj, list):
        return len(out_obj)
    if isinstance(out_obj, dict):
        if out_obj.get("error"):
            return 0
        for key in ("items", "candidates", "records", "recommendations", "results"):
            if isinstance(out_obj.get(key), list):
                return len(out_obj[key])
        return 1
    return 0


def invoke_llm_json_with_tools(
    llm: Any,
    system: str,
    user: str,
    *,
    tools: list[dict[str, Any]],
    tool_handlers: dict[str, Callable[..., Any]],
    max_tool_rounds: int = 2,
    max_tool_calls: int = 3,
    tool_timeout_s: float = 8.0,
) -> tuple[dict, list[dict[str, Any]]]:
    """Call provider tool-calling JSON API when supported; gracefully fall back otherwise."""
    if tools and tool_handlers and hasattr(llm, "chat_json_with_tools"):
        try:
            return llm.chat_json_with_tools(
                system,
                user,
                tools=tools,
                tool_handlers=tool_handlers,
                max_tool_rounds=max_tool_rounds,
                max_tool_calls=max_tool_calls,
                tool_timeout_s=tool_timeout_s,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("invoke_llm_json_with_tools failed err=%s; falling back to chat_json", str(exc)[:200])
            fallback = llm.chat_json(system, user)
            return fallback, [
                {
                    "tool_name": "__protocol__",
                    "duration_ms": 0.0,
                    "result_count": 0,
                    "ok": False,
                    "adopted": False,
                    "error": f"tool_loop_fallback:{str(exc)[:160]}",
                }
            ]
    return llm.chat_json(system, user), []


def invoke_llm_text_with_tools(
    llm: Any,
    system: str,
    user: str,
    *,
    tools: list[dict[str, Any]],
    tool_handlers: dict[str, Callable[..., Any]],
    max_tool_rounds: int = 2,
    max_tool_calls: int = 4,
    tool_timeout_s: float = 8.0,
    extra_messages: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Call provider tool-calling text API when supported; gracefully fall back otherwise."""
    if tools and tool_handlers and hasattr(llm, "chat_text_with_tools"):
        try:
            return llm.chat_text_with_tools(
                system,
                user,
                tools=tools,
                tool_handlers=tool_handlers,
                max_tool_rounds=max_tool_rounds,
                max_tool_calls=max_tool_calls,
                tool_timeout_s=tool_timeout_s,
                extra_messages=extra_messages,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("invoke_llm_text_with_tools failed err=%s; falling back to chat_text", str(exc)[:200])
            return llm.chat_text(system, user), [
                {
                    "tool_name": "__protocol__",
                    "duration_ms": 0.0,
                    "result_count": 0,
                    "ok": False,
                    "adopted": False,
                    "error": f"tool_loop_fallback:{str(exc)[:160]}",
                }
            ]
    return llm.chat_text(system, user), []


def _extract_json_object(content: str) -> str | None:
    start = content.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for i, ch in enumerate(content[start:], start):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return content[start : i + 1]
    return None


def _loads_json_object(blob: str) -> dict:
    try:
        out = json.loads(blob)
        if isinstance(out, dict):
            return out
    except json.JSONDecodeError:
        pass
    relaxed = re.sub(r",(\s*[}\]])", r"\1", blob)
    out = json.loads(relaxed)
    if not isinstance(out, dict):
        raise ValueError("LLM JSON 根节点不是对象")
    return out


def _parse_json(content: str) -> dict:
    content = content.strip()
    try:
        out = json.loads(content)
        if isinstance(out, dict):
            return out
    except json.JSONDecodeError:
        pass
    blob = _extract_json_object(content)
    if blob:
        try:
            return _loads_json_object(blob)
        except (json.JSONDecodeError, ValueError):
            pass
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if m:
        return _loads_json_object(m.group(0))
    raise ValueError(f"LLM 输出不是有效 JSON: {content[:200]}")


class UsageSink:
    """用法：UsageSink(session_id, user_id, db) → 构造 OpenAiLlm 时传 on_usage=sink.record"""

    def __init__(
        self,
        user_id: int,
        session_id: int | None,
        db,
        *,
        used_platform_key: bool = False,
    ) -> None:
        self._user_id = user_id
        self._session_id = session_id
        self._db = db
        self._used_platform_key = 1 if used_platform_key else 0
        self._lock = threading.Lock()

    def record(self, provider: str, model: str, inp: int, out: int, cost: float) -> None:
        with self._lock:
            self._add_usage(provider, model, inp, out, cost)

    def _add_usage(self, provider, model, inp, out, cost):
        from app.models.llm_usage import LLMUsage

        self._db.add(
            LLMUsage(
                user_id=self._user_id,
                session_id=self._session_id,
                provider=provider,
                model=model,
                input_tokens=inp,
                output_tokens=out,
                cost_yuan=cost,
                used_platform_key=self._used_platform_key,
            )
        )
