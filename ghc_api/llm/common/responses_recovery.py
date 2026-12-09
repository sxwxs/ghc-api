"""Responses API recovery: early stream-failure retries and encrypted-content cleanup."""

import json
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import requests


# Guard against pathological nesting while scanning arbitrary client payloads.
_MAX_ENCRYPTED_SCAN_DEPTH = 32


_TOOL_CALL_ITEM_TYPES = frozenset({
    "function_call",
    "custom_tool_call",
    "computer_call",
    "local_shell_call",
})


_TOOL_OUTPUT_ITEM_TYPES = frozenset({
    "function_call_output",
    "custom_tool_call_output",
    "computer_call_output",
    "local_shell_call_output",
})


_REMOVED_TOOL_OUTPUT_PLACEHOLDER = (
    "[ghc-api] tool output omitted: encrypted content could not be decrypted upstream"
)


def is_encrypted_content_parse_error(status_code: int, response_text: str) -> bool:
    """Check if the error indicates encrypted content cannot be decrypted or parsed"""
    if status_code != 400:
        return False

    try:
        error = json.loads(response_text).get("error", {})
    except (AttributeError, json.JSONDecodeError, TypeError):
        return False

    return is_encrypted_content_error(error)


def is_encrypted_content_error(error: Any) -> bool:
    """Match the upstream error object shared by HTTP and SSE failures."""
    if not isinstance(error, dict) or error.get("code") != "invalid_request_body":
        return False

    message = error.get("message", "")
    if not isinstance(message, str):
        return False

    normalized = message.lower()
    return (
        (
            normalized.startswith("the encrypted content ")
            and normalized.endswith(
                " could not be verified. reason: encrypted content could not be decrypted or parsed."
            )
        )
        or normalized == "encrypted function output content could not be decrypted or decoded."
    )


def _contains_encrypted_content(value: Any, depth: int = 0) -> bool:
    if depth > _MAX_ENCRYPTED_SCAN_DEPTH:
        return False
    if isinstance(value, dict):
        if "encrypted_content" in value:
            return True
        return any(_contains_encrypted_content(child, depth + 1) for child in value.values())
    if isinstance(value, list):
        return any(_contains_encrypted_content(child, depth + 1) for child in value)
    return False


def _strip_encrypted_content(value: Any, depth: int = 0) -> Tuple[Any, bool]:
    """Remove encrypted payloads while keeping the surrounding item structure intact."""
    if depth > _MAX_ENCRYPTED_SCAN_DEPTH:
        return value, False

    if isinstance(value, dict):
        changed = "encrypted_content" in value
        result = {}
        for key, child in value.items():
            if key == "encrypted_content":
                continue
            new_child, child_changed = _strip_encrypted_content(child, depth + 1)
            changed = changed or child_changed
            result[key] = new_child
        return result, changed

    if isinstance(value, list):
        changed = False
        result = []
        for element in value:
            # A content block that carries encrypted data is meaningless once the
            # payload is gone, so drop the block rather than leaving a husk behind.
            if isinstance(element, dict) and _contains_encrypted_content(element, depth + 1):
                changed = True
                continue
            new_element, element_changed = _strip_encrypted_content(element, depth + 1)
            changed = changed or element_changed
            result.append(new_element)
        return result, changed

    return value, False


def _ensure_tool_output_present(item: Dict[str, Any]) -> Dict[str, Any]:
    """Keep a tool output item structurally valid after its content was stripped."""
    output = item.get("output")
    if isinstance(output, list):
        if not output:
            item["output"] = [{"type": "output_text", "text": _REMOVED_TOOL_OUTPUT_PLACEHOLDER}]
    elif isinstance(output, str):
        if not output.strip():
            item["output"] = _REMOVED_TOOL_OUTPUT_PLACEHOLDER
    elif output is None:
        item["output"] = _REMOVED_TOOL_OUTPUT_PLACEHOLDER
    return item


def remove_encrypted_content_items(request_input: Any) -> Tuple[Any, int]:
    """Strip encrypted content from Responses input, preserving tool-call pairing.

    Encrypted data appears either directly on a reasoning item or nested inside tool
    output content blocks. Dropping a whole ``function_call_output`` would orphan its
    ``function_call`` and make the retry fail with "No tool output found for function
    call", so tool outputs are sanitized in place (with a placeholder body) instead of
    being deleted. Any other item carrying encrypted content is removed outright, and
    if a tool *call* itself has to go, its paired output is removed with it.

    Returns the cleaned input and the number of items that were removed or rewritten.
    """
    if not isinstance(request_input, list):
        return request_input, 0

    cleaned_input: List[Any] = []
    changed_count = 0
    dropped_call_ids = set()

    for item in request_input:
        if not isinstance(item, dict) or not _contains_encrypted_content(item):
            cleaned_input.append(item)
            continue

        item_type = item.get("type")
        if item_type in _TOOL_OUTPUT_ITEM_TYPES:
            sanitized, _ = _strip_encrypted_content(item)
            cleaned_input.append(_ensure_tool_output_present(sanitized))
            changed_count += 1
            continue

        changed_count += 1
        if item_type in _TOOL_CALL_ITEM_TYPES:
            call_id = item.get("call_id") or item.get("id")
            if isinstance(call_id, str):
                dropped_call_ids.add(call_id)

    if dropped_call_ids:
        paired: List[Any] = []
        for item in cleaned_input:
            if (
                isinstance(item, dict)
                and item.get("type") in _TOOL_OUTPUT_ITEM_TYPES
                and item.get("call_id") in dropped_call_ids
            ):
                changed_count += 1
                continue
            paired.append(item)
        cleaned_input = paired

    return cleaned_input, changed_count


class RetryingResponsesResponse:
    """Replay a Responses request when it fails before producing output.

    Copilot occasionally returns a successful HTTP response whose SSE body is
    just ``response.created`` followed by ``response.failed``. Buffer only that
    non-output preamble so a fresh attempt can replace it transparently. Once
    any substantive event is seen, lines pass through immediately and retries
    are disabled so text and tool calls cannot be duplicated.

    An optional error_response_factory can recover a specific upstream error
    independently of the transient retry budget. It must bound its own retries.
    Keep a trailing error diagnostic with the failed preamble so invalid input
    is never blindly retried, and the original error survives failed recovery.
    """

    _PRE_OUTPUT_EVENTS = {
        "response.created",
        "response.in_progress",
        "response.queued",
    }
    _INVALID_REQUEST_CODES = ("invalid_request_body", "invalid_request_error")
    _MAX_BUFFERED_BYTES = 256 * 1024

    def __init__(
        self,
        response: requests.Response,
        response_factory: Callable[[], requests.Response],
        max_retries: int,
        request_id: str,
        error_response_factory: Optional[Callable[[Dict], Optional[requests.Response]]] = None,
    ) -> None:
        self._response = response
        self._response_factory = response_factory
        self._max_retries = max(0, max_retries)
        self._request_id = request_id
        self._error_response_factory = error_response_factory
        self._lock = threading.Lock()
        self._closed = False

        # SSEStreamHandler reads these attributes before iterating. ``text`` is a
        # property on purpose: on a ``stream=True`` response ``Response.text``
        # goes through ``Response.content``, which drains the socket and blocks
        # until upstream is done. Reading it here would turn every streaming
        # request into a buffered one.
        self.status_code = response.status_code
        self.ok = response.ok

    @property
    def text(self) -> str:
        with self._lock:
            response = self._response
        return response.text

    def _current_response(self):
        with self._lock:
            if self._closed:
                return None
            return self._response

    def _replace_response(self, expected, replacement) -> bool:
        with self._lock:
            if self._closed or self._response is not expected:
                accepted = False
            else:
                self._response = replacement
                accepted = True

        if accepted:
            expected.close()
        else:
            replacement.close()
        return accepted

    @staticmethod
    def _event(line) -> Optional[Dict]:
        if isinstance(line, bytes):
            try:
                line = line.decode("utf-8")
            except UnicodeDecodeError:
                return None
        if not isinstance(line, str) or not line.startswith("data:"):
            return None
        data = line[5:].lstrip(" ")
        if data == "[DONE]":
            return {"type": "response.done"}
        try:
            event = json.loads(data)
        except (json.JSONDecodeError, TypeError):
            # A malformed data payload is still downstream-visible output and
            # therefore commits the stream; represent it as an unknown event.
            return {}
        return event if isinstance(event, dict) else {}

    @staticmethod
    def _error_payload(event: Dict) -> Dict:
        """Return the error object of a standalone ``error`` event.

        The API reference documents a flat event, but the live service wraps
        the error in a nested ``error`` object instead. Both shapes occur in
        practice, which is why ``anthropic_error_from_responses`` has unwrapped
        them the same way since the Anthropic bridge shipped. Matching only the
        flat shape here would silently skip recovery on the nested one.
        """
        nested = event.get("error")
        return nested if isinstance(nested, dict) else event

    def _recover_from_http_error(self, response) -> Optional[requests.Response]:
        """Offer error recovery a replay that upstream rejected in HTTP form.

        The same rejection arrives either as a pre-output SSE failure or as an
        HTTP 4xx, and the two can interleave across attempts. Dropping the HTTP
        body here would leave recovery unattempted and send the client the
        earlier, diagnostic-free ``response.failed`` instead.
        """
        if self._error_response_factory is None:
            return None
        try:
            error = response.json().get("error")
        except (AttributeError, TypeError, ValueError):
            return None
        if not isinstance(error, dict):
            return None
        try:
            return self._error_response_factory(error)
        except Exception as exc:
            print(
                f"[Stream Responses] Error recovery failed for request "
                f"{self._request_id}: {type(exc).__name__}: {exc}"
            )
            return None

    def iter_lines(self) -> Iterator[bytes]:
        retries = 0

        while True:
            response = self._current_response()
            if response is None:
                return
            lines = iter(response.iter_lines())
            buffered = []
            buffered_bytes = 0
            output_started = False
            early_failure = False
            terminal_error = False
            error = None

            while True:
                try:
                    line = next(lines)
                except StopIteration:
                    break
                except requests.exceptions.RequestException:
                    if not early_failure:
                        raise
                    # A broken connection while reading the optional diagnostic
                    # must not discard the terminal failure already received.
                    # Mid-stream breaks usually surface as ChunkedEncodingError
                    # rather than ConnectionError, so catch the common base.
                    lines = iter(())
                    break
                if self._current_response() is None:
                    return
                if output_started:
                    yield line
                    continue

                buffered.append(line)
                buffered_bytes += len(line) + 1
                event = self._event(line)
                event_type = event.get("type", "") if event is not None else None
                # Bound the preamble, including comments/diagnostics after a
                # failure. Once anything is forwarded it cannot be replaced.
                if buffered_bytes > self._MAX_BUFFERED_BYTES:
                    output_started = True
                    early_failure = False
                    yield from buffered
                    buffered.clear()
                    continue
                if event_type == "error":
                    error = self._error_payload(event)
                    terminal_error = True
                    break
                if early_failure:
                    # Copilot can put error=null on response.failed and send
                    # the actual rejection in a following standalone error.
                    # Read that diagnostic before deciding to replay history.
                    if event_type is None:
                        continue
                    if event_type == "response.done":
                        break
                    # Unexpected content after failure must remain visible.
                    early_failure = False
                    output_started = True
                    yield from buffered
                    buffered.clear()
                    continue
                if event_type == "response.failed":
                    failed = event.get("response") or {}
                    if isinstance(failed, dict) and not failed.get("output"):
                        early_failure = True
                        error = failed.get("error")
                        if isinstance(error, dict) and error:
                            break
                        continue
                if event_type is not None and event_type not in self._PRE_OUTPUT_EVENTS:
                    output_started = True
                    yield from buffered
                    buffered.clear()

            retry_response = None
            if self._current_response() is None:
                return
            if isinstance(error, dict) and self._error_response_factory is not None:
                try:
                    retry_response = self._error_response_factory(error)
                except Exception as exc:
                    # Recovery is best effort. A transport failure or a failed
                    # token refresh (RuntimeError) must not discard the buffered
                    # upstream diagnostic, which is the more useful answer --
                    # and token trouble is exactly what triggers this path.
                    print(
                        f"[Stream Responses] Error recovery failed for request "
                        f"{self._request_id}: {type(exc).__name__}: {exc}"
                    )
                    retry_response = None

            invalid_request = (
                isinstance(error, dict)
                and (
                    error.get("code") in self._INVALID_REQUEST_CODES
                    or error.get("type") in self._INVALID_REQUEST_CODES
                )
            )
            # A diagnostic means upstream stated a reason, so replaying the same
            # input mostly burns quota on a request that cannot succeed; only an
            # unexplained failure (``error: null`` and no diagnostic) is replayed.
            generic_retry = (
                retry_response is None and early_failure and not terminal_error
                and not invalid_request and retries < self._max_retries
            )
            if generic_retry:
                try:
                    retry_response = self._response_factory()
                except Exception as exc:
                    # The original response.failed is more useful to the
                    # downstream client than replacing it with an empty 504.
                    print(
                        f"[Stream Responses] Early-failure retry failed for request "
                        f"{self._request_id}: {type(exc).__name__}: {exc}"
                    )
                    retry_response = None

                if retry_response is not None and not retry_response.ok:
                    recovered = self._recover_from_http_error(retry_response)
                    if recovered is not None:
                        retry_response.close()
                        retry_response = recovered
                        # Recovery has its own one-shot budget; this attempt
                        # must not be charged to the connection retries.
                        generic_retry = False

            if retry_response is not None and retry_response.ok:
                if not self._replace_response(response, retry_response):
                    return
                if generic_retry:
                    retries += 1
                    print(
                        f"[Stream Responses] Retrying request {self._request_id} "
                        f"after an early stream failure ({retries}/{self._max_retries})"
                    )
                continue

            # The retry could not establish a valid SSE stream. Preserve the
            # original failure and diagnostic for the downstream client.
            if retry_response is not None:
                retry_response.close()

            yield from buffered
            if early_failure or terminal_error:
                # Preserve any sentinel or diagnostic lines following the
                # terminal failure on the final attempt.
                yield from lines
            return

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            response = self._response
        response.close()
