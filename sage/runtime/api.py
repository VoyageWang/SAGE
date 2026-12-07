"""
API caller utilities for vision API inference.
"""

import os
import time
import random
import json
import copy
import re
import requests

from sage.settings import local_endpoint

# Error code classification: non-retryable (do not retry on these)
NON_RETRYABLE_STATUS_CODES = {400, 401, 403, 404}

# API configuration constants
def _env_int(names, default: int) -> int:
    for name in names:
        value = os.environ.get(name)
        if not value:
            continue
        try:
            return int(value)
        except ValueError:
            print(f"[API] Invalid {name}={value!r}; using default {default}")
            return default
    return default


API_TIMEOUT = _env_int(
    ("SAGE_API_TIMEOUT", "XSKILL_API_TIMEOUT", "REASONING_API_TIMEOUT"),
    1200,
)  # API request timeout (seconds) shared by orchestrator eval callers.
BASE_WAIT_TIME = 2.0  # Base wait time (seconds)
MAX_WAIT_TIME = 30.0  # Maximum wait time (seconds)
ROUND_ROBIN_429_WAIT_MIN = 5.0  # Round-Robin mode 429 error minimum wait time
ROUND_ROBIN_429_WAIT_MAX = 10.0  # Round-Robin mode 429 error maximum wait time
HIGH_TOKEN_THRESHOLD = 25000  # High token number warning threshold
DEFAULT_MAX_RETRIES = _env_int(
    ("SAGE_API_MAX_RETRIES", "XSKILL_API_MAX_RETRIES", "REASONING_API_MAX_RETRIES"),
    15,
)  # Default maximum retry count
DEFAULT_CONTEXT_LIMIT = 65536
IMAGE_TOKEN_ESTIMATE = 1000

# ====================== api config functions ======================================

def _build_payload(model_name: str, messages: list, sampling_params: dict, tools: list = None):
    """
    Build API request payload

    Returns:
        dict: Built payload
    """
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": sampling_params['temperature'],
        "top_p": sampling_params['top_p'],
        "max_tokens": sampling_params['max_tokens'],
    }

    # Add optional sampling parameters if present
    if 'top_k' in sampling_params:
        payload["top_k"] = sampling_params['top_k']
    if 'presence_penalty' in sampling_params:
        payload["presence_penalty"] = sampling_params['presence_penalty']
    if 'repetition_penalty' in sampling_params:
        payload["repetition_penalty"] = sampling_params['repetition_penalty']
    if 'seed' in sampling_params:
        payload["seed"] = sampling_params['seed']
    if 'extra_body' in sampling_params and sampling_params['extra_body']:
        # Merge extra_body into payload
        payload.update(sampling_params['extra_body'])

    # Add tools if provided (for function calling)
    if tools:
        payload["tools"] = tools
        if "o4-mini" not in model_name:
            payload["parallel_tool_calls"] = False

    return payload


def _get_context_limit(default: int = DEFAULT_CONTEXT_LIMIT) -> int:
    """Return the configured reasoning-service context window."""
    for key in ("REASONING_SERVICE_MAX_MODEL_LEN", "SAGE_REASONING_SERVICE_MAX_MODEL_LEN", "XSKILL_REASONING_SERVICE_MAX_MODEL_LEN"):
        value = os.environ.get(key)
        if not value:
            continue
        try:
            return int(value)
        except ValueError:
            continue
    return default


def _estimate_content_tokens(content, include_images: bool = True) -> int:
    """Rough local estimate used only for final-turn budget control."""
    if content is None:
        return 0
    if isinstance(content, str):
        return len(content) // 4
    if isinstance(content, list):
        total = 0
        for item in content:
            if not isinstance(item, dict):
                total += len(str(item)) // 4
            elif item.get("type") == "image_url":
                total += IMAGE_TOKEN_ESTIMATE if include_images else 0
            elif item.get("type") == "text":
                total += len(item.get("text", "")) // 4
            else:
                total += len(json.dumps(item, ensure_ascii=False)) // 4
        return total
    return len(json.dumps(content, ensure_ascii=False)) // 4


def _estimate_messages_tokens(messages: list, include_images: bool = True) -> int:
    total = 0
    for msg in messages:
        if not isinstance(msg, dict):
            total += len(str(msg)) // 4
            continue
        total += _estimate_content_tokens(msg.get("content", ""), include_images=include_images)
        if msg.get("tool_calls"):
            total += _estimate_content_tokens(msg["tool_calls"], include_images=False)
    return total


def _strip_images_from_messages(messages: list) -> list:
    """Return a copy of messages with multimodal image payloads removed."""
    stripped = copy.deepcopy(messages)
    for msg in stripped:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        kept = [
            item for item in content
            if not (isinstance(item, dict) and item.get("type") == "image_url")
        ]
        msg["content"] = kept or [{"type": "text", "text": "[Images omitted for final-turn context budget.]"}]
    return stripped


def _messages_have_images(messages: list) -> bool:
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        if any(isinstance(item, dict) and item.get("type") == "image_url" for item in content):
            return True
    return False


def prepare_final_turn_request(messages: list, sampling_params: dict, log_prefix: str = "API") -> tuple:
    """
    Fit final-turn max_tokens to the remaining context budget.

    If the local estimate says images leave no output budget, images are omitted
    for this single request. The caller's saved conversation is not modified.
    """
    params = dict(sampling_params or {})
    try:
        current_max = int(params.get("max_tokens", 0))
    except (TypeError, ValueError):
        return messages, params
    if current_max <= 0:
        return messages, params

    context_limit = _get_context_limit()
    input_tokens = _estimate_messages_tokens(messages, include_images=True)
    available = context_limit - input_tokens
    request_messages = messages

    if available <= 0:
        request_messages = _strip_images_from_messages(messages)
        input_tokens = _estimate_messages_tokens(request_messages, include_images=False)
        available = context_limit - input_tokens
        print(f"[{log_prefix}] Final turn omitted images to fit context budget")

    if 0 < available < current_max:
        params["max_tokens"] = available
        print(
            f"[{log_prefix}] Final turn max_tokens adjusted "
            f"{current_max}->{available} (estimated input={input_tokens}, context={context_limit})"
        )
    elif available <= 0:
        params["max_tokens"] = 1
        print(
            f"[{log_prefix}] Final turn estimated text context exceeds window "
            f"(estimated input={input_tokens}, context={context_limit}); using max_tokens=1"
        )

    return request_messages, params


def _context_overflow_retry_max_tokens(response, current_max_tokens: int):
    """Parse vLLM context overflow errors and return the largest safe output budget."""
    try:
        error_info = response.json()
        message = error_info.get("error", {}).get("message", "")
    except Exception:
        message = getattr(response, "text", "") or ""

    if "maximum context length" not in message or "input_tokens" not in message:
        return None

    max_len_match = re.search(r"maximum context length is\s+(\d+)", message)
    input_match = re.search(r"prompt contains at least\s+(\d+)\s+input tokens", message)
    if not input_match:
        input_match = re.search(r"parameter=input_tokens,\s*value=(\d+)", message)
    if not max_len_match or not input_match:
        return None

    try:
        max_len = int(max_len_match.group(1))
        input_tokens = int(input_match.group(1))
        current_max = int(current_max_tokens)
    except (TypeError, ValueError):
        return None

    available = max_len - input_tokens
    if available <= 0 or available >= current_max:
        return None
    return max(1, available)


def _add_reasoning_param(payload: dict, model_name: str, end_point: str = None):
    """
    Add reasoning parameters based on model type and API provider
    
    Args:
        payload: Dictionary to modify
        model_name: Model name
        api_name: API name identifier (for logging)
        end_point: API endpoint URL (for detecting provider, optional)
    """
    model_lower = model_name.lower()
    is_gemini_model = "gemini" in model_lower
    is_gpt_model = "gpt-5" in model_lower or "o1" in model_lower or "o3" in model_lower
    
    # Check if it is OpenRouter API
    is_openrouter = False
    if end_point:
        is_openrouter = "openrouter" in end_point.lower()
    
    if is_gemini_model:
        # OpenRouter Gemini models use max_tokens parameter (according to official documentation)
        if is_openrouter:
            reasoning_max_tokens = os.environ.get("REASONING_MAX_TOKENS")
            if reasoning_max_tokens and reasoning_max_tokens.lower() not in ["none", "false", ""]:
                payload["reasoning"] = {
                    "max_tokens": int(reasoning_max_tokens),
                    "exclude": False
                }
        else:
            reasoning_effort = os.environ.get("REASONING_EFFORT")
            if reasoning_effort and reasoning_effort.lower() not in ["none", "false", ""]:
                payload["reasoning"] = {
                    "effort": reasoning_effort,  # "xhigh", "high", "medium", "low", "minimal"
                    "exclude": False
                }
    elif is_gpt_model:
        # GPT models use OpenAI-style reasoning_effort (all providers support this)
        reasoning_effort = os.environ.get("REASONING_EFFORT")
        if reasoning_effort and reasoning_effort.lower() not in ["none", "false", ""]:
            payload["reasoning_effort"] = reasoning_effort  # "high", "medium", "low", "minimal"
    else:
        pass


def _make_api_request(end_point: str, headers: dict, payload: dict, api_name: str = "API"):
    """
    Send API request and return response

    Returns:
        tuple: (response, error_type)
               response: requests.Response object or None
               error_type: "429", "timeout", "network", "other", None(Success)
    """
    # Ensure endpoint has correct path for chat completions
    if not end_point.endswith('/chat/completions'):
        # Remove trailing slash if present, then add the path
        end_point = end_point.rstrip('/')
        # Check if it already has /v1 or similar, if not we might need to handle differently
        if '/v1' in end_point:
            end_point = f"{end_point}/chat/completions"
        else:
            # Assume it's a base URL and we need to add /v1/chat/completions
            end_point = f"{end_point}/v1/chat/completions"

    # Determine if endpoint is local — if so, bypass proxy entirely
    _proxies = {'http': None, 'https': None, 'all': None} if local_endpoint(end_point) else None

    try:
        response = requests.post(end_point, headers=headers, json=payload, timeout=API_TIMEOUT, proxies=_proxies)
        if response.status_code == 429:
            return response, "429"
        return response, None
    except requests.exceptions.Timeout:
        print(f"[{api_name}] API timeout")
        return None, "timeout"
    except requests.exceptions.RequestException as e:
        print(f"[{api_name}] API call failed: {e}")
        return None, "network"
    except Exception as e:
        print(f"[{api_name}] Unexpected error: {e}")
        return None, "other"


def _safe_response_field_len(value) -> int:
    """Return a compact length for response fields without logging their content."""
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value)
    try:
        return len(json.dumps(value, ensure_ascii=False))
    except Exception:
        return len(str(value))


def _api_response_meta_text(result: dict, first_choice: dict = None, message: dict = None) -> str:
    """Format finish reason and token usage for response diagnostics."""
    usage = result.get("usage", {}) if isinstance(result, dict) else {}
    if not isinstance(usage, dict):
        usage = {}
    finish_reason = first_choice.get("finish_reason") if isinstance(first_choice, dict) else None
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")

    content_chars = None
    reasoning_chars = None
    if isinstance(message, dict):
        content_chars = _safe_response_field_len(message.get("content"))
        reasoning_chars = _safe_response_field_len(
            message.get("reasoning") or message.get("reasoning_content")
        )

    parts = [
        f"finish_reason={finish_reason}",
        f"prompt_tokens={prompt_tokens}",
        f"completion_tokens={completion_tokens}",
        f"total_tokens={total_tokens}",
    ]
    if content_chars is not None:
        parts.append(f"content_chars={content_chars}")
    if reasoning_chars is not None:
        parts.append(f"reasoning_chars={reasoning_chars}")
    return ", ".join(parts)


def _log_api_response_meta(
    api_name: str,
    result: dict,
    attempt: int,
    max_attempts: int,
    first_choice: dict = None,
    message: dict = None,
    label: str = "Response meta",
) -> None:
    attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
    print(
        f"[{api_name}] {label}{attempt_str}: "
        f"{_api_response_meta_text(result, first_choice=first_choice, message=message)}"
    )


def _parse_api_response(response, api_name: str, attempt: int = 0, max_attempts: int = 1):
    """
    Parse API response.

    Returns:
        tuple: (result, is_429, error_type)
               result: Parsed result (dict/str/None)
               is_429: Whether it is a 429 error (bool)
               error_type: Error type ("http_error", "empty_choices", "empty_content", "invalid_format", None)
    """
    # Handle HTTP errors
    if response.status_code != 200:
        error_info = None
        error_text = None
        try:
            error_info = response.json()
            error_text = str(error_info)
            attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
            print(f"[{api_name}] API Error {response.status_code}{attempt_str}: {error_info}")
        except:
            error_text = response.text
            attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
            print(f"[{api_name}] API Error {response.status_code}{attempt_str}: {response.text}")
        
        is_429 = (response.status_code == 429)
        return None, is_429, "http_error"
    
    # Parse successful response
    try:
        result = response.json()
    except json.JSONDecodeError as e:
        print(f"[{api_name}] Failed to parse JSON response: {e}")
        return None, False, "invalid_format"
    
    # Handle response content
    if "choices" in result and result["choices"]:
        # Security check: ensure choices[0] exists and is not None
        first_choice = result["choices"][0]
        if first_choice is None:
            attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
            print(f"[{api_name}] API returned None in choices[0]{attempt_str}")
            return None, False, "invalid_format"
        
        # Security check: ensure message field exists and is a dictionary
        if not isinstance(first_choice, dict) or "message" not in first_choice:
            attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
            print(f"[{api_name}] API response missing 'message' field in choices[0]{attempt_str}")
            print(f"[{api_name}] choices[0] content: {first_choice}")
            return None, False, "invalid_format"
        
        message = first_choice["message"]
        
        # Security check: ensure message is not None and is a dictionary
        if message is None or not isinstance(message, dict):
            attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
            print(f"[{api_name}] API returned invalid message type{attempt_str}: {type(message)}")
            return None, False, "invalid_format"
        
        # SGLang exposes Qwen thinking traces as `reasoning_content`, while
        # vLLM uses `reasoning`. Normalize it here so downstream history
        # logging can preserve thinking without backend-specific branches.
        if "reasoning" not in message and message.get("reasoning_content"):
            message["reasoning"] = message.get("reasoning_content")

        _log_api_response_meta(
            api_name,
            result,
            attempt,
            max_attempts,
            first_choice=first_choice,
            message=message,
        )

        # Check for function call (tool_calls field)
        if "tool_calls" in message and message["tool_calls"]:
            return message, False, None
        
        # Check for content (text response)
        content = message.get("content")
        reasoning = message.get("reasoning")

        # Handle Qwen3.5 thinking mode: content may be null but reasoning field has the response
        if content and content.strip():
            # Return full message if there's reasoning to preserve.
            if "reasoning_details" in message or "reasoning" in message or "reasoning_content" in message:
                return message, False, None
            return content, False, None
        elif reasoning and reasoning.strip():
            # Qwen3.5 thinking mode: content is empty but reasoning exists
            # This means the model spent all tokens on thinking, content got truncated
            # Treat as empty_content so upper layer retries (model may produce content on retry)
            attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
            print(f"[{api_name}] Thinking mode: reasoning exists but content is empty{attempt_str}, will retry")
            return None, False, "empty_content"
        else:
            attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
            print(f"[{api_name}] API returned empty content{attempt_str}")
            if max_attempts > 1:
                try:
                    print(f"[{api_name}] Empty message detail: {json.dumps(message, ensure_ascii=False)}")
                except Exception:
                    print(f"[{api_name}] Empty message detail: {message}")
            return None, False, "empty_content"
    else:
        # Handle empty choices array (model refused to generate)
        if "choices" in result and len(result["choices"]) == 0:
            attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
            print(f"[{api_name}] Model refused to generate (empty choices){attempt_str}")
            _log_api_response_meta(api_name, result, attempt, max_attempts)
            usage = result.get("usage", {}) if isinstance(result.get("usage", {}), dict) else {}
            prompt_tokens = usage.get("prompt_tokens", 0)
            
            # Check for safety/content filtering
            if "error" in result:
                print(f"[{api_name}] Error details: {result['error']}")
            
            # Check if prompt tokens are very high (possible token limit issue)
            if prompt_tokens > HIGH_TOKEN_THRESHOLD:
                print(f"[{api_name}] Warning: Very high prompt_tokens ({prompt_tokens}), may have hit token limit")
            
            print(f"[{api_name}] Possible causes: content filtering, safety policy, token limit, or model overload")
            return None, False, "empty_choices"
        else:
            attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
            print(f"[{api_name}] Invalid API response format{attempt_str}: {result}")
            return None, False, "invalid_format"


# ====================== call vision api ==============================================

def _try_single_attempt(api_key: str, end_point: str, model_name: str, messages: list, 
                        sampling_params: dict, api_name: str = "API", tools: list = None):
    """
    Try a single API attempt (no retries). Used for round-robin polling.
    
    Args:
        api_key: API key for authentication
        end_point: API endpoint URL
        model_name: Name of the model to use
        messages: List of message dictionaries
        sampling_params: Dictionary containing temperature, top_p, max_tokens
        api_name: Name identifier for logging
        tools: Optional list of tool declarations for function calling
        
    Returns:
        Tuple of (result, is_429, error_info): 
            result: dict or string or None
            is_429: bool indicating 429 error
            error_info: str with error details or None
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    
    # Build payload
    payload = _build_payload(model_name, messages, sampling_params, tools)
    _add_reasoning_param(payload, model_name, end_point)
    
    # Send request
    response, request_error = _make_api_request(end_point, headers, payload, api_name)
    
    # Handle 429 error: check first (429 may be returned through request_error="429" or response.status_code)
    if request_error == "429" or (response and response.status_code == 429):
        wait_time = ROUND_ROBIN_429_WAIT_MIN + random.uniform(0, ROUND_ROBIN_429_WAIT_MAX - ROUND_ROBIN_429_WAIT_MIN)
        print(f"[{api_name}] API rate limit hit (429), waiting {wait_time:.2f} seconds before trying other API")
        time.sleep(wait_time)
        return (None, True, f"{api_name}: HTTP 429 (rate limit)")
    
    # Handle other request errors (timeout, network error, etc.)
    if request_error:
        error_msg = f"{api_name}: {request_error}"
        print(f"[{api_name}] Request failed: {request_error}")
        return (None, False, error_msg)
    
    # Parse response
    result, is_429, error_type = _parse_api_response(response, api_name, attempt=0, max_attempts=1)
    
    # Build error information
    error_info = None
    if result is None:
        if error_type == "http_error":
            try:
                error_detail = response.json() if response else {}
                error_info = f"{api_name}: HTTP {response.status_code} - {error_detail.get('error', {}).get('message', str(error_detail))}"
            except:
                error_info = f"{api_name}: HTTP {response.status_code}"
        elif error_type:
            error_info = f"{api_name}: {error_type}"
    
    # Round-Robin mode: all errors are returned immediately, allowing the upper layer to switch API
    return (result, is_429, error_info)


def _try_single_api(api_key: str, end_point: str, model_name: str, messages: list,
                    sampling_params: dict, max_retries: int, api_name: str = "API",
                    tools: list = None, retry_context_overflow: bool = False):
    """
    Internal function to try a single API with full retry logic.
    
    Args:
        api_key: API key for authentication
        end_point: API endpoint URL
        model_name: Name of the model to use
        messages: List of message dictionaries
        sampling_params: Dictionary containing temperature, top_p, max_tokens
        max_retries: Maximum number of retry attempts
        api_name: Name identifier for logging (e.g., "Primary API" or "Fallback API")
        tools: Optional list of tool declarations for function calling
        
    Returns:
        Model response (string or dict with tool_calls), or None on failure
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    
    # Build payload (only build once)
    payload = _build_payload(model_name, messages, sampling_params, tools)
    _add_reasoning_param(payload, model_name, end_point)
    images_removed_for_context = False
    empty_content_retries = 0  # independent counter for empty_content retries

    for attempt in range(max_retries):
        # Send request
        response, request_error = _make_api_request(end_point, headers, payload, api_name)

        # Handle request errors (timeout, network error, etc.)
        if request_error:
            if attempt < max_retries - 1:
                wait_time = min(BASE_WAIT_TIME * (2 ** min(attempt, 4)), MAX_WAIT_TIME)
                print(f"[{api_name}] Request error '{request_error}' on attempt {attempt + 1}/{max_retries}. Waiting {wait_time:.1f}s before retry.")
                time.sleep(wait_time)
                continue
            return None

        # Non-retryable HTTP errors (400, 401, 403, 404) — return immediately, no retry.
        # Exception: final-turn context overflow can be retried with the exact
        # remaining output budget reported by vLLM.
        if response.status_code in NON_RETRYABLE_STATUS_CODES:
            retry_max_tokens = None
            if retry_context_overflow and response.status_code == 400:
                retry_max_tokens = _context_overflow_retry_max_tokens(
                    response, payload.get("max_tokens", 0)
                )
            _parse_api_response(response, api_name, attempt=attempt, max_attempts=max_retries)  # for logging
            if retry_max_tokens:
                old_max_tokens = payload.get("max_tokens")
                payload["max_tokens"] = retry_max_tokens
                print(
                    f"[{api_name}] Context overflow retry with max_tokens "
                    f"{old_max_tokens}->{retry_max_tokens}"
                )
                continue
            if (
                retry_context_overflow
                and response.status_code == 400
                and not images_removed_for_context
                and _messages_have_images(messages)
            ):
                images_removed_for_context = True
                stripped_messages = _strip_images_from_messages(messages)
                stripped_messages, stripped_sampling = prepare_final_turn_request(
                    stripped_messages, sampling_params, log_prefix=api_name
                )
                payload = _build_payload(model_name, stripped_messages, stripped_sampling, tools)
                _add_reasoning_param(payload, model_name, end_point)
                print(f"[{api_name}] Context overflow retry without final-turn images")
                continue
            print(f"[{api_name}] Non-retryable error {response.status_code}, stopping retries")
            return None

        # Handle 429 error: exponential backoff and retry
        if response.status_code == 429:
            wait_time = BASE_WAIT_TIME * (2 ** attempt) + random.uniform(0, 1)
            wait_time = min(wait_time, MAX_WAIT_TIME)
            print(f"[{api_name}] API rate limit hit on attempt {attempt + 1}/{max_retries}. Waiting {wait_time:.2f} seconds before retrying.")
            time.sleep(wait_time)
            continue
        
        # Parse response
        result, is_429, error_type = _parse_api_response(response, api_name, attempt=attempt, max_attempts=max_retries)
        
        # Return successfully
        if result is not None:
            return result
        
        # Handle errors: determine whether to retry based on error type
        # Non-retryable error codes (400, 401, 403, 404) do not retry
        if error_type == "http_error" and response and response.status_code in NON_RETRYABLE_STATUS_CODES:
            return None

        # empty_content: model produced reasoning but no visible content.
        # Retry briefly, but never return "" as a successful response. An empty
        # visible answer is an API/model failure for the downstream agent
        # protocol, not a valid model action.
        if error_type == "empty_content":
            empty_content_retries += 1
            if empty_content_retries <= 3 and attempt < max_retries - 1:
                wait_time = 2.0 * empty_content_retries
                print(f"[{api_name}] Empty content retry {empty_content_retries}/3. Waiting {wait_time:.1f}s.")
                time.sleep(wait_time)
                continue
            print(f"[{api_name}] Empty content after {empty_content_retries} retries; returning None")
            return None

        # Other errors: retry with exponential backoff
        if attempt < max_retries - 1:
            wait_time = min(BASE_WAIT_TIME * (2 ** min(attempt, 4)), MAX_WAIT_TIME)
            print(f"[{api_name}] Error '{error_type}' on attempt {attempt + 1}/{max_retries}. Waiting {wait_time:.1f}s before retry.")
            time.sleep(wait_time)
            continue
        else:
            return None
    
    return None


def call_vision_api(model_name: str, messages: list, sampling_params: dict,
                    max_retries: int = None, tools: list = None,
                    retry_context_overflow: bool = False,
                    endpoint: str = None, api_key: str = None):
    """
    Call the vision API with robust retry logic, including exponential backoff for rate limiting.
    Supports round-robin polling between primary and fallback APIs for faster response.
    
    Args:
        model_name: Name of the model to use
        messages: List of message dictionaries
        sampling_params: Dictionary containing temperature, top_p, max_tokens
        max_retries: Maximum number of retry attempts (shared between both APIs in round-robin)
        tools: Optional list of tool declarations for function calling (Gemini format)
        
    Returns:
        Model response (string or dict with tool_calls), or None on failure
    """
    # Use default retry count (if not specified)
    if max_retries is None:
        max_retries = DEFAULT_MAX_RETRIES
    
    # Get primary API configuration. Callers may pass an explicit endpoint to
    # avoid process-wide environment races when orchestrator and subagent use
    # different services in parallel workers.
    api_key_1 = api_key or os.environ.get("REASONING_API_KEY")
    end_point_1 = endpoint or os.environ.get("REASONING_END_POINT")

    if not all([api_key_1, end_point_1]):
        raise ValueError("REASONING_API_KEY and REASONING_END_POINT must be set.")

    # Get fallback API configuration (optional). When an explicit endpoint is
    # supplied, keep the request pinned to that endpoint instead of round-robin
    # polling another service that may host a different model.
    api_key_2 = None if endpoint else os.environ.get("REASONING_API_KEY_2")
    end_point_2 = None if endpoint else os.environ.get("REASONING_END_POINT_2")
    
    has_fallback = bool(api_key_2 and end_point_2)
    
    # Round-Robin polling: alternate between primary and fallback APIs
    if has_fallback:
        print(f"[API Round-Robin] Starting round-robin polling with {max_retries} total attempts (shared between both APIs)")
        consecutive_429_count = 0  # Track consecutive rounds where both APIs return 429 errors
        all_errors = []  # Collect all error information
        
        for attempt in range(max_retries):
            # Try primary API first in each Round-Robin
            result_1, is_429_1, error_1 = _try_single_attempt(api_key_1, end_point_1, model_name, messages, 
                                                     sampling_params, api_name="Primary API", tools=tools)
            if result_1 is not None:
                return result_1
            if error_1:
                all_errors.append(f"Round {attempt + 1}: {error_1}")
            
            # Try fallback API in each Round-Robin
            result_2, is_429_2, error_2 = _try_single_attempt(api_key_2, end_point_2, model_name, messages, 
                                                     sampling_params, api_name="Fallback API", tools=tools)
            if result_2 is not None:
                return result_2
            if error_2:
                all_errors.append(f"Round {attempt + 1}: {error_2}")
            
            # Both failed - check if both returned 429 errors
            if is_429_1 and is_429_2:
                consecutive_429_count += 1
                # If both APIs are rate-limited, wait longer before next round
                # Exponential backoff: 20s, 30s, 40s, max 60s
                extra_wait = min( consecutive_429_count * 5, 15)
                print(f"[API Round-Robin] Both APIs rate-limited (429), waiting {extra_wait} seconds before next round")
                if attempt < max_retries - 1:
                    time.sleep(extra_wait)
            else:
                # Reset counter if not both 429
                consecutive_429_count = 0
                # Normal wait between rounds
                if attempt < max_retries - 1:
                    time.sleep(1)
        
        # Build detailed error message
        error_summary = "All API attempts failed (both primary and fallback)"
        if all_errors:
            error_summary += f". Errors: {'; '.join(all_errors)}"
        print(f"[API Round-Robin] {error_summary}")
        return f"Error: {error_summary}"
    else:
        # No fallback API, use original retry logic with primary API only
        print(f"[API] No fallback API configured, using primary API with {max_retries} retries")
        result = _try_single_api(
            api_key_1, end_point_1, model_name, messages, sampling_params,
            max_retries, api_name="Primary API", tools=tools,
            retry_context_overflow=retry_context_overflow,
        )
        if result is not None:
            return result
        else:
            print(f"[API] Primary API failed after {max_retries} attempts")
            return "Error: All API attempts failed (primary API only)"
