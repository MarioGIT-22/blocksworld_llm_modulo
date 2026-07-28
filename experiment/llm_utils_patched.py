import time
from openai import OpenAI

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def send_query_gpt56luna(query, messages=None):
    """
    Minimal patched query function for gpt-5.6-luna.
    No temperature, reasoning_effort=medium, no system message.
    Returns (text_response, messages, context_window_hit, time_taken, sending_messages, null_response).
    """
    engine = "gpt-5.6-luna"
    context_window_hit = False
    null_response = False

    if messages is None or len(messages) == 0:
        messages = [{"role": "user", "content": query}]
    else:
        messages.append({"role": "user", "content": query})

    sending_messages = messages[:]

    try:
        st = time.time()
        response = _get_client().chat.completions.create(
            model=engine,
            messages=sending_messages,
            reasoning_effort="medium",
        )
        et = time.time()
    except Exception as e:
        err_msg = str(e)
        if "maximum context length" in err_msg:
            context_window_hit = True
        print(f"[-] Failed GPT query execution: {e}")
        return "", messages, context_window_hit, 0, sending_messages, True

    text_response = response.choices[0].message.content
    if not text_response or text_response.isspace():
        null_response = True
        text_response = ""

    messages.append({"role": "assistant", "content": text_response})
    time_taken = et - st
    return text_response.strip(), messages, context_window_hit, time_taken, sending_messages, null_response
