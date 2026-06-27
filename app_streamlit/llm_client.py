from __future__ import annotations

from openai import OpenAI

from app_streamlit.config import DEFAULT_LLM_MODELS, get_opencode_api_key, get_opencode_base_url


class MissingApiKeyError(RuntimeError):
    pass


def get_client() -> OpenAI:
    api_key = get_opencode_api_key()
    if not api_key:
        raise MissingApiKeyError("Set OPENCODE_API_KEY in the environment or .env file")
    return OpenAI(api_key=api_key, base_url=get_opencode_base_url())


def chat_completion(
    prompt: str,
    model: str = DEFAULT_LLM_MODELS[0],
    system: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1200,
) -> str:
    if model.startswith("kimi-"):
        temperature = 1.0
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    def request(selected_model: str, token_budget: int) -> tuple[str, str | None]:
        selected_temperature = 1.0 if selected_model.startswith("kimi-") else temperature
        response = get_client().chat.completions.create(
            model=selected_model,
            messages=messages,
            temperature=selected_temperature,
            max_tokens=token_budget,
        )
        choice = response.choices[0]
        return choice.message.content or "", choice.finish_reason

    content, finish_reason = request(model, max_tokens)
    if content.strip() and finish_reason != "length" and len(content.strip()) >= 80:
        return content

    # Some reasoning-heavy models can spend the whole budget on hidden reasoning
    # or return truncated visible text. Retry once with a larger budget.
    retry_tokens = min(max_tokens * 3, 4000)
    if retry_tokens > max_tokens:
        content, finish_reason = request(model, retry_tokens)
        if content.strip() and finish_reason != "length" and len(content.strip()) >= 80:
            return content

    # Last-resort fallback for unstable reasoning-heavy responses.
    if model == "deepseek-v4-flash":
        content, _ = request("glm-5.1", 2000)
    return content


def list_models() -> list[str]:
    try:
        models = get_client().models.list()
        return sorted(model.id for model in models.data)
    except Exception:
        return DEFAULT_LLM_MODELS
