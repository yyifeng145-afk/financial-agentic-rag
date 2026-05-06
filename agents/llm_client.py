"""
统一 LLM 客户端工厂
所有 Agent 通过此模块获取 OpenAI 客户端实例。
支持 OpenAI 官方 / DeepSeek / Ollama / 任何 OpenAI 兼容 API。
"""

from openai import OpenAI

from config import OPENAI_API_KEY, OPENAI_BASE_URL, LLM_MODEL, LLM_TEMPERATURE


def create_llm_client() -> OpenAI:
    """
    创建 OpenAI 客户端实例。

    环境变量:
        OPENAI_API_KEY:  API 密钥 (必填)
        OPENAI_BASE_URL: 自定义端点 (可选)
            - 留空          → OpenAI 官方
            - https://api.deepseek.com  → DeepSeek
            - http://localhost:11434/v1  → Ollama
    """
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY 未配置。请在 .env 文件中设置:\n"
            "  OPENAI_API_KEY=sk-xxxx\n"
        )

    kwargs = {"api_key": OPENAI_API_KEY}
    if OPENAI_BASE_URL:
        kwargs["base_url"] = OPENAI_BASE_URL

    return OpenAI(**kwargs)


def chat_completion(
    client: OpenAI,
    prompt: str,
    model: str = "",
    max_tokens: int = 0,
    temperature: float | None = None,
    system_prompt: str = "",
) -> str:
    """
    统一的 chat completion 调用封装。
    返回纯文本响应。

    Parameters:
        client:        OpenAI 客户端
        prompt:        用户 prompt
        model:         模型名 (留空用全局配置)
        max_tokens:    最大 token 数 (0 用全局配置)
        temperature:   温度 (None 用全局配置)
        system_prompt: 系统 prompt (可选)
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=model or LLM_MODEL,
        messages=messages,
        max_tokens=max_tokens or 4096,
        temperature=temperature if temperature is not None else LLM_TEMPERATURE,
    )

    return response.choices[0].message.content.strip()