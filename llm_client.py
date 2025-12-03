from typing import List, Dict, Optional
from openrouter import query_model  # adjust import if openrouter.py is elsewhere


class LLMClient:
    """
    Thin async wrapper over your query_model function.

    Assumes:
        async def query_model(model: str, messages: List[dict], timeout: Optional[float]=None) -> Optional[dict]
    where the returned dict has a "content" field with the text.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name

    async def complete(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        timeout: float = 30.0,
    ) -> str:
        final_messages: List[Dict[str, str]] = []
        if system_prompt:
            final_messages.append({"role": "system", "content": system_prompt})
        final_messages.extend(messages)

        resp = await query_model(self.model_name, final_messages, timeout=timeout)
        if resp is None:
            return ""
        return resp.get("content", "")
