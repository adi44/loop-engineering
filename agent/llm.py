import json
import httpx

_URL = "https://api.openai.com/v1/chat/completions"


class LLM:
    """
    Thin wrapper around a single POST to the OpenAI chat completions endpoint.
    No SDK. One connection pool shared across all calls in a process.
    """

    def __init__(self, api_key: str, model: str = "gpt-4o"):
        self._model = model
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        )

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """
        Send messages to the LLM and return the raw message dict.

        Returned dict always has:
          - "role": "assistant"
          - "content": str | None
          - "tool_calls": list | None
        """
        body: dict = {"model": self._model, "messages": messages}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        r = self._client.post(_URL, headers=self._headers, json=body)

        if r.status_code != 200:
            raise RuntimeError(f"OpenAI {r.status_code}: {r.text}")

        return r.json()["choices"][0]["message"]

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
