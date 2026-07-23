"""
One call-site (generate) that hides whether we're talking to a local
Ollama server or a cloud API. Switch backends purely via config.yaml.
"""

import os
import requests


class LLMClient:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.backend = cfg["llm"]["backend"]

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        if self.backend == "ollama":
            return self._generate_ollama(system_prompt, user_prompt, max_tokens)
        elif self.backend == "cloud":
            provider = self.cfg["llm"]["cloud"]["provider"]
            if provider == "openai":
                return self._generate_openai(system_prompt, user_prompt, max_tokens)
            elif provider == "anthropic":
                return self._generate_anthropic(system_prompt, user_prompt, max_tokens)
            raise ValueError(f"Unknown cloud provider: {provider}")
        raise ValueError(f"Unknown llm.backend: {self.backend}")

    # ---------------- local ----------------

    def _generate_ollama(self, system_prompt, user_prompt, max_tokens):
        cfg = self.cfg["llm"]["ollama"]
        url = f"{cfg['base_url']}/api/chat"
        payload = {
            "model": cfg["model"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": self.cfg["llm"].get("temperature", 0.2),
                "num_predict": max_tokens,
            },
        }
        try:
            resp = requests.post(url, json=payload, timeout=300)
            resp.raise_for_status()
        except requests.exceptions.ConnectionError:
            return (
                "[Local LLM not reachable] Make sure Ollama is running "
                f"(`ollama serve`) and the model '{cfg['model']}' is pulled "
                f"(`ollama pull {cfg['model']}`)."
            )
        data = resp.json()
        return data.get("message", {}).get("content", "").strip()

    # ---------------- cloud: OpenAI ----------------

    def _generate_openai(self, system_prompt, user_prompt, max_tokens):
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return "[Missing OPENAI_API_KEY] Add it to your .env file."

        client = OpenAI(api_key=api_key)
        model = self.cfg["llm"]["cloud"]["openai"]["model"]
        resp = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            temperature=self.cfg["llm"].get("temperature", 0.2),
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return resp.choices[0].message.content.strip()

    # ---------------- cloud: Anthropic ----------------

    def _generate_anthropic(self, system_prompt, user_prompt, max_tokens):
        import anthropic

        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            return "[Missing ANTHROPIC_API_KEY] Add it to your .env file."

        client = anthropic.Anthropic(api_key=api_key)
        model = self.cfg["llm"]["cloud"]["anthropic"]["model"]
        resp = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=self.cfg["llm"].get("temperature", 0.2),
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return "".join(block.text for block in resp.content if block.type == "text").strip()
