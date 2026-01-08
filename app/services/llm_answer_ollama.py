import requests
from typing import Dict, List


class OllamaAnswerService:
    """
    Generates grounded answers using a local Ollama model.
    """

    def __init__(
        self, base_url: str = "http://127.0.0.1:11434", model: str = "llama3.1:8b"
    ) -> None:
        """
        Args:
            base_url (str): Ollama server URL.
            model (str): Ollama model name.
        """
        self.base_url = base_url.rstrip("/")
        self.model = model

    def answer_from_context(self, query: str, contexts: List[Dict]) -> str:
        """
        Answer using ONLY the provided contexts.

        Args:
            query (str): User question.
            contexts (List[Dict]): Retrieved chunks with metadata.

        Returns:
            str: Model answer.
        """
        context_text = "\n\n".join(
            [
                f"[fonte doc={c['document_title']} page={c.get('page')} chunk={c['chunk_id']}]\n{c['text']}"
                for c in contexts
            ]
        )

        prompt = (
            "Você é um assistente para extrair informações de editais.\n"
            "Responda usando APENAS as fontes fornecidas.\n"
            "Se o 'objeto do edital' não estiver explícito nas fontes, responda: "
            "'Não encontrei o objeto do edital nas fontes recuperadas.'\n"
            "Responda de forma objetiva.\n\n"
            f"FONTES:\n{context_text}\n\n"
            f"PERGUNTA: {query}\n"
            "RESPOSTA:"
        )

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }

        resp = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return (data.get("response") or "").strip()
