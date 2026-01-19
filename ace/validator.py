"""Validator agent for ACE.

Evaluates a draft insight (JSON/text) produced by the Reflector.
Returns a dict with keys: status ('APPROVED'|'REJECTED'), critique (string), call_info (optional).
"""
from typing import Dict, Any, Optional
import json
from ..prompts.validator import VALIDATOR_PROMPT
from llm import timed_llm_call

class Validator:
    def __init__(self, api_client, api_provider, model: str, max_tokens: int = 4096):
        self.api_client = api_client
        self.api_provider = api_provider
        self.model = model
        self.max_tokens = max_tokens

    def evaluate(
        self,
        draft_insight: Dict[str, Any],
        use_json_mode: bool = True,
        call_id: str = "validator",
        log_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate the draft_insight (expected to be a dict or JSON-serializable).
        Returns:
            { "status": "APPROVED"|"REJECTED", "critique": "...", "call_info": {...} }
        """
        # Prepare validator prompt: we send the draft insight as JSON text
        draft_text = json.dumps(draft_insight, indent=2, ensure_ascii=False)
        prompt = VALIDATOR_PROMPT.format(draft_text)

        response, call_info = timed_llm_call(
            self.api_client,
            self.api_provider,
            self.model,
            prompt,
            role="validator",
            call_id=call_id,
            max_tokens=self.max_tokens,
            log_dir=log_dir,
            use_json_mode=use_json_mode
        )

        # Try to parse structured JSON result first
        status = "REJECTED"
        critique = ""
        try:
            parsed = json.loads(response)
            status = parsed.get("status", status)
            critique = parsed.get("critique", "")
        except Exception:
            # Fallback: simple heuristic
            text = response.strip().upper()
            if "APPROVE" in text or "APPROVED" in text or "ACCEPT" in text:
                status = "APPROVED"
            else:
                status = "REJECTED"
            # try to extract critique after a delimiter
            critique = response.strip()

        return {
            "status": status,
            "critique": critique,
            "call_info": call_info
        }