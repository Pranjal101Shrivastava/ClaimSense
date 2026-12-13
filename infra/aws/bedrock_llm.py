"""Drop-in Amazon Bedrock backend for the agents (reference; not executed - Bedrock is a paid service).

Same interface as claimsense.agents.llm.LLM.generate, implemented with the Bedrock Converse API, which
accepts images and text for multimodal models (e.g. Anthropic Claude or Amazon Nova on Bedrock). JSON output
is requested through a single forced tool whose input schema is the agent's response schema.

    from infra.aws.bedrock_llm import BedrockLLM
    state = run_claim(image, description, claim, llm=BedrockLLM(model_id="<bedrock-model-id>"))
"""
from __future__ import annotations

import io
import time

from claimsense.agents.llm import LLM, CallRecord, Telemetry


def _to_json_schema(s: dict) -> dict:
    """Gemini's upper-case OpenAPI subset -> standard JSON Schema."""
    out = {k: v for k, v in s.items() if k not in ("type", "properties", "items")}
    out["type"] = s["type"].lower()
    if "properties" in s:
        out["properties"] = {k: _to_json_schema(v) for k, v in s["properties"].items()}
    if "items" in s:
        out["items"] = _to_json_schema(s["items"])
    return out


class BedrockLLM(LLM):
    def __init__(self, model_id: str, region: str = "us-east-1"):
        super().__init__(offline=True)  # disables the Gemini client
        import boto3

        self.offline = False
        self.model_id = model_id
        self.client = boto3.client("bedrock-runtime", region_name=region)

    @property
    def mode(self) -> str:
        return "bedrock"

    def generate(self, agent, prompt, schema, fallback, telemetry: Telemetry, image=None) -> dict:
        content = []
        if image is not None:
            buf = io.BytesIO()
            image.convert("RGB").save(buf, "JPEG", quality=88)
            content.append({"image": {"format": "jpeg", "source": {"bytes": buf.getvalue()}}})
        content.append({"text": prompt})
        kwargs = {"modelId": self.model_id, "messages": [{"role": "user", "content": content}],
                  "inferenceConfig": {"temperature": self.temperature, "maxTokens": 1500}}
        if schema:
            kwargs["toolConfig"] = {"tools": [{"toolSpec": {"name": "respond", "description": "Return the answer",
                                                            "inputSchema": {"json": _to_json_schema(schema)}}}],
                                    "toolChoice": {"tool": {"name": "respond"}}}
        t0 = time.time()
        try:
            self._wait()
            r = self.client.converse(**kwargs)
            blocks = r["output"]["message"]["content"]
            out = next((b["toolUse"]["input"] for b in blocks if "toolUse" in b), None) or {
                "text": "".join(b.get("text", "") for b in blocks)}
            u = r.get("usage", {})
            telemetry.add(CallRecord(telemetry.run_id, agent, self.model_id, "ok", round(time.time() - t0, 3),
                                     u.get("inputTokens", 0), u.get("outputTokens", 0)))
            return out
        except Exception as e:  # noqa: BLE001
            telemetry.add(CallRecord(telemetry.run_id, agent, "rule-based", "fallback", 0.0, error=str(e)[:160]))
            return {**fallback(), "_degraded": True}
