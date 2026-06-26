import csv
import base64
import io
import json
import re
from pathlib import Path
from PIL import Image as PILImage


def load_claims(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_user_history(path: str) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return {row["user_id"]: row for row in csv.DictReader(f)}


def load_evidence_requirements(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_image_base64(image_path: str, repo_root: str, max_dim: int = 1536) -> str | None:
    """Convert any image format to a size-capped JPEG base64 string."""
    full = Path(repo_root) / image_path
    if not full.exists():
        return None
    try:
        img = PILImage.open(full).convert("RGB")
        img.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception:
        return None


def get_image_id(image_path: str) -> str:
    return Path(image_path).stem


def parse_llm_response(resp) -> dict:
    """Parse JSON from either tool_calls (OpenAI-style) or content (Gemma/Gemini-style)."""
    msg = resp.choices[0].message
    if msg.tool_calls:
        return json.loads(msg.tool_calls[0].function.arguments)
    if msg.content:
        content = msg.content.strip()
        # Strip markdown fences: ```json ... ``` or ``` ... ```
        content = re.sub(r"^```(?:json)?\s*\n?", "", content)
        content = re.sub(r"\n?```$", "", content.strip())
        return json.loads(content.strip())
    raise ValueError(f"No tool_calls or content in response")
