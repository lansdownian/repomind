import io
import zipfile

import pytest

from repomind.config import Config
from repomind.service import RepoMind


@pytest.fixture()
def mind() -> RepoMind:
    # Deterministic offline config: hashing embeddings, no LLM, no Qdrant.
    return RepoMind(Config(embedding_backend="hashing"))


def make_zip(files: dict[str, str], root: str = "demo-main") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for path, text in files.items():
            zf.writestr(f"{root}/{path}", text)
    return buf.getvalue()


SAMPLE_REPO = {
    "README.md": "# Demo\n\nDemo is a tiny payments service. "
                 "Refunds are processed by the billing module.\n",
    "src/billing.py": (
        "def issue_refund(order_id, amount):\n"
        "    \"\"\"Issue a refund within 5 business days.\"\"\"\n"
        "    return {'order': order_id, 'amount': amount, 'status': 'refunded'}\n"
    ),
    "src/auth.py": (
        "def login(username, password):\n"
        "    \"\"\"Authenticate a user and return a session token.\"\"\"\n"
        "    return check_credentials(username, password)\n"
    ),
    "tests/test_billing.py": (
        "def test_issue_refund():\n"
        "    result = issue_refund('ORD-1', 499)\n"
        "    assert result['status'] == 'refunded'\n"
    ),
    "node_modules/pkg/index.js": "module.exports = 'vendored';",
    "package-lock.json": '{"lockfileVersion": 3}',
    "assets/logo.png": "\x00PNG binary",
}
