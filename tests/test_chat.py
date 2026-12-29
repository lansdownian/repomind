from conftest import SAMPLE_REPO, make_zip
from repomind.memory import SessionMemory, rewrite_query
from repomind.models import ChatTurn


def _ingest_sample(mind):
    def fetcher(url, headers):
        return 200, make_zip(SAMPLE_REPO)

    return mind.ingest_github("owner/demo", fetcher=fetcher)


def test_chat_grounded_with_citations(mind):
    _ingest_sample(mind)
    result = mind.chat("s1", "How does the billing module issue refunds?")
    assert result.grounded
    assert result.citations
    assert any("billing" in c for c in result.citations)
    assert "refund" in result.answer.lower()


def test_followup_uses_memory(mind):
    _ingest_sample(mind)
    mind.chat("s1", "How does the billing module issue refunds?")
    follow = mind.chat("s1", "What about its tests?")
    # The rewrite must pull billing context into the vague follow-up.
    assert "billing" in follow.rewritten_query.lower()
    assert follow.grounded
    assert any("test" in c for c in follow.citations)


def test_sessions_are_isolated(mind):
    _ingest_sample(mind)
    mind.chat("alice", "How does the billing module issue refunds?")
    other = mind.chat("bob", "What about its tests?")
    assert "billing" not in other.rewritten_query.lower()


def test_weak_retrieval_refuses_instead_of_hallucinating(mind):
    _ingest_sample(mind)
    result = mind.chat("s1", "What is the capital of France and its population?")
    assert not result.grounded
    assert "couldn't find" in result.answer.lower()


def test_chat_before_ingestion(mind):
    result = mind.chat("s1", "What does this repo do?")
    assert not result.grounded
    assert "ingest" in result.answer.lower()


def test_document_chat_with_page_citation(mind):
    mind.ingest_document(
        "policy.md",
        b"# Policy\n\nEmployees get 24 days of annual leave per year.\n",
    )
    result = mind.chat("s1", "How many days of annual leave do employees get?")
    assert result.grounded
    assert "24 days" in result.answer
    assert any("policy.md" in c for c in result.citations)


def test_memory_window_is_bounded():
    memory = SessionMemory(max_turn_pairs=2)
    for i in range(6):
        memory.add("s", ChatTurn(role="user", content=f"m{i}"))
    assert len(memory.history("s")) == 4


def test_rewrite_standalone_question_unchanged():
    history = [ChatTurn(role="user", content="How do refunds work in billing?")]
    q = "Describe the authentication flow and session token handling in detail"
    assert rewrite_query(q, history) == q
