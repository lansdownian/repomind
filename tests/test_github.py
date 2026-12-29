import pytest

from conftest import SAMPLE_REPO, make_zip
from repomind.github_ingest import (
    GitHubError,
    download_repo,
    filter_repo_files,
    parse_github_url,
)

FAKE_TOKEN = "github_pat_FAKEtokenForTestsOnly123"


@pytest.mark.parametrize("value,owner,repo,ref", [
    ("https://github.com/lansdownian/resolve-agent", "lansdownian", "resolve-agent", ""),
    ("github.com/owner/repo.git", "owner", "repo", ""),
    ("owner/repo", "owner", "repo", ""),
    ("owner/repo@dev", "owner", "repo", "dev"),
    ("https://github.com/owner/repo/tree/feature/x", "owner", "repo", "feature/x"),
    ("git@github.com:owner/repo.git", "owner", "repo", ""),
])
def test_parse_github_url(value, owner, repo, ref):
    parsed = parse_github_url(value)
    assert (parsed.owner, parsed.repo, parsed.ref) == (owner, repo, ref)


def test_parse_github_url_rejects_garbage():
    with pytest.raises(GitHubError):
        parse_github_url("not a repo at all!!")


def test_filter_skips_vendored_lockfiles_binaries():
    entries = [(p, t.encode("utf-8", "ignore")) for p, t in SAMPLE_REPO.items()]
    files, skipped, notes = filter_repo_files(entries)
    paths = {f.path for f in files}
    assert "src/billing.py" in paths and "README.md" in paths
    assert not any("node_modules" in p for p in paths)
    assert "package-lock.json" not in paths
    assert skipped >= 3 and notes


def test_download_public_repo_no_auth_header():
    seen = {}

    def fetcher(url, headers):
        seen["url"], seen["headers"] = url, headers
        return 200, make_zip(SAMPLE_REPO)

    download = download_repo(parse_github_url("owner/demo"), fetcher=fetcher)
    assert seen["url"] == "https://codeload.github.com/owner/demo/zip/HEAD"
    assert "Authorization" not in seen["headers"]
    assert {f.path for f in download.files} >= {"README.md", "src/billing.py"}


def test_download_private_repo_sends_token_header():
    seen = {}

    def fetcher(url, headers):
        seen["headers"] = headers
        return 200, make_zip(SAMPLE_REPO)

    download = download_repo(
        parse_github_url("owner/secret"), token=FAKE_TOKEN, fetcher=fetcher
    )
    assert seen["headers"]["Authorization"] == f"Bearer {FAKE_TOKEN}"
    assert download.files  # private repo contents indexed


def test_token_never_stored_or_echoed(mind):
    def fetcher(url, headers):
        assert headers["Authorization"] == f"Bearer {FAKE_TOKEN}"
        return 200, make_zip(SAMPLE_REPO)

    source = mind.ingest_github("owner/secret", token=FAKE_TOKEN, fetcher=fetcher)
    # Not in the source record, source list, health, or chat answers.
    assert FAKE_TOKEN not in str(source.to_dict())
    assert FAKE_TOKEN not in str(mind.list_sources())
    assert FAKE_TOKEN not in str(mind.health())
    result = mind.chat("s1", "How are refunds issued?")
    assert FAKE_TOKEN not in result.answer
    assert FAKE_TOKEN not in str(mind.history("s1"))


@pytest.mark.parametrize("status,fragment", [
    (401, "token is invalid"),
    (403, "token is invalid"),
    (404, "token can't see it"),
])
def test_auth_errors_are_friendly_and_token_free(status, fragment):
    def fetcher(url, headers):
        return status, b"{}"

    with pytest.raises(GitHubError) as excinfo:
        download_repo(parse_github_url("owner/secret"),
                      token=FAKE_TOKEN, fetcher=fetcher)
    assert fragment in str(excinfo.value)
    assert FAKE_TOKEN not in str(excinfo.value)


def test_404_public_suggests_token():
    def fetcher(url, headers):
        return 404, b"{}"

    with pytest.raises(GitHubError) as excinfo:
        download_repo(parse_github_url("owner/missing"), fetcher=fetcher)
    assert "private" in str(excinfo.value).lower()
    assert "token" in str(excinfo.value).lower()
