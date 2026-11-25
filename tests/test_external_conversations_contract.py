"""Fail-closed typing, export, and recovery seam contracts for external conversations."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import TYPE_CHECKING, cast

import pytest

from loopx.capabilities.native_chat import external_conversations
from loopx.capabilities.native_chat.external_conversations import (
    ChatExternalConversations,
    ExternalRequestDict,
    QUOTA_BACKLOG_BATCH_SIZE,
    as_external_request,
)
from loopx.chat_store import ChatSessionStore, _atomic_write_json

if TYPE_CHECKING:
    from loopx.chat_runtime import ChatRuntimeController

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MODULE_FILES: tuple[Path, ...] = (
    _REPO_ROOT / "loopx/capabilities/native_chat/external_conversations.py",
    _REPO_ROOT / "loopx/capabilities/native_chat/external_conversations_recovery.py",
    _REPO_ROOT / "loopx/capabilities/native_chat/external_conversations_contracts.py",
    _REPO_ROOT / "loopx/capabilities/native_chat/external_mention_recovery.py",
    _REPO_ROOT / "tests/test_external_conversations_contract.py",
)

_CALLER_ERROR_CAPS: dict[str, int] = {
    "loopx/capabilities/native_chat/external_conversations.py": 0,
    "loopx/capabilities/native_chat/external_conversations_recovery.py": 0,
    "loopx/capabilities/native_chat/external_conversations_contracts.py": 0,
    "loopx/capabilities/native_chat/external_mention_recovery.py": 0,
    "loopx/extensions/lark/private_conversations.py": 21,
    "loopx/extensions/lark/private_delivery_discovery.py": 6,
    "loopx/extensions/lark/owner_attention.py": 3,
    "loopx/extensions/lark/steward_reports.py": 5,
    "loopx/extensions/lark/private_progress.py": 8,
    "loopx/extensions/lark/private_steward_triage.py": 1,
    "loopx/extensions/lark/private_web_projection.py": 19,
    "loopx/chat_runtime.py": 27,
    "loopx/chat_server.py": 28,
    "loopx/chat/coordination.py": 1,
    "loopx/chat/session_open.py": 27,
    "loopx/capabilities/native_chat/steward_commands.py": 1,
    "loopx/capabilities/native_chat/codex_adapter.py": 23,
}

_FORBIDDEN_PRIVATE_CONVERSATIONS_REGRESSIONS: tuple[str, ...] = (
    "read_request",
    "recover_failed_request",
    "ExternalRequestDict",
    "ExternalSourceDict",
    "NativeResultRecoveryDict",
    "native_result_recovery",
    "agent_target",
    "Payload",
)

_SUMMARY_SUCCESS_RE = re.compile(r"^Success: no issues found in (\d+) source files?$")
_SUMMARY_FOUND_RE = re.compile(
    r"^Found \d+ errors? in \d+ files? \(checked (\d+) source files?\)$"
)


def _parse_mypy_contract_output(
    proc: subprocess.CompletedProcess[str], *, paths: Sequence[str]
) -> dict[str, list[str]]:
    """Require complete mypy execution and parse per-file diagnostics."""
    if proc.returncode not in (0, 1):
        raise AssertionError(
            f"mypy probe aborted with rc={proc.returncode}: "
            f"stderr={proc.stderr!r}, stdout={proc.stdout!r}"
        )
    if proc.stderr.strip():
        raise AssertionError(f"mypy probe produced non-empty stderr: {proc.stderr!r}")

    lines = [line.rstrip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise AssertionError("mypy probe returned empty stdout without summary line")

    summary = lines[-1]
    checked: int | None = None
    for pattern in (_SUMMARY_SUCCESS_RE, _SUMMARY_FOUND_RE):
        match = pattern.match(summary)
        if match is not None:
            checked = int(match.group(1))
            break
    if checked is None:
        raise AssertionError(f"mypy probe exited before summary line: {summary!r}")
    if checked != len(paths):
        raise AssertionError(
            f"mypy probe checked {checked} files, expected {len(paths)}: {summary!r}"
        )

    errors_by_file: dict[str, list[str]] = {path: [] for path in paths}
    for line in lines[:-1]:
        if ": error:" not in line:
            continue
        file_part = line.split(":", 1)[0]
        if file_part not in errors_by_file:
            raise AssertionError(f"unexpected diagnostic file {file_part!r}: {line!r}")
        errors_by_file[file_part].append(line)
    return errors_by_file


def _run_mypy_contract_probe(
    paths: Sequence[str], *, extra_env: Mapping[str, str] | None = None
) -> dict[str, list[str]]:
    """Run fail-closed mypy check over callers and fail on partial/aborted runs."""
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--no-incremental",
            "--follow-imports=silent",
            *paths,
        ],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return _parse_mypy_contract_output(proc, paths=paths)


def _collect_mypy_contract_errors(
    paths: Sequence[str], *, extra_env: Mapping[str, str] | None = None
) -> dict[str, list[str]]:
    return _run_mypy_contract_probe(paths, extra_env=extra_env)


def test_mypy_contract_probe_rejects_early_exit_or_aborted_run(tmp_path: Path) -> None:
    sample_paths = ("a.py", "b.py")
    with pytest.raises(AssertionError, match="aborted with rc=2"):
        _parse_mypy_contract_output(
            subprocess.CompletedProcess(["mypy"], 2, stdout="", stderr=""),
            paths=sample_paths,
        )
    with pytest.raises(AssertionError, match="non-empty stderr"):
        _parse_mypy_contract_output(
            subprocess.CompletedProcess(
                ["mypy"], 1, stdout="Success: no issues found in 2 source files\n", stderr="MYPYPATH error"
            ),
            paths=sample_paths,
        )
    with pytest.raises(AssertionError, match="before summary line"):
        _parse_mypy_contract_output(
            subprocess.CompletedProcess(
                ["mypy"], 1, stdout="Found 1 error in 1 file (errors prevented further checking)\n", stderr=""
            ),
            paths=sample_paths,
        )
    with pytest.raises(AssertionError, match="checked 1 files, expected 2"):
        _parse_mypy_contract_output(
            subprocess.CompletedProcess(
                ["mypy"], 0, stdout="Success: no issues found in 1 source file\n", stderr=""
            ),
            paths=sample_paths,
        )

    broken_stubs = tmp_path / "stubs"
    (broken_stubs / "loopx").mkdir(parents=True)
    (broken_stubs / "loopx" / "__init__.pyi").write_text("def broken(:\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="aborted with rc=2"):
        _run_mypy_contract_probe(
            ["loopx/capabilities/native_chat/external_conversations.py"],
            extra_env={"MYPYPATH": str(broken_stubs)},
        )


def test_external_conversations_preserves_caller_typing_contracts() -> None:
    paths = tuple(_CALLER_ERROR_CAPS)
    errors_by_file = _collect_mypy_contract_errors(paths)
    for path, max_errors in _CALLER_ERROR_CAPS.items():
        observed = errors_by_file[path]
        assert len(observed) <= max_errors, (
            f"{path} exceeded caller mypy budget {max_errors} with {len(observed)}: {observed}"
        )

    private_errors = "\n".join(errors_by_file["loopx/extensions/lark/private_conversations.py"])
    for forbidden in _FORBIDDEN_PRIVATE_CONVERSATIONS_REGRESSIONS:
        assert forbidden not in private_errors, (
            f"private_conversations.py regressed on {forbidden!r}:\n{private_errors}"
        )


def test_external_conversations_surface_parity_zero_any_and_size() -> None:
    for path in _MODULE_FILES:
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines()
        assert len(lines) < 1000, f"{path} exceeds 1000 LOC ({len(lines)})"
        assert not any(re.search(r"#\s*" + "type:" + r"\s*ignore", line) for line in lines), (
            f"{path} contains type ignore comment"
        )
        tree = ast.parse(src)
        nofollow_nodes = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr == "O_" + "NOFOLLOW"
        ]
        assert not nofollow_nodes, f"{path} contains bare os.O_NOFOLLOW attribute access"
        any_nodes = [
            node
            for node in ast.walk(tree)
            if (isinstance(node, ast.Name) and node.id == "Any")
            or (isinstance(node, ast.Attribute) and node.attr == "Any")
        ]
        assert not any_nodes, f"{path} still references typing.Any ({len(any_nodes)} nodes)"

    required_compat_exports = (
        "ChatExternalConversations",
        "ExternalRequestDict",
        "ExternalSourceDict",
        "NativeResultRecoveryDict",
        "RejectedMentionReplayDict",
        "QUOTA_BACKLOG_BATCH_SIZE",
        "STEWARD_BINDING_ADOPTION_PENDING",
        "datetime",
        "timezone",
        "_atomic_write_json",
        "_read_json",
        "exclusive_file_lock",
        "try_exclusive_file_lock",
        "result_review_evidence",
        "checked_session_home",
        "effect_runtime",
        "_RecoveryDiscoveryReads",
    )
    for export in required_compat_exports:
        assert hasattr(external_conversations, export), f"missing compatibility export: {export}"

    required_methods = (
        "quota_backlog_observer",
        "quota_backlog_pending",
        "context_recovery_observer",
        "context_recovery_candidate",
        "recover_failed_request",
        "native_result_reply",
        "record_native_result_delivery",
        "history_answer_correction_candidate",
        "admit_history_answer",
        "recovery_context",
        "prepare_metadata_review_input",
        "history_answer_context",
        "execute_turn",
        "validate_metadata_review_response",
        "prepare_continuation_input",
        "queued_recovery_context",
        "capture_native_mention",
        "admit",
        "pending",
        "source_controls",
        "read_request",
        "read_backlog_requests",
        "record_delivery",
        "recover",
    )
    for method in required_methods:
        assert callable(getattr(ChatExternalConversations, method, None)), f"missing method: {method}"

    req = ExternalRequestDict({
        "request_ref": "a" * 24,
        "binding_id": "b" * 24,
        "source": {"source_ref": "s" * 24},
        "native_result_recovery": {"turn_id": "t-1", "message_text": "hello"},
        "rejected_mention_replay": {"reason": "none"},
    })
    assert isinstance(req, ExternalRequestDict) and isinstance(req, dict)
    req.update(status="accepted", session_id="sess-1", turn_id="t-1", response="ok")
    assert req["status"] == "accepted"
    assert req["source"]["source_ref"] == "s" * 24
    assert req["native_result_recovery"]["turn_id"] == "t-1"
    copied = deepcopy(req)
    assert isinstance(copied, ExternalRequestDict) and copied["session_id"] == "sess-1"
    narrowed = as_external_request(dict(req))
    assert isinstance(narrowed, dict) and narrowed["request_ref"] == "a" * 24


class _StubBindings:
    controller: object

    def __init__(self) -> None:
        self.controller = None


class _StubProjectContexts:
    def __init__(self) -> None:
        self.conversation_bindings = _StubBindings()


class _StubController:
    def __init__(self, store: ChatSessionStore) -> None:
        self.store = store
        self.project_contexts = _StubProjectContexts()


def test_external_conversations_recovery_and_monkeypatch_seams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ChatSessionStore(tmp_path, startup_maintenance=False)
    core = ChatExternalConversations(cast("ChatRuntimeController", _StubController(store)))
    core.root.mkdir(parents=True, exist_ok=True)

    ref_a = "a" * 24
    ref_b = "b" * 24
    created_at = "2026-01-01T00:00:00+00:00"
    stop_created_at = "2026-01-01T00:01:00+00:00"
    _atomic_write_json(core.root / f"{ref_a}.json", {
        "request_ref": ref_a,
        "binding_id": "bind-1",
        "source": {"source_ref": "src-1"},
        "status": "prepared",
        "capture_origin": "provider_history",
        "command": None,
        "created_at": created_at,
        "message": "m1",
    })
    _atomic_write_json(core.root / f"{ref_b}.json", {
        "request_ref": ref_b,
        "binding_id": "bind-1",
        "source": {"source_ref": "src-1"},
        "status": "command_completed",
        "command": "stop",
        "created_at": stop_created_at,
        "message": "/stop",
    })

    loaded = core.read_request(ref_a)
    assert isinstance(loaded, dict)
    assert loaded["source"]["source_ref"] == "src-1"
    assert [row["request_ref"] for row in core.pending()] == [ref_a, ref_b]

    backlog_rows = list(core.read_backlog_requests([ref_a, ref_b], defer_recovery=False))
    assert len(backlog_rows) == 2
    assert all(isinstance(row, dict) for row in backlog_rows)

    fromisoformat_calls: list[str] = []

    class _CountingDatetime(datetime):
        @classmethod
        def fromisoformat(cls, date_string: str) -> _CountingDatetime:
            fromisoformat_calls.append(date_string)
            parsed = super().fromisoformat(date_string)
            return cls(
                parsed.year,
                parsed.month,
                parsed.day,
                parsed.hour,
                parsed.minute,
                parsed.second,
                parsed.microsecond,
                tzinfo=parsed.tzinfo,
            )

    monkeypatch.setattr(external_conversations, "datetime", _CountingDatetime)
    core.recover()
    observer = core.quota_backlog_observer(use_cache=True)
    assert observer([]) == []
    with pytest.raises(ValueError, match="at most 64"):
        observer([{} for _ in range(QUOTA_BACKLOG_BATCH_SIZE + 1)])

    session = store.create_session(
        goal_id="g-1",
        agent_id="codex",
        executor_endpoint_id="codex",
        adapter_kind="codex_app_server",
        upstream_thread_id="t-1",
        upstream_mode="chat",
    )
    turn, _ = store.create_turn(session["session_id"], client_turn_id="c-1", message="hello")
    store.update_turn(
        session["session_id"],
        turn["turn_id"],
        status="failed",
        error_code="usage_limit_exceeded",
        response=None,
    )
    store.update_session(session["session_id"], active_turn_id=None)
    row_for_quota = {
        "request_ref": "c" * 24,
        "binding_id": "bind-1",
        "source": {"source_ref": "src-1"},
        "session_id": session["session_id"],
        "turn_id": turn["turn_id"],
        "command": None,
        "created_at": created_at,
        "delivery_verified": False,
        "status": "accepted",
    }
    assert core.quota_backlog_observer(source_controls=list)([row_for_quota]) == [True]
    assert observer([row_for_quota]) == [False]
    assert fromisoformat_calls == [stop_created_at]
