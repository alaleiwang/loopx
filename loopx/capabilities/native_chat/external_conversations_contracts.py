"""Typed request journal contracts and JSON narrowers for external conversations."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal, TypeVar, cast, overload

Payload = dict[str, object]
PayloadView = Mapping[str, object]
EventSink = Callable[[str, Payload], None]
SourceControlsReader = Callable[[], list[Payload]]
SourceObservation = Callable[[Payload], Payload | None]
SourcePreflight = Callable[[Payload], None]
_T = TypeVar("_T")


class ExternalSourceDict(dict[str, object]):
    """Typed view over an external request source payload preserving dict subtype."""

    @overload
    def __getitem__(self, key: Literal["source_ref", "provider_ref"]) -> str: ...
    @overload
    def __getitem__(self, key: Literal["topic_ref"]) -> str | None: ...
    @overload
    def __getitem__(self, key: str) -> object: ...

    def __getitem__(self, key: str) -> object:
        return super().__getitem__(key)


class NativeResultRecoveryDict(dict[str, object]):
    """Typed view over a recovered native-result carrier preserving dict subtype."""

    @overload
    def __getitem__(
        self,
        key: Literal["turn_id", "session_id", "message_id", "message_text", "recovered_at"],
    ) -> str: ...
    @overload
    def __getitem__(self, key: Literal["delivery_verified"]) -> bool: ...
    @overload
    def __getitem__(self, key: str) -> object: ...

    def __getitem__(self, key: str) -> object:
        return super().__getitem__(key)


class RejectedMentionReplayDict(dict[str, object]):
    """Typed view over a rejected-mention replay carrier preserving dict subtype."""

    @overload
    def __getitem__(self, key: Literal["target_turn_id"]) -> str: ...
    @overload
    def __getitem__(self, key: Literal["original_response"]) -> str | None: ...
    @overload
    def __getitem__(self, key: str) -> object: ...

    def __getitem__(self, key: str) -> object:
        return super().__getitem__(key)


class ExternalRequestDict(dict[str, object]):
    """Typed view over external conversation journal records preserving dict subtype."""

    @overload
    def __getitem__(
        self,
        key: Literal[
            "binding_id",
            "client_turn_id",
            "created_at",
            "history_answer_hold",
            "message",
            "origin",
            "profile",
            "request_ref",
            "response",
            "response_code",
            "session_id",
            "status",
            "turn_id",
        ],
    ) -> str: ...
    @overload
    def __getitem__(
        self,
        key: Literal[
            "agent_target",
            "command_argument",
            "commission_resources",
            "context_recovery",
            "mention_capture",
            "mention_delivery",
            "status_snapshot",
        ],
    ) -> dict[str, object]: ...
    @overload
    def __getitem__(self, key: Literal["source"]) -> ExternalSourceDict: ...
    @overload
    def __getitem__(self, key: Literal["native_result_recovery"]) -> NativeResultRecoveryDict: ...
    @overload
    def __getitem__(self, key: Literal["rejected_mention_replay"]) -> RejectedMentionReplayDict: ...
    @overload
    def __getitem__(self, key: str) -> object: ...

    def __getitem__(self, key: str) -> object:
        return super().__getitem__(key)


def _as_dict(value: object, *, message: str = "expected object payload") -> Payload:
    if not isinstance(value, dict):
        raise ValueError(message)
    return cast(Payload, value)


def as_external_request(value: object, *, message: str = "expected object payload") -> ExternalRequestDict:
    """Narrow a parsed JSON object as ExternalRequestDict without changing runtime dict identity."""
    return cast(ExternalRequestDict, _as_dict(value, message=message))


def _opt_dict(value: object) -> Payload | None:
    return cast(Payload, value) if isinstance(value, dict) else None


def _dict_or_empty(value: object) -> Payload:
    return cast(Payload, value) if isinstance(value, dict) else {}


def _opt_dict_list(value: object) -> list[Payload] | None:
    return [cast(Payload, item) for item in value if isinstance(item, dict)] if isinstance(value, list) else None


def _dict_list(value: object) -> list[Payload]:
    return _opt_dict_list(value) or []


def _str_list(value: object) -> list[str]:
    return [str(item) for item in value] if isinstance(value, list) else []


def _strip_attachments(mapping: PayloadView) -> Payload:
    return {key: value for key, value in mapping.items() if key != "attachments"}
