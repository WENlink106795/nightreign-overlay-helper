"""Read-only presentation of communication operations; never controls Steam."""

from __future__ import annotations

from dataclasses import dataclass, replace

HISTORY_SECONDS = 120
HISTORY_LIMIT = 4

_ACTIVE_STATES: dict[str, tuple[str, str, bool]] = {
    "blocked": ("blocked", "已屏蔽", True),
    "restoring": ("restoring", "解除中", True),
    "recovery_pending": ("recovery_pending", "恢复待重试", True),
}

_ERROR_CODE_STATES: dict[str, tuple[str, str, bool]] = {
    "recovery_stopped": ("recovery_stopped", "自动恢复失败 · 请手动解除", False),
    "page_preblocked": ("preblocked", "原有屏蔽 · 不解除", False),
    "relationship_excluded": ("relationship_skipped", "关系不符 · 已跳过", False),
}


@dataclass(frozen=True)
class PeerBlockStatus:
    """User-facing communication hold status for a single Steam peer."""

    steam_id: str
    name: str
    state: str
    text: str
    detail: str = ""
    active: bool = False
    pending: bool = False
    updated_at: float = 0


@dataclass(frozen=True)
class _StatusEntry:
    """Normalized display fields ready to be recorded for a target SteamID."""

    state: str
    text: str
    detail: str
    pending: bool


def block_status_color(state: str) -> str:
    """Map a presentation state name to its HUD badge color."""
    if state in {"blocked", "restored"}:
        return "#78cf91"
    if state in {"failed", "recovery_stopped", "retry_wait", "recovery_pending", "unconfirmed"}:
        return "#f3ca72"
    return "#aebec9"


def _is_valid_target(target: object) -> bool:
    """Return True when ``target`` looks like a 17-digit ASCII SteamID64."""
    return isinstance(target, str) and len(target) == 17 and target.isascii() and target.isdecimal()


def _classify_worker_state(
    state: str,
    code: str,
    *,
    assigned_target: str,
    request_pending: bool,
    previous: PeerBlockStatus | None,
) -> tuple[str, str, bool] | None:
    """Translate raw worker IPC state and diagnostic code into ``(display_state, text, pending)``."""
    if state in _ACTIVE_STATES:
        return _ACTIVE_STATES[state]
    if state == "preparing":
        # A restarted bridge can report connection preparation with the previous target;
        # ignore it unless a live assignment or pending request backs it.
        if not assigned_target and not request_pending and previous and not previous.pending:
            return None
        if assigned_target or request_pending:
            return ("preparing", "准备屏蔽", True)
        return ("unconfirmed", "通信待确认", True)
    if state == "restored":
        if code == "block_unconfirmed":
            return ("failed", "屏蔽未完成 · 已解除", False)
        return ("restored", "已解除", False)
    if state == "error":
        if code in _ERROR_CODE_STATES:
            return _ERROR_CODE_STATES[code]
        if request_pending:
            return ("unconfirmed", "恢复待确认", True)
        return ("failed", "屏蔽未完成", False)
    return None


def _waiting_status_for_peer(peer, *, fresh: bool, recovering: bool) -> tuple[str, str]:
    """Classify a connected peer that has no recorded worker status yet."""
    if peer.relationship in {3, 6}:
        return ("friend_skipped", "好友跳过")
    if peer.relationship == 5:
        return ("preblocked", "原有屏蔽 · 不解除")
    if peer.relationship != 0:
        return ("relationship_skipped", "关系未确认 · 已跳过")
    if not fresh:
        return ("waiting", "等待队友同步")
    if peer.state != "connected" or type(peer.ping_ms) is not int or peer.ping_ms < 0:
        return ("waiting", "等待有效延迟")
    if recovering:
        return ("waiting", "等待其他恢复完成")
    return ("waiting", "等待屏蔽组件")


class BlockStatusTracker:
    """Keep per-target results after a worker slot returns to idle or is reused.

    A blank supervisor heartbeat may continue a previously observed operation,
    but never proves its success. No journals or remote state are read here.
    """

    def __init__(self) -> None:
        self.records: dict[str, PeerBlockStatus] = {}
        self._seen: dict[int, tuple] = {}
        self._owners: dict[int, str] = {}
        self._completed: dict[int, str] = {}

    def observe(self, source, status, assigned_target, request_pending, now) -> None:
        """Ingest one worker slot's latest IPC status dictionary."""
        signature = tuple(
            status.get(key, "") for key in ("state", "target", "transaction", "diagnostic_code", "message")
        )
        if self._seen.get(source) == signature:
            return
        self._seen[source] = signature
        state, raw_target, transaction, code, detail = signature
        target = raw_target or assigned_target or self._owners.get(source, "")
        if not _is_valid_target(target):
            return
        previous = self.records.get(target)
        if state == "idle":
            self._handle_idle(target, previous, request_pending, now)
            return
        # A blank, unassociated component error must not revive a completed
        # target merely because this worker previously handled it.
        if not raw_target and not assigned_target and (not previous or not previous.pending):
            return
        if transaction and self._completed.get(source) == transaction and state in {"preparing", "blocked"}:
            return
        self._owners[source] = target
        classified = _classify_worker_state(
            state,
            code,
            assigned_target=assigned_target,
            request_pending=request_pending,
            previous=previous,
        )
        if classified is None:
            return
        display_state, text, pending = classified
        if state in {"restored", "error"} and not pending and transaction:
            self._completed[source] = transaction
        self._record(target, _StatusEntry(display_state, text, detail, pending), now)

    def _handle_idle(
        self, target: str, previous: PeerBlockStatus | None, request_pending: bool, now: float
    ) -> None:
        """Idle is not proof of unblock; downgrade unresolved pending entries to unconfirmed."""
        if previous and previous.pending and not request_pending:
            entry = _StatusEntry(
                "unconfirmed", "恢复待确认", "组件已空闲，尚未收到该队友的解除成功结果", True
            )
            self._record(target, entry, now)

    def _record(self, target: str, entry: _StatusEntry, now: float) -> None:
        """Upsert a per-SteamID status record while preserving the last known player name."""
        previous = self.records.get(target)
        self.records[target] = PeerBlockStatus(
            target,
            previous.name if previous else target,
            entry.state,
            entry.text,
            entry.detail,
            False,
            entry.pending,
            now,
        )

    def snapshot(self, peers, *, enabled, retry_at, fresh, recovering, now) -> dict[str, PeerBlockStatus]:
        """Build an immutable display snapshot for current peers plus recent/pending history."""
        result: dict[str, PeerBlockStatus] = {}
        for target, peer in peers.items():
            record = self.records.get(target)
            if record is not None:
                # Names belong to SteamID, never the worker slot.
                record = replace(record, name=peer.name, active=True)
                self.records[target] = record
                if record.state == "failed" and target in retry_at and enabled and peer.relationship == 0:
                    record = replace(record, state="retry_wait", text="失败待重试")
                result[target] = record
            elif enabled:
                state, text = _waiting_status_for_peer(peer, fresh=fresh, recovering=recovering)
                result[target] = PeerBlockStatus(target, peer.name, state, text, active=True)
        self._retain_absent_records(peers, result, now)
        return result

    def _retain_absent_records(self, peers: dict, result: dict[str, PeerBlockStatus], now: float) -> None:
        """Retain pending, permanently stopped, and bounded recent history for departed peers."""
        absent = sorted(
            (record for target, record in self.records.items() if target not in peers),
            key=lambda record: record.updated_at,
            reverse=True,
        )
        retained = 0
        for record in absent:
            within_history = now - record.updated_at < HISTORY_SECONDS and retained < HISTORY_LIMIT
            if record.pending or record.state == "recovery_stopped" or within_history:
                result[record.steam_id] = replace(record, active=False)
                if not record.pending:
                    retained += 1
            else:
                del self.records[record.steam_id]
