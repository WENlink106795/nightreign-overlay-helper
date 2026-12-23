"""File IPC for the detached Steam identity/recovery worker.

Stopping the Qt application requests restoration; it never terminates the worker.
The native process owns the durable journal and all Steam/account operations.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from nightreign_overlay.core.log import get_logger
from nightreign_overlay.core.steam import valid_steam_id
from nightreign_overlay.plugins.p2p_latency.api import helper_path as resolve_helper_path

from .paths import identity_directory

log = get_logger(__name__)
info, warning = log.info, log.warning

_STATES = {"idle", "preparing", "blocked", "restoring", "restored", "recovery_pending", "error"}
_FINAL = {"restored", "error"}
_STEAM_LIFECYCLE = "recovery_only_v3"
_MATCH_LIFECYCLE = "match_hold_v5"
_WORKER_GRACE_SECONDS = 30
_BUSY = {"preparing", "blocked", "restoring", "recovery_pending"}
_DIAGNOSTIC_CODES = {
    "browser_start",
    "page_timeout",
    "page_controls",
    "page_account",
    "page_preblocked",
    "prepare_cancelled",
    "steam_account",
    "peer_departed",
    "relationship_excluded",
    "journal_write",
    "prepare_unknown",
    "steam_connect",
    "block_unconfirmed",
    "recovery_stopped",
}


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as output:
            json.dump(value, output, ensure_ascii=False)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict | None:
    try:
        if path.stat().st_size > 65536:
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _launch_worker(path: Path, slot=None):
    environment = dict(os.environ)
    environment.pop("SteamAppId", None)
    environment.pop("SteamGameId", None)
    environment["NROH_IDENTITY_DIR"] = str(identity_directory().resolve())
    options = dict(
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        cwd=str(path.parent),
        env=environment,
    )
    if os.name == "nt":
        options["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    args = ["--identity-worker"] if slot is None else ["--match-worker", str(slot)]
    return subprocess.Popen([str(path), *args], **options)


def _is_valid_target_id(steam_id: str) -> bool:
    """Validate SteamID64 individual account bounds before writing any worker request."""
    return (
        len(steam_id) == 17
        and steam_id.isascii()
        and steam_id.isdigit()
        and 76561197960265728 <= int(steam_id) <= 76561202255233023
    )


def _is_status_fresh(value: dict) -> bool:
    """Return True when ``updated_at`` is within the worker heartbeat freshness window."""
    try:
        age = (datetime.now(UTC) - datetime.fromisoformat(value["updated_at"])).total_seconds()
    except (KeyError, ValueError, TypeError):
        return False
    return -5 <= age < 8


class IdentityBridge(QObject):
    changed = pyqtSignal(object)
    recoveryStopped = pyqtSignal(str, str)

    def __init__(self, parent=None, *, slot=None):
        super().__init__(parent)
        if slot not in (None, 0, 1):
            raise ValueError("invalid match worker slot")
        self._slot = slot
        self.hold_target = ""
        self.expected_account = ""
        self._requests_enabled = False
        self._root = identity_directory() if slot is None else identity_directory() / f"match-{slot}"
        self._lifecycle = _STEAM_LIFECYCLE if slot is None else _MATCH_LIFECYCLE
        self._client = uuid.uuid4().hex
        # Stops that predate this application session remain diagnostic evidence only.
        self._historical_stops = {
            record.get("transaction")
            for path in (*self._root.glob("recovery-stopped-*.json"), *self._root.glob("journal-*.json"))
            if (record := _read_json(path))
            and record.get("recovery_stopped") is True
            and isinstance(record.get("transaction"), str)
        }
        self._reported_stops = set()
        self._notified_targets = set()
        self._pending: str | None = None
        self._pending_since = 0.0
        self._started = False
        self._last_launch = -100.0
        self._last_lease = -100.0
        self._last_compatible_seen = float("-inf")
        self._poll_reason = "starting"
        self._worker = None
        self._worker_path = None
        self._last_status_log = None
        self._last_start_log = (None, -100.0)
        self._last_failure_log = (None, -100.0)
        self._compatible_worker = False
        self.status = {
            "state": "idle",
            "target": "",
            "transaction": "",
            "message": "队友身份识别尚未启动",
            "accepts_begin": False,
        }
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._poll)

    def start(self):
        """Start/reconnect to the worker, including recovery when the game is closed."""
        self._started = True
        self._timer.start()
        self._poll()

    def set_requests_enabled(self, enabled):
        self._requests_enabled = bool(enabled) and self._slot is not None
        if self._started:
            self._poll()

    def _has_work(self):
        """A corrupt journal is work too: preserve it and expose recovery pending."""
        if self._pending or (self._root / "active-request.json").exists():
            return True
        if any((self._root / "requests").glob("*.json")):
            return True
        for path in self._root.glob("journal-*.json"):
            record = _read_json(path)
            if record is None or (
                record.get("recovery_needed") is not False and not record.get("recovery_stopped")
            ):
                return True
        return False

    def begin(self, steam_id) -> bool:
        """Queue a single identity/block transaction when a compatible worker accepts work."""
        steam_id = str(steam_id)
        if not self._can_target(steam_id) or not self._started or self._pending is not None:
            return False
        self._poll()
        if not self._worker_accepts_begin():
            return False
        transaction = uuid.uuid4().hex
        try:
            _write_json(
                self._root / "requests" / (transaction + ".json"),
                {
                    "transaction": transaction,
                    "target": steam_id,
                    "client": self._client,
                    "created_at": datetime.now(UTC).isoformat(),
                    "expected_account": self.expected_account,
                },
            )
        except OSError:
            self._set("error", "无法保存识别请求，尚未操作 Steam", steam_id, transaction)
            return False
        self._pending = transaction
        self._pending_since = time.monotonic()
        # Synchronous: the matcher can capture the transaction immediately on return.
        self._set("preparing", "正在确认队友和原始通信状态", steam_id, transaction)
        return True

    def _can_target(self, steam_id: str) -> bool:
        """Verify requests are enabled, account is valid, and target is a distinct valid SteamID."""
        return (
            self._requests_enabled
            and valid_steam_id(self.expected_account)
            and self.expected_account != steam_id
            and _is_valid_target_id(steam_id)
        )

    def _worker_accepts_begin(self) -> bool:
        """Check whether a freshly polled compatible worker is ready for a new request."""
        return (
            self._pending is None
            and self._compatible_worker
            and bool(self.status.get("accepts_begin"))
            and self.status["state"] in {"idle", "restored", "error"}
        )

    def restore(self):
        self.hold_target = ""
        # Terminal telemetry retains the last transaction ID. It is history,
        # not a pending action; never turn verified completion back into recovery.
        if self._pending is None and self.status.get("state") in {"idle", "restored", "error"}:
            return
        transaction = self._pending or self.status.get("transaction", "")
        if not transaction or len(transaction) != 32 or transaction in self._historical_stops:
            return
        try:
            _write_json(self._root / ("restore-" + transaction + ".json"), {"transaction": transaction})
            self._set("restoring", "已请求立即恢复通信", self.status.get("target", ""), transaction)
        except OSError:
            self._set(
                "recovery_pending",
                "无法发送提前恢复请求；独立组件仍会按时恢复通信",
                self.status.get("target", ""),
                transaction,
            )

    @property
    def pending(self):
        return self._pending is not None

    def authorize_hold(self, steam_id):
        if self.hold_target != steam_id:
            self.hold_target = steam_id
            self._last_lease = -100.0

    def stop(self):
        """Leave recovery running after the parent app closes; never terminate it."""
        if self.status["state"] in {"preparing", "blocked", "restoring", "recovery_pending"} or self._pending:
            self.restore()
        self._started = False
        self._requests_enabled = False
        self._compatible_worker = False
        self._timer.stop()
        self._drop_lease()

    def _drop_lease(self):
        # A pre-on-demand worker owns the same singleton. Renewing our lease
        # would keep its eager Steam session alive indefinitely after upgrade.
        self._last_lease = -100.0
        with suppress(OSError):
            (self._root / "clients" / (self._client + ".json")).unlink(missing_ok=True)

    def _set(self, state: str, message: str, target: str = "", transaction: str = "", **extra):
        value = dict(
            state=state, message=message, target=target, transaction=transaction, accepts_begin=False, **extra
        )
        if value != self.status:
            self.status = value
            self.changed.emit(dict(value))

    def _apply(self, value: dict, *, allow_begin=False):
        if value.get("state") not in _STATES:
            return
        result = {key: value.get(key, "") for key in ("state", "target", "transaction", "message")}
        code = value.get("diagnostic_code", "")
        result["diagnostic_code"] = code if isinstance(code, str) and code in _DIAGNOSTIC_CODES else ""
        result["accepts_begin"] = (
            allow_begin and self._requests_enabled and bool(value.get("accepts_begin", False))
        )
        if result != self.status:
            self.status = result
            self.changed.emit(dict(result))

    def _poll(self):
        if not self._started:
            return
        try:
            self._poll_worker()
        finally:
            # Only allowlisted state and booleans enter diagnostics. The UI may
            # contain player IDs or remote error text; none of that is logged.
            diagnostic = (
                self.status.get("state") if self.status.get("state") in _STATES else "unknown",
                self._compatible_worker,
                bool(self.status.get("accepts_begin")),
                self._pending is not None,
                self.status.get("diagnostic_code", ""),
                self._poll_reason,
            )
            if diagnostic != self._last_status_log:
                self._last_status_log = diagnostic
                state, compatible, accepts, pending, code, heartbeat = diagnostic
                info(
                    f"Identity worker state={state} compatible={compatible} accepts_begin={accepts} "
                    f"pending={pending} slot={self._slot if self._slot is not None else 'legacy'} "
                    f"reason={code or 'none'} heartbeat={heartbeat}"
                )

    def _warn_worker(self, reason, helper, exitcode=None):
        # A failed child may be retried every five seconds. Keep the first
        # failure and changed exit codes, but repeat identical warnings at most
        # once per thirty seconds. Never include exception or stderr contents.
        key = (reason, str(helper), exitcode)
        previous, logged_at = self._last_failure_log
        now = time.monotonic()
        if key != previous or now - logged_at >= 30:
            self._last_failure_log = (key, now)
            suffix = f" exitcode={exitcode}" if exitcode is not None else ""
            warning(f"Identity worker {reason}: helper={helper}{suffix}")

    def _poll_worker(self) -> None:
        """Inspect stop markers, worker heartbeat, durable results, and launch/grace policy."""
        now = time.monotonic()
        self._process_recovery_stops()
        self._poll_reason = "status_missing"
        self._reap_exited_worker()
        self._compatible_worker = False
        if self._should_idle_without_worker():
            return
        # Capability must be observed before writing any heartbeat. In
        # particular, stale status may still belong to a live legacy owner;
        # starting another process does not mean we won its singleton lock.
        value, fresh = self._read_effective_status()
        completion = self._consume_pending_result()
        if fresh and value is not None:
            if self._handle_fresh_status(value, completion, now):
                return
        elif self._in_worker_outage_grace(value, now):
            # A status-file read gap is not proof of parent death or teammate
            # departure. Keep this already verified owner's lease for 30s;
            # no new request can use a stale capability acknowledgement.
            self._poll_reason = "worker_outage_grace"
            self.status["accepts_begin"] = False
            self._renew_lease(now)
            return
        else:
            self._drop_lease()
        self._downgrade_stale_accepts_begin()
        self._launch_worker_if_needed(now)

    def _process_recovery_stops(self) -> None:
        """Apply current-session supervisor stop files and emit one notification per target."""
        for path in self._root.glob("recovery-stopped-*.json"):
            record = _read_json(path)
            if not record or record.get("recovery_stopped") is not True:
                continue
            transaction = record.get("transaction", "")
            if (
                not isinstance(transaction, str)
                or len(transaction) != 32
                or transaction in self._historical_stops
            ):
                continue
            self._apply_recovery_stop(record, transaction)

    def _apply_recovery_stop(self, record: dict, transaction: str) -> None:
        """Surface a stopped recovery transaction and deduplicate user notifications."""
        matches_active = (
            self._pending == transaction
            or self.status.get("transaction") == transaction
            or (transaction not in self._reported_stops and not self._has_work())
        )
        if matches_active:
            if self._pending == transaction:
                self._pending = None
            self._apply(
                dict(
                    state="error",
                    target=record.get("target", ""),
                    transaction=transaction,
                    diagnostic_code="recovery_stopped",
                    message="无法正常恢复，请手动查看并解除屏蔽",
                )
            )
        if transaction not in self._reported_stops:
            self._reported_stops.add(transaction)
            target = record.get("target", "")
            if target not in self._notified_targets:
                self._notified_targets.add(target)
                self.recoveryStopped.emit(transaction, target)

    def _reap_exited_worker(self) -> None:
        """Log unexpected child process exits without touching stderr contents."""
        if self._worker is None:
            return
        exitcode = self._worker.poll()
        if isinstance(exitcode, int):
            self._warn_worker("process exited", self._worker_path, exitcode)
            self._worker = None

    def _should_idle_without_worker(self) -> bool:
        """Drop lease and stay idle when requests are disabled and no recovery work exists."""
        if self._requests_enabled or self._has_work():
            return False
        self._drop_lease()
        # Read a completed result below before idling; idle is not proof of restoration.
        if not self._pending and self.status["state"] in {"idle", "restored", "error"}:
            if self.status.get("accepts_begin"):
                self.status = dict(self.status, accepts_begin=False)
                self.changed.emit(dict(self.status))
            return True
        return False

    def _read_effective_status(self) -> tuple[dict | None, bool]:
        """Read ``status.json``, apply stop overrides, and return ``(status, is_fresh)``."""
        value = _read_json(self._root / "status.json")
        if value and value.get("transaction") in self._historical_stops:
            # A terminal task heartbeat can outlive its stopped journal. Do not
            # replay its error/restoring state or accept its old capability.
            value = dict(
                value,
                state="idle",
                target="",
                transaction="",
                diagnostic_code="",
                accepts_begin=False,
                message="历史恢复事务已停止；等待组件就绪",
            )
        if value and value.get("transaction") in self._reported_stops:
            # A final task heartbeat may outlive its supervisor's stop decision.
            value = dict(
                value,
                state="error",
                accepts_begin=False,
                diagnostic_code="recovery_stopped",
                message="无法正常恢复，请手动查看并解除屏蔽",
            )
        if not value or value.get("state") not in _STATES:
            return value, False
        self._poll_reason = "status_expired"
        return value, _is_status_fresh(value)

    def _consume_pending_result(self) -> dict | None:
        """Consume a durable terminal result file for the active pending transaction."""
        if not self._pending:
            return None
        result = _read_json(self._root / "results" / (self._pending + ".json"))
        if result and result.get("transaction") == self._pending and result.get("state") in _FINAL:
            self._pending = None
            self._apply(result)
            return result
        return None

    def _handle_fresh_status(self, value: dict, completion: dict | None, now: float) -> bool:
        """Process a fresh worker heartbeat; return True if polling is finished for this tick."""
        if self._pending and value.get("transaction") == self._pending and value.get("state") in _FINAL:
            self._pending = None
            self._apply(value)
        if value.get("steam_lifecycle") != self._lifecycle:
            self._reject_incompatible_lifecycle(value)
            return True
        exiting = value.get("worker_exiting") is True
        self._poll_reason = "worker_exiting" if exiting else "fresh"
        if not exiting:
            self._last_compatible_seen = now
            if not self._renew_lease(now):
                return True
            self._compatible_worker = True
        else:
            self._drop_lease()
        if self._detect_lost_pending_request(value, now):
            return True
        self._apply_fresh_status_update(value, completion, exiting=exiting)
        return not exiting

    def _reject_incompatible_lifecycle(self, value: dict) -> None:
        """Reject heartbeats from an older worker contract without renewing our lease."""
        self._poll_reason = "old_lifecycle"
        self._last_compatible_seen = float("-inf")
        self._drop_lease()
        state = (
            "recovery_pending"
            if self._pending or value["state"] in _BUSY
            else "restored"
            if value["state"] == "restored"
            else "error"
        )
        self._set(
            state,
            "检测到旧版身份组件；请关闭旧版助手，等待组件完成恢复并自动退出，新识别已暂停",
            value.get("target") or self.status.get("target", ""),
            self._pending or value.get("transaction", ""),
        )

    def _detect_lost_pending_request(self, value: dict, now: float) -> bool:
        """Fail a timed-out request only when the worker is idle and no disk claim/journal exists."""
        if (
            self._pending
            and now - self._pending_since > 30
            and value.get("state") == "idle"
            and not (self._root / "requests" / (self._pending + ".json")).exists()
            and not self._pending_on_disk()
        ):
            lost = self._pending
            self._pending = None
            self._set(
                "error", "识别请求未完成，未发现待恢复操作；可以重试", self.status.get("target", ""), lost
            )
            return True
        return False

    def _apply_fresh_status_update(self, value: dict, completion: dict | None, *, exiting: bool) -> None:
        """Apply worker status while giving durable completion diagnostics one poll to be seen."""
        if (
            completion is not None
            and self.status.get("diagnostic_code")
            and value.get("state") in {"idle", "restored", "error"}
        ):
            # Give the controller/log one poll to observe a durable result
            # even if the worker has already returned to idle.
            self._apply(completion)
        elif (
            self._pending is None
            or value.get("transaction") == self._pending
            or value.get("state") == "recovery_pending"
        ):
            self._apply(value, allow_begin=not exiting)

    def _in_worker_outage_grace(self, value: dict | None, now: float) -> bool:
        """Keep a verified blocked/preparing worker's lease for 30s across brief status gaps."""
        return (
            now - self._last_compatible_seen < _WORKER_GRACE_SECONDS
            and self.status.get("state") in {"preparing", "blocked"}
            and (value is None or value.get("steam_lifecycle") == self._lifecycle)
        )

    def _downgrade_stale_accepts_begin(self) -> None:
        """Revoke begin capability once a previously fresh worker heartbeat expires."""
        if self.status.get("accepts_begin"):
            self._set(
                "recovery_pending" if self._pending else "preparing",
                "正在等待恢复组件确认版本",
                self.status.get("target", ""),
                self._pending or self.status.get("transaction", ""),
            )

    def _launch_worker_if_needed(self, now: float) -> None:
        """Throttled launch of the detached native recovery worker when work or requests exist."""
        if now - self._last_launch < 5 or (not self._requests_enabled and not self._has_work()):
            return
        self._last_launch = now
        helper = resolve_helper_path()
        if not helper.is_file():
            self._warn_worker("file missing", helper)
            self._set("error", "未找到支持队友身份识别的联机组件")
            return
        try:
            previous, logged_at = self._last_start_log
            if previous != str(helper) or now - logged_at >= 30:
                self._last_start_log = (str(helper), now)
                info(f"Starting identity worker: helper={helper}")
            self._worker = (
                _launch_worker(helper) if self._slot is None else _launch_worker(helper, self._slot)
            )
            self._worker_path = helper
            self._set(
                "recovery_pending" if self._pending else "preparing",
                "正在连接独立恢复组件",
                self.status.get("target", ""),
                self._pending or self.status.get("transaction", ""),
            )
        except OSError:
            self._warn_worker("launch failed", helper)
            self._set("error", "无法启动身份识别组件；请重新打开应用以继续恢复")

    def _renew_lease(self, now):
        if now - self._last_lease < 1:
            return True
        try:
            _write_json(
                self._root / "clients" / (self._client + ".json"),
                {
                    "client": self._client,
                    "hold_target": self.hold_target,
                    "expected_account": self.expected_account,
                },
            )
            self._last_lease = now
            return True
        except OSError:
            if (
                self.status.get("state") in {"preparing", "blocked"}
                and self.hold_target
                and 0 <= now - self._last_lease < _WORKER_GRACE_SECONDS
            ):
                # A single locked-file/write failure must not change blocked
                # telemetry into recovery_pending and make the controller
                # publish an empty target on the next successful heartbeat.
                self._poll_reason = "lease_write_grace"
                self.status["accepts_begin"] = False
                return False
            self._set(
                "recovery_pending",
                "无法更新识别组件状态；已有恢复操作会独立继续",
                self.status.get("target", ""),
                self._pending or self.status.get("transaction", ""),
            )
            return False

    def _pending_on_disk(self) -> bool:
        claim = _read_json(self._root / "active-request.json")
        if claim and claim.get("transaction") == self._pending:
            return True
        for path in self._root.glob("journal-*.json"):
            journal = _read_json(path)
            if journal is None or (
                journal.get("transaction") == self._pending
                and journal.get("recovery_needed")
                and not journal.get("recovery_stopped")
            ):
                return True
        return False
