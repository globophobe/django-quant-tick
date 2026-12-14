from datetime import datetime, timedelta
from typing import Self
from uuid import uuid4

from django.conf import settings
from django.db import close_old_connections, connection, models
from django.db.models import Q
from django.utils import timezone
from django.utils.translation import gettext_lazy as _

from quant_tick.constants import Exchange, TaskType

from .symbols import Symbol

QUANT_TICK_TASK_BACKOFF_BASE = timedelta(minutes=10)
QUANT_TICK_TASK_BACKOFF_CAP = timedelta(hours=1)
QUANT_TICK_TASK_BACKOFF_MULTIPLIER = 2
QUANT_TICK_TASK_LOCK_LEASE = timedelta(hours=1)
TASK_STATE_EXCHANGE_ALL = "all"
TASK_STATE_EXCHANGE_CHOICES = ((TASK_STATE_EXCHANGE_ALL, _("All")), *Exchange.choices)


def _as_timedelta(value: float | timedelta | None, default: timedelta) -> timedelta:
    """Coerce a setting value to timedelta."""
    if value is None:
        return default
    if isinstance(value, timedelta):
        return value
    return timedelta(seconds=int(value))


def get_task_backoff(count: int) -> timedelta:
    """Get exponential task backoff for a consecutive error count."""
    if count <= 0:
        return timedelta(0)
    base = _as_timedelta(
        getattr(settings, "QUANT_TICK_TASK_BACKOFF_BASE_SECONDS", None),
        QUANT_TICK_TASK_BACKOFF_BASE,
    )
    cap = _as_timedelta(
        getattr(settings, "QUANT_TICK_TASK_BACKOFF_CAP_SECONDS", None),
        QUANT_TICK_TASK_BACKOFF_CAP,
    )
    multiplier = max(
        1,
        int(
            getattr(
                settings,
                "QUANT_TICK_TASK_BACKOFF_MULTIPLIER",
                QUANT_TICK_TASK_BACKOFF_MULTIPLIER,
            )
        ),
    )
    backoff = base
    for _idx in range(1, count):
        backoff *= multiplier
        if backoff >= cap:
            return cap
    return min(backoff, cap)


def get_task_lock_lease() -> timedelta:
    """Get the lock lease duration for a task run."""
    return _as_timedelta(
        getattr(settings, "QUANT_TICK_TASK_LOCK_LEASE_SECONDS", None),
        QUANT_TICK_TASK_LOCK_LEASE,
    )


def close_old_task_connections() -> None:
    # A caller's open transaction must keep its connection and row locks.
    if not connection.in_atomic_block:
        close_old_connections()


class TaskState(models.Model):
    """Per-task lock and backoff state."""

    exchange = models.CharField(
        _("exchange"),
        choices=TASK_STATE_EXCHANGE_CHOICES,
        max_length=255,
    )
    api_symbol = models.CharField(
        _("API symbol"),
        max_length=255,
    )
    task_type = models.CharField(
        _("task type"),
        choices=TaskType.choices,
        max_length=255,
    )
    recent_error_at = models.DateTimeField(
        _("recent error"),
        help_text=_("Last task error time used for observability."),
        null=True,
        blank=True,
    )
    recent_error_count = models.PositiveIntegerField(
        _("recent error count"),
        help_text=_("Consecutive task errors used to determine exponential backoff."),
        default=0,
    )
    next_fetch_at = models.DateTimeField(
        _("next fetch at"),
        help_text=_("Do not run this task before this time if backoff is active."),
        null=True,
        blank=True,
    )
    locked_until = models.DateTimeField(
        _("locked until"),
        help_text=_("Lease expiry for preventing overlapping task runs."),
        null=True,
        blank=True,
    )
    lock_token = models.UUIDField(_("lock token"), null=True, blank=True)

    @classmethod
    def for_symbol(cls, task_type: TaskType, symbol: Symbol) -> Self:
        state, _ = cls.objects.get_or_create(
            task_type=task_type, exchange=symbol.exchange, api_symbol=symbol.api_symbol
        )
        return state

    def can_run(self, *, now: datetime | None = None) -> bool:
        """Whether the task is outside its backoff window."""
        current_time = now or timezone.now()
        return self.next_fetch_at is None or self.next_fetch_at <= current_time

    def acquire(self, *, now: datetime | None = None) -> bool:
        """Acquire the task lease if it is not already held."""
        current_time = now or timezone.now()
        locked_until = current_time + get_task_lock_lease()
        lock_token = uuid4()
        updated = (
            TaskState.objects.filter(pk=self.pk)
            .filter(Q(locked_until__isnull=True) | Q(locked_until__lte=current_time))
            .update(
                locked_until=locked_until,
                lock_token=lock_token,
            )
        )
        if not updated:
            return False
        self.locked_until = locked_until
        self.lock_token = lock_token
        return True

    def release(self) -> None:
        """Release the task lease."""
        if self.lock_token is None:
            return
        lock_token = self.lock_token
        close_old_task_connections()
        updated = TaskState.objects.filter(
            pk=self.pk,
            lock_token=lock_token,
        ).update(
            locked_until=None,
            lock_token=None,
        )
        if updated != 1:
            return
        self.locked_until = None
        self.lock_token = None

    def mark_recent_error(
        self, *, now: datetime | None = None, backoff: bool = True
    ) -> None:
        """Mark a task failure and optionally advance its backoff state."""
        current_time = now or timezone.now()
        self.recent_error_at = current_time
        if backoff:
            self.recent_error_count = (
                self.recent_error_count + 1 if self.next_fetch_at else 1
            )
            self.next_fetch_at = current_time + get_task_backoff(
                self.recent_error_count
            )
        else:
            self.recent_error_count += 1
            self.next_fetch_at = None
        self._save_error_state()

    def clear_recent_error(self) -> None:
        """Clear the task backoff state after a successful run."""
        if (
            self.recent_error_at is None
            and self.recent_error_count == 0
            and self.next_fetch_at is None
        ):
            return
        self.recent_error_at = None
        self.recent_error_count = 0
        self.next_fetch_at = None
        self._save_error_state()

    def _save_error_state(self) -> None:
        close_old_task_connections()
        self.save(
            update_fields=["recent_error_at", "recent_error_count", "next_fetch_at"]
        )

    class Meta:
        db_table = "quant_tick_task_state"
        constraints = [  # noqa: RUF012
            models.UniqueConstraint(
                fields=("task_type", "exchange", "api_symbol"),
                name="quant_tick_task_state_unique",
            )
        ]
        ordering = ("task_type", "exchange", "api_symbol")
        verbose_name = _("task state")
        verbose_name_plural = _("task states")
