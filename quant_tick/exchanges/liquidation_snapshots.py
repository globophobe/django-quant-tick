"""Persist replaceable hourly liquidation estimates and Phoenix market settings.

Both current collection and retries use the same backfillable estimate. Phoenix
settings are small independent checkpoints: prefer preceding observations, or
explicitly label the earliest recorded settings as a historical assumption.
Inputs are uploaded before replacing a checkpoint and its hourly summary.
Hyperliquid skips hours before decoded archive coverage; explicit retries remove
unsupported estimates in the requested range without fetching their inputs.
Without the optional Solana endpoint, Phoenix retains saved estimates while
native REST statistics can still be collected.
"""

import gzip
import hashlib
import json
import logging
from functools import partial

import pandas as pd
from django.core.files.base import ContentFile
from django.db import transaction

from quant_tick.constants import CheckpointType, Exchange
from quant_tick.lib import get_current_time
from quant_tick.models import Checkpoint, PerpetualStatsData, Symbol
from quant_tick.signals.files import discard

from .liquidation_exposure import VERSION
from .phoenix import liquidation_history as phoenix_archive
from .phoenix.portfolios import VERSION as PHOENIX_REPLAY_VERSION
from .phoenix.risk_parameters import fetch_parameters
from .quicknode import liquidation as archive
from .quicknode.solana import available as solana_available

logger = logging.getLogger(__name__)


def persist(
    symbol,
    state,
    *,
    checkpoint_type=CheckpointType.LIQUIDATION_EXPOSURE,
    assert_lease_owned=None,
):
    """Publish inputs and summary together; retain one settings capture per hour."""
    parameters = checkpoint_type == CheckpointType.PHOENIX_RISK_PARAMETERS
    available = pd.Timestamp(state["available_at"])
    timestamp = available if parameters else pd.Timestamp(state["timestamp"])
    hour = timestamp.floor("h")
    summary = (
        None if parameters else json.loads(json.dumps(state["summary"], default=str))
    )
    if not parameters and timestamp != hour:
        raise ValueError("Liquidation estimate timestamp must be an hourly boundary")
    raw = json.dumps(state, default=str, separators=(",", ":")).encode()
    meta = {
        "version": VERSION,
        "timestamp": timestamp.isoformat(),
        "available_at": available.isoformat(),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    if summary is not None:
        meta["summary"] = summary
    checkpoint = Checkpoint(
        symbol=symbol,
        checkpoint_type=checkpoint_type,
        timestamp=timestamp,
        json_data=meta,
    )
    try:
        if assert_lease_owned:
            assert_lease_owned()
        checkpoint.file_data.save(
            "snapshot.json.gz", ContentFile(gzip.compress(raw, mtime=0)), save=False
        )
        with transaction.atomic():
            if assert_lease_owned:
                assert_lease_owned()
            Symbol.objects.select_for_update().get(pk=symbol.pk)
            queryset = Checkpoint.objects.filter(
                symbol=symbol,
                checkpoint_type=checkpoint_type,
                timestamp__gte=hour,
                timestamp__lt=hour + pd.Timedelta(hours=1),
            )
            if parameters and queryset.exists():
                transaction.on_commit(
                    partial(
                        discard, checkpoint.file_data.storage, checkpoint.file_data.name
                    )
                )
            else:
                queryset.delete()
                checkpoint.save(force_insert=True)
            if summary is not None:
                row, _ = PerpetualStatsData.objects.select_for_update().get_or_create(
                    symbol=symbol, frequency=60, timestamp=hour
                )
                row.json_data = {
                    **(row.json_data or {}),
                    "liquidation_exposure": summary,
                }
                row.save(update_fields=["json_data"])
            if assert_lease_owned:
                assert_lease_owned()
    except Exception:
        if checkpoint.file_data.name:
            discard(checkpoint.file_data.storage, checkpoint.file_data.name)
        raise


def collect_parameters(symbol, *, assert_lease_owned=None):
    if (
        symbol.exchange != Exchange.PHOENIX
        or symbol.api_symbol != "BTC"
        or not solana_available()
    ):
        return
    hour = pd.Timestamp(get_current_time()).floor("h")
    if Checkpoint.objects.filter(
        symbol=symbol,
        checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS,
        timestamp__gte=hour,
        timestamp__lt=hour + pd.Timedelta(hours=1),
    ).exists():
        return
    if assert_lease_owned:
        assert_lease_owned()
    logger.info("%s: market risk parameters %s", symbol, hour)
    persist(
        symbol,
        fetch_parameters(),
        checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS,
        assert_lease_owned=assert_lease_owned,
    )


def clear_unsupported_history(symbol, start, end, *, assert_lease_owned=None):
    """Remove only liquidation summaries and inputs, preserving other statistics."""
    with transaction.atomic():
        if assert_lease_owned:
            assert_lease_owned()
        Symbol.objects.select_for_update().get(pk=symbol.pk)
        rows = (
            PerpetualStatsData.objects.in_range(symbol, 60, start, end)
            .select_for_update()
            .filter(json_data__has_key="liquidation_exposure")
        )
        for row in rows:
            del row.json_data["liquidation_exposure"]
            row.save(update_fields=["json_data"])
        Checkpoint.objects.filter(
            symbol=symbol,
            checkpoint_type=CheckpointType.LIQUIDATION_EXPOSURE,
            timestamp__gte=start,
            timestamp__lt=end,
        ).delete()
        if assert_lease_owned:
            assert_lease_owned()


def collect_history(symbol, start, end, *, retry=False, assert_lease_owned=None):
    if symbol.api_symbol != "BTC":
        return
    if symbol.exchange not in (Exchange.HYPERLIQUID, Exchange.PHOENIX):
        return
    if symbol.exchange == Exchange.PHOENIX and not solana_available():
        return
    start = pd.Timestamp(start).ceil("h")
    end = min(
        pd.Timestamp(end),
        pd.Timestamp(get_current_time()).floor("h") + pd.Timedelta(hours=1),
    )
    if start >= end:
        return
    if symbol.exchange == Exchange.HYPERLIQUID and start < archive.HISTORY_START:
        if retry:
            clear_unsupported_history(
                symbol,
                start,
                min(end, archive.HISTORY_START),
                assert_lease_owned=assert_lease_owned,
            )
        start = archive.HISTORY_START
        if start >= end:
            return
    pending = set(pd.date_range(start, end, freq="h", inclusive="left"))
    if not retry:
        completed = PerpetualStatsData.objects.in_range(symbol, 60, start, end).filter(
            json_data__liquidation_exposure__version=VERSION,
        )
        if symbol.exchange == Exchange.PHOENIX:
            completed = completed.filter(
                json_data__liquidation_exposure__input_source="solana_portfolio_replay",
                json_data__liquidation_exposure__retryable=False,
            )
        pending.difference_update(completed.values_list("timestamp", flat=True))
    if not pending:
        return
    if symbol.exchange == Exchange.HYPERLIQUID:
        candidates = archive.anchors(min(pending), max(pending) + pd.Timedelta(hours=1))
    else:
        candidates = dict(
            Checkpoint.objects.filter(
                symbol=symbol,
                checkpoint_type=CheckpointType.PHOENIX_POSITIONS,
                timestamp__in=pending,
                json_data__version=PHOENIX_REPLAY_VERSION,
            ).values_list("timestamp", "pk")
        )
        if (
            candidates
            and not Checkpoint.objects.filter(
                symbol=symbol, checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS
            ).exists()
        ):
            collect_parameters(symbol, assert_lease_owned=assert_lease_owned)
    for hour in sorted(pending, reverse=True):
        if hour not in candidates:
            continue
        if assert_lease_owned:
            assert_lease_owned()
        logger.info("%s: liquidation exposure %s", symbol, hour)
        if symbol.exchange == Exchange.HYPERLIQUID:
            state = None
            for anchor in candidates[hour]:
                if assert_lease_owned:
                    assert_lease_owned()
                state = archive.fetch_snapshot(hour, anchor)
                if state is not None:
                    break
            if state is None:
                logger.warning(
                    "%s: no usable liquidation snapshot for %s", symbol, hour
                )
        else:
            # Position checkpoints can be converted concurrently; read under the
            # same row lock as their writer. Risk parameters are immutable.
            with transaction.atomic():
                checkpoint = Checkpoint.objects.select_for_update().get(
                    pk=candidates[hour]
                )
                replay = checkpoint.read_state()
            parameters = (
                Checkpoint.objects.filter(
                    symbol=symbol,
                    checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS,
                    timestamp__lte=hour,
                )
                .order_by("-timestamp")
                .first()
            )
            if parameters is None:
                parameters = (
                    Checkpoint.objects.filter(
                        symbol=symbol,
                        checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS,
                    )
                    .order_by("timestamp")
                    .first()
                )
            if parameters is None:
                continue
            state = phoenix_archive.fetch_snapshot(
                hour,
                replay,
                parameters.read_state(),
                assert_lease_owned=assert_lease_owned,
            )
        if state is not None:
            persist(symbol, state, assert_lease_owned=assert_lease_owned)
