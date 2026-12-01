"""Persist liquidation inputs before publishing their hourly summary.

Rich live observations remain immutable comparison evidence. Estimates use a
separate checkpoint type and summary key, so historical retries replace only
the estimate. Phoenix estimates always observe the hourly boundary and require
a validated position checkpoint, including during current collection. Prefer
preceding risk parameters; when none exist, explicitly label the earliest
recorded parameters as a historical assumption. Never use today's holders.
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

from .hyperliquid.liquidation import fetch_snapshot as hyperliquid_snapshot
from .liquidation_exposure import VERSION
from .phoenix import liquidation_history as phoenix_archive
from .phoenix.liquidation import fetch_snapshot as phoenix_snapshot
from .quicknode import liquidation as archive

logger = logging.getLogger(__name__)


def persist(symbol, state, *, estimate=False, assert_lease_owned=None):
    """Publish the immutable input file and summary together after upload succeeds."""
    available = pd.Timestamp(state["available_at"])
    hour = pd.Timestamp(state.get("timestamp", available.floor("h")))
    archived = state["summary"].get("method") == archive.METHOD
    if hour != hour.floor("h") or (archived and available > hour):
        raise ValueError(
            "Liquidation inputs were unavailable at the observation boundary"
        )
    raw = json.dumps(state, default=str, separators=(",", ":")).encode()
    summary = json.loads(json.dumps(state["summary"], default=str))
    meta = {
        "version": VERSION,
        "timestamp": hour.isoformat(),
        "available_at": available.isoformat(),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "summary": summary,
    }
    checkpoint = Checkpoint(
        symbol=symbol,
        checkpoint_type=CheckpointType.LIQUIDATION_ESTIMATE
        if estimate
        else CheckpointType.LIQUIDATION_EXPOSURE,
        timestamp=hour if estimate else available,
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
                checkpoint_type=checkpoint.checkpoint_type,
                timestamp__gte=hour,
                timestamp__lt=hour + pd.Timedelta(hours=1),
            )
            existing = queryset.first()
            if existing and not estimate:
                summary = existing.json_data["summary"]
                transaction.on_commit(
                    partial(
                        discard, checkpoint.file_data.storage, checkpoint.file_data.name
                    )
                )
            else:
                if existing:
                    existing.delete()
                checkpoint.save(force_insert=True)
            row, _ = PerpetualStatsData.objects.select_for_update().get_or_create(
                symbol=symbol, frequency=60, timestamp=hour
            )
            key = (
                "liquidation_exposure_estimate" if estimate else "liquidation_exposure"
            )
            row.json_data = {**(row.json_data or {}), key: summary}
            row.save(update_fields=["json_data"])
            if assert_lease_owned:
                assert_lease_owned()
    except Exception:
        if checkpoint.file_data.name:
            discard(checkpoint.file_data.storage, checkpoint.file_data.name)
        raise


def collect(symbol, *, assert_lease_owned=None):
    if symbol.api_symbol != "BTC":
        return
    hour = pd.Timestamp(get_current_time()).floor("h")
    adapters = {
        Exchange.HYPERLIQUID: hyperliquid_snapshot,
        Exchange.PHOENIX: phoenix_snapshot,
    }
    if symbol.exchange not in adapters:
        return
    reference = Checkpoint.objects.filter(
        symbol=symbol,
        checkpoint_type=CheckpointType.LIQUIDATION_EXPOSURE,
        timestamp__gte=hour,
        timestamp__lt=hour + pd.Timedelta(hours=1),
    ).first()
    if reference is not None:
        if symbol.exchange == Exchange.HYPERLIQUID:
            collect_history(
                symbol,
                hour,
                hour + pd.Timedelta(hours=1),
                assert_lease_owned=assert_lease_owned,
            )
        return
    logger.info("%s: liquidation exposure %s", symbol, hour)
    state = adapters[symbol.exchange]()
    if state is not None:
        persist(symbol, state, assert_lease_owned=assert_lease_owned)
    if symbol.exchange == Exchange.HYPERLIQUID:
        collect_history(
            symbol,
            hour,
            hour + pd.Timedelta(hours=1),
            assert_lease_owned=assert_lease_owned,
        )


def collect_history(
    symbol, start, end, *, retry=False, read_history=None, assert_lease_owned=None
):
    if symbol.api_symbol != "BTC":
        return
    if symbol.exchange not in (Exchange.HYPERLIQUID, Exchange.PHOENIX):
        return
    start = pd.Timestamp(start).ceil("h")
    end = min(
        pd.Timestamp(end),
        pd.Timestamp(get_current_time()).floor("h") + pd.Timedelta(hours=1),
    )
    pending = set(pd.date_range(start, end, freq="h", inclusive="left"))
    if not retry:
        completed = PerpetualStatsData.objects.in_range(symbol, 60, start, end).filter(
            json_data__liquidation_exposure_estimate__version=VERSION,
        )
        if symbol.exchange == Exchange.PHOENIX:
            completed = completed.filter(
                json_data__liquidation_exposure_estimate__input_source="native_history",
                json_data__liquidation_exposure_estimate__retryable=False,
            )
        pending.difference_update(completed.values_list("timestamp", flat=True))
    if not pending:
        return
    if symbol.exchange == Exchange.HYPERLIQUID:
        candidates = archive.anchors(min(pending), max(pending) + pd.Timedelta(hours=1))
    else:
        read_history = read_history or phoenix_archive.history_reader()
        candidates = dict(
            Checkpoint.objects.filter(
                symbol=symbol,
                checkpoint_type=CheckpointType.PHOENIX_POSITIONS,
                timestamp__in=pending,
            ).values_list("timestamp", "pk")
        )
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
        else:
            # Position checkpoints can be converted concurrently; read under the
            # same row lock as their writer. Reference inputs are immutable.
            with transaction.atomic():
                checkpoint = Checkpoint.objects.select_for_update().get(
                    pk=candidates[hour]
                )
                replay = checkpoint.read_state()
            reference = (
                Checkpoint.objects.filter(
                    symbol=symbol,
                    checkpoint_type=CheckpointType.LIQUIDATION_EXPOSURE,
                    timestamp__lte=hour,
                )
                .order_by("-timestamp")
                .first()
            )
            if reference is None:
                reference = (
                    Checkpoint.objects.filter(
                        symbol=symbol,
                        checkpoint_type=CheckpointType.LIQUIDATION_EXPOSURE,
                    )
                    .order_by("timestamp")
                    .first()
                )
            if reference is None:
                continue
            state = phoenix_archive.fetch_snapshot(
                hour,
                replay,
                reference.read_state(),
                read_history=read_history,
                assert_lease_owned=assert_lease_owned,
            )
        if state is not None:
            persist(symbol, state, estimate=True, assert_lease_owned=assert_lease_owned)
