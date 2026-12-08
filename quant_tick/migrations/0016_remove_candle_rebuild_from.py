from datetime import UTC, timedelta

import pandas as pd
from django.db import migrations


def timestamp(value):
    return (
        pd.Timestamp(value).tz_localize(UTC)
        if pd.Timestamp(value).tzinfo is None
        else pd.Timestamp(value).tz_convert(UTC)
    )


def reset_period(at, value):
    day = timestamp(at).date()
    token = str(value).strip().lower().replace("_", "-")
    if value == 1440 or token in ("day", "daily", "1d"):
        return day
    if value == 10080 or token in ("week", "weekly", "1w"):
        return day - timedelta(days=day.weekday())
    if token in ("month", "monthly", "1mo"):
        return day.replace(day=1)
    if token in ("quarter", "quarterly", "1q"):
        return day.replace(month=((day.month - 1) // 3) * 3 + 1, day=1)
    if token in ("year", "yearly", "annual", "annually", "1y"):
        return day.replace(month=1, day=1)
    return None


def invalidate_pending(apps, schema_editor):
    """Apply existing requests before removing the obsolete field."""
    Candle = apps.get_model("quant_tick", "Candle")
    Cache = apps.get_model("quant_tick", "CandleCache")
    Data = apps.get_model("quant_tick", "CandleData")
    Trades = apps.get_model("quant_tick", "TradeData")
    db = schema_editor.connection.alias
    for candle in (
        Candle.objects.using(db)
        .filter(rebuild_from__isnull=False)
        .select_related("symbol")
        .iterator()
    ):
        caches = Cache.objects.using(db).filter(candle_id=candle.pk)
        first = caches.order_by("timestamp").first()
        if first is None:
            continue
        history_from = timestamp(
            first.json_data.get(
                "history_from", min(first.timestamp, candle.rebuild_from)
            )
        )
        bounds = [
            timestamp(value)
            for value in (candle.date_from, candle.symbol.date_from)
            if value is not None
        ]
        history_from = max([history_from, *bounds])
        start = history_from
        first_trade = (
            Trades.objects.using(db)
            .filter(symbol_id=candle.symbol_id)
            .order_by("timestamp")
            .values_list("timestamp", flat=True)
            .first()
        )
        if first_trade is not None:
            start = max(start, min(candle.rebuild_from, first_trade))
        changed = max(start, candle.rebuild_from)
        config = candle.json_data
        period = reset_period(changed, config.get("cache_reset"))

        def needs_reset(data):
            date = data.get("date")
            return (
                period is not None
                and date is not None
                and reset_period(date, config.get("cache_reset")) != period
            )

        def previous_cache(bound):
            for cache in caches.filter(timestamp__lte=bound).order_by("-timestamp"):
                if cache.timestamp + timedelta(minutes=cache.frequency) <= bound:
                    return cache
            return None

        previous = previous_cache(changed)
        latest_pending = None
        while previous is not None and "window" not in config:
            pending = previous.json_data.get("next")
            if not pending or needs_reset(previous.json_data):
                break
            opening = timestamp(pending["timestamp"])
            matches = list(
                Data.objects.using(db)
                .filter(candle_id=candle.pk, timestamp=opening)
                .values_list("pk", flat=True)[:2]
            )
            if not matches:
                break
            if len(matches) == 1:
                if latest_pending is None:
                    latest_pending = (
                        caches.order_by("-timestamp")
                        .values_list("json_data__next", flat=True)
                        .first()
                    ) or {}
                if (
                    not latest_pending.get("timestamp")
                    or timestamp(latest_pending["timestamp"]) != opening
                ):
                    break
            previous = previous_cache(opening)

        if previous is not None:
            restart = previous.timestamp + timedelta(minutes=previous.frequency)
            data = previous.json_data
        else:
            restart, data = start, {}
        if needs_reset(data):
            restart, data = timestamp(period), {}
        if not data:
            if "window" in config:
                anchor = timestamp(
                    first.json_data.get("next", {}).get("timestamp")
                    or first.json_data.get("next_timestamp")
                    or first.timestamp
                )
                step = pd.Timedelta(config["window"])
                data["next_timestamp"] = anchor + ((restart - anchor) // step) * step
            else:
                data["sample_value"] = 0
                if "cache_reset" in config or "moving_average_number_of_days" in config:
                    data["date"] = restart.date()
                if "moving_average_number_of_days" in config:
                    data["target_value"] = None
        data["history_from"] = history_from
        delete_from = min(
            restart, timestamp(data.get("next", {}).get("timestamp", restart))
        )
        if "window" in config:
            anchor = timestamp(
                first.json_data.get("next", {}).get("timestamp")
                or first.json_data.get("next_timestamp")
                or first.timestamp
            )
            step = pd.Timedelta(config["window"])
            delete_from = anchor + ((delete_from - anchor) // step) * step
        ids = [
            cache.pk
            for cache in caches.iterator()
            if cache.timestamp + timedelta(minutes=cache.frequency) > restart
            or (cache.frequency == 0 and cache.timestamp >= restart)
        ]
        Cache.objects.using(db).filter(pk__in=ids).delete()
        Data.objects.using(db).filter(
            candle_id=candle.pk, timestamp__gte=delete_from
        ).delete()
        Cache.objects.using(db).create(
            candle_id=candle.pk, timestamp=restart, frequency=0, json_data=data
        )


class Migration(migrations.Migration):
    dependencies = [("quant_tick", "0015_native_candle_close_index")]

    operations = [
        migrations.RunPython(invalidate_pending, migrations.RunPython.noop),
        migrations.RemoveField(model_name="candle", name="rebuild_from"),
    ]
