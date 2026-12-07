from datetime import UTC, timedelta

import pandas as pd
from django.db import migrations


def timestamp(value):
    return (
        pd.Timestamp(value).tz_localize(UTC)
        if pd.Timestamp(value).tzinfo is None
        else pd.Timestamp(value).tz_convert(UTC)
    )


def invalidate_pending(apps, schema_editor):
    """Apply existing requests before removing the obsolete field."""
    Candle = apps.get_model("quant_tick", "Candle")
    Cache = apps.get_model("quant_tick", "CandleCache")
    Data = apps.get_model("quant_tick", "CandleData")
    TradeData = apps.get_model("quant_tick", "TradeData")
    db = schema_editor.connection.alias
    for candle in (
        Candle.objects.using(db)
        .filter(rebuild_from__isnull=False)
        .select_related("symbol")
        .iterator()
    ):
        caches = (
            Cache.objects.using(db).filter(candle_id=candle.pk).order_by("timestamp")
        )
        first = caches.first()
        if first is None:
            continue
        start = timestamp(
            first.json_data.get(
                "history_from", min(first.timestamp, candle.rebuild_from)
            )
        )
        bounds = [
            timestamp(value)
            for value in (candle.date_from, candle.symbol.date_from)
            if value is not None
        ]
        first_trade = (
            TradeData.objects.using(db)
            .filter(symbol_id=candle.symbol_id)
            .order_by("timestamp")
            .values_list("timestamp", flat=True)
            .first()
        )
        if first_trade is not None:
            bounds.append(min(first_trade, candle.rebuild_from))
        start = max([start, *bounds])
        changed = max(start, candle.rebuild_from)
        previous = None
        for cache in (
            caches.filter(timestamp__lte=changed).order_by("-timestamp").iterator()
        ):
            if cache.timestamp + timedelta(minutes=cache.frequency) <= changed:
                previous = cache
                break
        if previous is not None:
            restart = previous.timestamp + timedelta(minutes=previous.frequency)
            data = previous.json_data
        else:
            restart = start
            data = {"history_from": start}
            if "window" in candle.json_data:
                anchor = timestamp(
                    first.json_data.get("next", {}).get("timestamp")
                    or first.json_data.get("next_timestamp")
                    or first.timestamp
                )
                step = pd.Timedelta(candle.json_data["window"])
                data["next_timestamp"] = anchor + ((start - anchor) // step) * step
            else:
                data["sample_value"] = 0
                if (
                    "cache_reset" in candle.json_data
                    or "moving_average_number_of_days" in candle.json_data
                ):
                    data["date"] = start.date()
                if "moving_average_number_of_days" in candle.json_data:
                    data["target_value"] = None
        delete_from = min(
            restart, timestamp(data.get("next", {}).get("timestamp", restart))
        )
        if "window" in candle.json_data:
            anchor = timestamp(
                first.json_data.get("next", {}).get("timestamp")
                or first.json_data.get("next_timestamp")
                or first.timestamp
            )
            step = pd.Timedelta(candle.json_data["window"])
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
        if previous is None:
            Cache.objects.using(db).create(
                candle_id=candle.pk, timestamp=start, frequency=0, json_data=data
            )


class Migration(migrations.Migration):
    dependencies = [("quant_tick", "0015_native_candle_close_index")]

    operations = [
        migrations.RunPython(invalidate_pending, migrations.RunPython.noop),
        migrations.RemoveField(model_name="candle", name="rebuild_from"),
    ]
