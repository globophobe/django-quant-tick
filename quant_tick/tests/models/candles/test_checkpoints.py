from io import StringIO
from unittest.mock import patch

import pandas as pd
from django.core.management import call_command
from django.db import transaction

from quant_tick import storage
from quant_tick.constants import FileData
from quant_tick.models import (
    AdaptiveCandle,
    CandleCache,
    ConstantCandle,
    TaskState,
    TimeBasedCandle,
    TradeData,
)
from quant_tick.services.aggregate_candles import aggregate_candle_data

from .base import (
    DAY,
    HOUR,
    MINUTE,
    CandleCheckpointTestCase,
    collect_derived,
    seed_trades,
    ticks,
    write,
)


class CandleCheckpointInputsTest(CandleCheckpointTestCase):
    def test_partial_minutes_cannot_create_candles_or_checkpoints(self):
        symbol, candle = self.model(
            ConstantCandle, sample_type="notional", target_value=1
        )
        for at in (DAY, DAY + MINUTE):
            write(symbol, at, MINUTE, ticks([100], start=at, offsets=[45]))

        with self.assertRaisesRegex(ValueError, "minute boundaries"):
            collect_derived(candle, DAY + MINUTE / 2, DAY + 2 * MINUTE)
        with self.assertRaisesRegex(ValueError, "minute boundaries"):
            candle.candles(DAY, DAY + MINUTE + pd.Timedelta("1us"))
        self.assertFalse(self.state(candle))
        self.assertFalse(CandleCache.objects.filter(candle=candle).exists())

        collect_derived(candle, DAY, DAY + 2 * MINUTE)
        with self.assertRaisesRegex(ValueError, "minute boundaries"):
            candle.candles(DAY, DAY + MINUTE / 2, retry=True)
        collect_derived(candle, DAY, DAY + 2 * MINUTE)
        self.assertEqual(len(self.state(candle)), 2)

    def test_invalid_checkpoint_cannot_replace_a_restart(self):
        _, candle = self.model(TimeBasedCandle, window="1min")
        restart = candle.write_restart(DAY, {})
        for span in (pd.Timedelta(0), MINUTE / 2, MINUTE * 1.5):
            with (
                self.subTest(span=span),
                self.assertRaisesRegex(ValueError, "whole minutes"),
            ):
                candle.write_cache(DAY, DAY + span)
        self.assertEqual(CandleCache.objects.get(candle=candle), restart)

    def test_non_utc_api_command_and_callback_preserve_collection_and_repair(self):
        for kind, config in (
            (ConstantCandle, {"sample_type": "notional", "target_value": 2}),
            (TimeBasedCandle, {"window": "1min"}),
        ):
            for route in ("direct", "command", "callback"):
                with self.subTest(kind=kind.__name__, route=route):
                    symbol = self.get_symbol(api_symbol=f"{kind.__name__}-{route}")
                    candle = kind.objects.create(
                        symbol=symbol, json_data={"source_data": FileData.RAW, **config}
                    )
                    end = DAY + 4 * MINUTE
                    for i in range(4):
                        at = DAY + i * MINUTE
                        write(symbol, at, MINUTE, ticks([100 + i], start=at))
                    if route == "direct":
                        candle.candles(
                            DAY.tz_convert("Asia/Tokyo"), end.tz_convert("Asia/Tokyo")
                        )
                    elif route == "command":
                        lower, upper = (
                            DAY.tz_convert("Asia/Tokyo"),
                            end.tz_convert("Asia/Tokyo"),
                        )
                        call_command(
                            "candles",
                            code_name=[candle.code_name],
                            retry=True,
                            date_from=lower.strftime("%Y-%m-%d"),
                            time_from=lower.strftime("%H:%M%z"),
                            date_to=upper.strftime("%Y-%m-%d"),
                            time_to=upper.strftime("%H:%M%z"),
                            stdout=StringIO(),
                        )
                    else:
                        with patch(
                            "quant_tick.services.aggregate_candles.get_current_time",
                            return_value=end,
                        ):
                            result = aggregate_candle_data(
                                [
                                    {
                                        "exchange": symbol.exchange,
                                        "api_symbol": symbol.api_symbol,
                                        "timestamp_from": DAY.tz_convert("Asia/Tokyo"),
                                    }
                                ]
                            )
                        self.assertTrue(result["ok"])
                    fresh = kind.objects.create(
                        symbol=symbol, json_data=candle.json_data
                    )
                    collect_derived(fresh, DAY, end)
                    self.assertEqual(self.state(candle), self.state(fresh))
                    self.assertTrue(self.state(candle))
                    at = DAY + MINUTE
                    write(symbol, at, MINUTE, ticks([999], start=at))
                    self.callback(symbol, end)
                    collect_derived(fresh, DAY, end, retry=True)
                    self.assertEqual(self.state(candle), self.state(fresh))
                    self.assertTrue(
                        any(row["high"] == 999 for row in self.state(candle))
                    )

    def test_repair_rewinds_before_first_compacted_threshold_checkpoint(self):
        symbol, candle = self.model(
            ConstantCandle, sample_type="notional", target_value=3
        )
        candle.date_from = DAY.date()
        candle.save(update_fields=["date_from"])
        for hour in range(24):
            at = DAY + hour * HOUR
            seed_trades(symbol, at, HOUR, ticks([100 + hour], start=at, offsets=[1]))
        collect_derived(candle, DAY, DAY + 24 * HOUR)
        storage.convert_candle_cache_to_daily(candle)
        self.assertEqual(CandleCache.objects.get(candle=candle).frequency, 1440)
        at = DAY + 10 * HOUR
        write(symbol, at, HOUR, ticks([999], start=at, offsets=[1]))
        collect_derived(candle, DAY + 24 * HOUR, DAY + 25 * HOUR)
        fresh = ConstantCandle.objects.create(
            symbol=symbol, date_from=DAY.date(), json_data=candle.json_data
        )
        collect_derived(fresh, DAY, DAY + 24 * HOUR)
        candle.refresh_from_db()
        self.assertEqual(self.state(candle), self.state(fresh))
        bars = self.state(candle)
        self.assertEqual(
            (bars[3]["timestamp"], bars[3]["high"]),
            (DAY + 9 * HOUR + pd.Timedelta(seconds=1), 999),
        )
        self.assertEqual(
            bars[4]["timestamp"], DAY + 12 * HOUR + pd.Timedelta(seconds=1)
        )

    def test_earlier_retry_resumes_regeneration_from_its_last_checkpoint(self):
        symbol, candle = self.model(
            ConstantCandle, sample_type="notional", target_value=1
        )
        for minute in range(7):
            at = DAY + minute * MINUTE
            write(symbol, at, MINUTE, ticks([100 + minute], start=at))
        collect_derived(candle, DAY, DAY + 7 * MINUTE)
        at = DAY + 4 * MINUTE
        write(symbol, at, MINUTE, ticks([444], start=at))
        collect_derived(candle, DAY, DAY + 2 * MINUTE, retry=True)
        self.assertEqual(len(self.state(candle)), 2)
        collect_derived(candle, at, DAY + 7 * MINUTE)
        fresh = ConstantCandle.objects.create(symbol=symbol, json_data=candle.json_data)
        collect_derived(fresh, DAY, DAY + 7 * MINUTE)
        candle.refresh_from_db()
        self.assertEqual(self.state(candle), self.state(fresh))

    def test_trade_writes_before_fixed_series_start_do_not_replay_history(self):
        for bound in ("candle", "symbol"):
            with self.subTest(bound=bound):
                symbol, candle = self.model(TimeBasedCandle, window="1h")
                owner = candle if bound == "candle" else symbol
                owner.date_from = DAY.date()
                owner.save(update_fields=["date_from"])
                for hour in range(12):
                    at = DAY + hour * HOUR
                    seed_trades(symbol, at, HOUR, ticks([100 + hour], start=at))
                collect_derived(candle, DAY, DAY + 12 * HOUR)
                before = self.state(candle)
                for at in (DAY - 100 * 24 * HOUR, DAY - HOUR):
                    write(symbol, at, HOUR, ticks([444], start=at))
                candle.refresh_from_db()
                with patch.object(TradeData, "get_data_frame") as read:
                    collect_derived(candle, DAY + 12 * HOUR, DAY + 13 * HOUR)
                read.assert_not_called()
                self.assertEqual(self.state(candle), before)
                # A partition starting on that same date still affects the series.
                write(symbol, DAY, HOUR, ticks([500]))
                candle.refresh_from_db()
                collect_derived(candle, DAY + 12 * HOUR, DAY + 13 * HOUR)
                self.assertEqual(self.state(candle)[0]["close"], 500)

        for kind, config in (
            (ConstantCandle, {"target_value": 3}),
            (
                AdaptiveCandle,
                {"moving_average_number_of_days": 1, "target_candles_per_day": 1},
            ),
        ):
            with self.subTest(kind=kind.__name__):
                symbol, candle = self.model(kind, sample_type="notional", **config)
                candle.date_from = DAY.date()
                candle.save(update_fields=["date_from"])
                day = 24 * HOUR
                seed_trades(symbol, DAY - day, day, ticks([50], start=DAY - day))
                for i in range(6):
                    at = DAY + i * day
                    seed_trades(symbol, at, day, ticks([100 + i], start=at))
                collect_derived(candle, DAY, DAY + 6 * day)
                before = self.state(candle)
                old = DAY - 100 * day
                write(symbol, old, day, ticks([999], start=old))
                candle.refresh_from_db()
                with patch.object(TradeData, "get_data_frame") as read:
                    collect_derived(candle, DAY + 6 * day, DAY + 7 * day)
                read.assert_not_called()
                self.assertEqual(self.state(candle), before)

    def test_unverified_fixed_and_constant_repairs_do_not_back_off_callbacks(self):
        for cls, config in (
            (TimeBasedCandle, {"window": "1min"}),
            (ConstantCandle, {"sample_type": "notional", "target_value": 2}),
        ):
            for verified in (False, None):
                with self.subTest(cls=cls, verified=verified), transaction.atomic():
                    symbol, candle = self.model(cls, **config)
                    for i in range(3):
                        at = DAY + i * MINUTE
                        write(symbol, at, MINUTE, ticks([100], start=at))
                    self.callback(symbol, DAY + 3 * MINUTE)
                    at = DAY + MINUTE
                    reference = pd.DataFrame(
                        {"notional": [2], "volume": [300], "trades": [2]},
                        index=pd.DatetimeIndex([at], name="timestamp"),
                    )
                    if verified is None:
                        reference = reference.iloc[:0]
                    (source,) = TradeData.write(
                        symbol,
                        at,
                        at + MINUTE,
                        reference,
                        raw_trades=ticks([150], start=at),
                    )
                    self.assertIs(source.ok, verified)
                    last = DAY + 3 * MINUTE
                    write(symbol, last, MINUTE, ticks([200], start=last))
                    self.callback(symbol, DAY + 4 * MINUTE)
                    candle.refresh_from_db()
                    state = TaskState.objects.get()
                    self.assertEqual(state.recent_error_count, 0)
                    self.assertIsNone(state.next_fetch_at)
                    rows = self.state(candle)
                    self.assertEqual(sum(row["ticks"] for row in rows), 4)
                    self.assertEqual(rows[-1]["close"], 200)
                    fresh = cls.objects.create(
                        symbol=symbol, json_data=candle.json_data
                    )
                    collect_derived(fresh, DAY, DAY + 4 * MINUTE)
                    self.assertEqual(rows, self.state(fresh))
                    source.refresh_from_db()
                    self.assertIs(source.ok, verified)
                    transaction.set_rollback(True)

    def test_quiet_completed_windows_do_not_accumulate_source_history(self):
        for window in (1, 5):
            with self.subTest(window=window):
                sym, c = self.model(TimeBasedCandle, window=f"{window}min")
                for minute in range(120):
                    at = DAY + minute * MINUTE
                    write(sym, at, MINUTE, ticks([100], start=at).iloc[:0])
                collect_derived(c, DAY, DAY + 2 * HOUR)
                caches = list(CandleCache.objects.filter(candle=c))
                self.assertEqual(len(caches), 120)
                self.assertFalse(self.state(c))
                for row in caches:
                    next_window = (pd.Timestamp(row.timestamp) + MINUTE).floor(
                        f"{window}min"
                    )
                    self.assertEqual(
                        row.json_data,
                        {"history_from": DAY, "next_timestamp": next_window},
                    )

    def test_backfill_before_first_checkpoint_uses_the_requested_start(self):
        for kind, config in (
            (TimeBasedCandle, {"window": "1min"}),
            (TimeBasedCandle, {"window": "3min"}),
            (ConstantCandle, {"sample_type": "notional", "target_value": 3}),
        ):
            for bound in ("candle", "symbol", None):
                with self.subTest(kind=kind.__name__, config=config, bound=bound):
                    symbol, candle = self.model(kind, **config)
                    symbol.api_symbol = f"first-partition-{candle.pk}"
                    symbol.save(update_fields=["api_symbol"])
                    payloads = [
                        {"exchange": symbol.exchange, "api_symbol": symbol.api_symbol}
                    ]
                    if bound is not None:
                        owner = candle if bound == "candle" else symbol
                        owner.date_from = DAY.date()
                        owner.save(update_fields=["date_from"])
                    write(
                        symbol, DAY + MINUTE, MINUTE, ticks([110], start=DAY + MINUTE)
                    )
                    if bound is None:
                        self.assertEqual(
                            aggregate_candle_data(payloads)["processed"], 1
                        )
                    else:
                        collect_derived(candle, DAY, DAY + 2 * MINUTE)
                    for minute, price in ((0, 350), (2, 120)):
                        at = DAY + minute * MINUTE
                        write(symbol, at, MINUTE, ticks([price], start=at))
                    fresh = kind.objects.create(
                        symbol=symbol,
                        date_from=candle.date_from,
                        json_data=candle.json_data,
                    )
                    if bound is None:
                        self.assertEqual(
                            aggregate_candle_data(payloads)["processed"], 2
                        )
                    else:
                        collect_derived(candle, DAY + 2 * MINUTE, DAY + 3 * MINUTE)
                        collect_derived(fresh, DAY, DAY + 3 * MINUTE)
                    candle.refresh_from_db()
                    self.assertEqual(self.state(candle), self.state(fresh))
                    self.assertEqual(self.state(candle)[0]["open"], 350)

    def test_tail_correction_loads_only_boundary_checkpoints(self):
        symbol, candle = self.model(TimeBasedCandle, window="1min")
        for index in range(256):
            at = DAY + index * MINUTE
            seed_trades(symbol, at, MINUTE, ticks([100], start=at))
        collect_derived(candle, DAY, DAY + 256 * MINUTE)
        self.assertEqual(CandleCache.objects.filter(candle=candle).count(), 256)
        from_db = CandleCache.from_db
        loaded = []

        def read(cls, *args, **kwargs):
            row = from_db(*args, **kwargs)
            loaded.append(row.pk)
            return row

        with patch.object(CandleCache, "from_db", classmethod(read)):
            at = DAY + 255 * MINUTE
            write(symbol, at, MINUTE, ticks([999], start=at))
        self.assertLess(len(loaded), 10)
        self.assertEqual(
            CandleCache.objects.filter(candle=candle, frequency__gt=0).count(), 255
        )
        restart = CandleCache.objects.get(candle=candle, frequency=0)
        self.assertEqual(restart.timestamp, DAY + 255 * MINUTE)

    def test_cache_boundary_includes_covering_daily_and_restart_intervals(self):
        _, candle = self.model(TimeBasedCandle, window="1h")
        caches = CandleCache.objects.bulk_create(
            [
                CandleCache(candle=candle, timestamp=DAY, frequency=1440),
                CandleCache(candle=candle, timestamp=DAY + 24 * HOUR, frequency=1440),
                CandleCache(candle=candle, timestamp=DAY + 48 * HOUR, frequency=0),
            ]
        )
        for at, affected in (
            (DAY - MINUTE, caches),
            (DAY + HOUR, caches),
            (DAY + 24 * HOUR, caches[1:]),
            (DAY + 48 * HOUR, caches[2:]),
            (DAY + 48 * HOUR + MINUTE, []),
        ):
            with self.subTest(at=at):
                self.assertCountEqual(
                    candle.get_cache_ids_from_boundary(at), [row.pk for row in affected]
                )
