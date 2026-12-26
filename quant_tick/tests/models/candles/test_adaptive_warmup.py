from decimal import Decimal
from unittest.mock import patch

import pandas as pd
from django.db import connection
from django.db.models.query import ValuesListIterable
from django.test.utils import CaptureQueriesContext

from quant_tick.constants import FileData
from quant_tick.models import AdaptiveCandle, CandleCache, CandleData, TradeData
from quant_tick.models.trades import TradeDataQuerySet
from quant_tick.services.aggregate_candles import MAX_CALLBACK_CANDLE_GAP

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


class AdaptiveWarmupTest(CandleCheckpointTestCase):
    def test_earlier_history_can_enable_a_skipped_adaptive_day(self):
        day = 24 * HOUR
        for skipped in (0, 1):
            with self.subTest(skipped=skipped):
                symbol = self.get_symbol(api_symbol=f"skipped-{skipped}")
                candle = AdaptiveCandle.objects.create(
                    symbol=symbol,
                    date_from=DAY.date(),
                    json_data={
                        "source_data": FileData.RAW,
                        "sample_type": "notional",
                        "moving_average_number_of_days": 1,
                        "target_candles_per_day": 24,
                    },
                )
                eligible = DAY + skipped * day
                warmup = eligible - day
                for hour in range(1, 24):
                    at = warmup + hour * HOUR
                    seed_trades(symbol, at, HOUR, ticks([100], start=at))
                for i in range(2):
                    at = eligible + i * day
                    seed_trades(symbol, at, day, ticks([100] * 24, start=at))
                self.callback(symbol, eligible + 2 * day)
                self.assertEqual(len(self.state(candle)), 24)
                at = DAY - 40 * day
                write(symbol, at, HOUR, ticks([100], start=at))
                candle.refresh_from_db()
                self.assertFalse(self.state(candle))
                self.callback(symbol, eligible + 2 * day)
                fresh = AdaptiveCandle.objects.create(
                    symbol=symbol, date_from=DAY.date(), json_data=candle.json_data
                )
                fresh.candles(DAY, eligible + 2 * day, max_gap=MAX_CALLBACK_CANDLE_GAP)
                self.assertEqual(self.state(candle), self.state(fresh))
                self.assertEqual(len(self.state(candle)), 48)

    def test_verified_quiet_warmup_repairs_match_fresh_strict_and_callback_runs(self):
        day = 24 * HOUR
        for callback, days in ((False, 3), (True, 3), (True, 2)):
            with self.subTest(callback=callback, days=days):
                symbol, candle = self.model(
                    AdaptiveCandle,
                    sample_type="notional",
                    moving_average_number_of_days=1,
                    target_candles_per_day=24,
                    cache_reset=1440,
                )
                candle.date_from = (DAY + day).date()
                candle.save(update_fields=["date_from"])
                for i in range(0 if callback else 1, days):
                    at = DAY + i * day
                    seed_trades(symbol, at, day, ticks([100 + i], start=at))
                gap = MAX_CALLBACK_CANDLE_GAP if callback else pd.Timedelta(0)
                candle.candles(DAY + day, DAY + days * day, max_gap=gap)
                if not callback:
                    cache = CandleCache.objects.get(candle=candle)
                    cache.json_data = {
                        "history_from": DAY + day,
                        "date": (DAY + 2 * day).date(),
                        "sample_value": 0,
                        "target_value": Decimal(1) / 24,
                    }
                    cache.save(update_fields=["json_data"])
                empty = ticks([100]).iloc[:0]
                reference = pd.DataFrame(
                    {"notional": 0, "volume": 0, "trades": 0},
                    index=pd.date_range(
                        DAY, periods=1440, freq="min", name="timestamp"
                    ),
                )
                (quiet,) = TradeData.write(
                    symbol, DAY, DAY + day, reference, raw_trades=empty
                )
                self.assertTrue(quiet.ok)
                candle.refresh_from_db()
                candle.candles(DAY + day, DAY + days * day, max_gap=gap)
                fresh = AdaptiveCandle.objects.create(
                    symbol=symbol,
                    date_from=candle.date_from,
                    json_data=candle.json_data,
                )
                fresh.candles(DAY + day, DAY + days * day, max_gap=gap)
                candle.refresh_from_db()
                self.assertEqual(self.state(candle), self.state(fresh))
                self.assertEqual(len(self.state(candle)), days - 2)
                # A preceding quiet callback must not change command output.
                collect_derived(candle, DAY + day, DAY + days * day)
                self.assertEqual(self.state(candle), self.state(fresh))

                # Retracting the last candle must retain processed coverage so
                # restoring its warmup still triggers the ordinary repair path.
                self.assertTrue(CandleCache.objects.filter(candle=candle).exists())
                write(symbol, DAY, day, ticks([120], start=DAY))
                at = DAY + days * day
                write(symbol, at, day, ticks([105], start=at))
                candle.refresh_from_db()
                candle.candles(at, at + day, max_gap=gap)
                fresh.candles(DAY + day, at + day, retry=True, max_gap=gap)
                self.assertEqual(self.state(candle), self.state(fresh))

    def test_unrelated_skipped_warmup_does_not_block_a_later_strict_correction(self):
        day = 24 * HOUR
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=24,
        )
        candle.date_from = (DAY + day).date()
        candle.save(update_fields=["date_from"])
        seed_trades(symbol, DAY - day, day, ticks([90], start=DAY - day))
        for hour in range(1, 24):
            at = DAY + hour * HOUR
            seed_trades(symbol, at, HOUR, ticks([100], start=at))
        for i in range(1, 4):
            at = DAY + i * day
            seed_trades(symbol, at, day, ticks([100 + i], start=at))
        collect_derived(candle, DAY + day, DAY + 4 * day)
        write(symbol, DAY + 3 * day, day, ticks([203], start=DAY + 3 * day))
        collect_derived(candle, DAY + day, DAY + 4 * day, retry=True)
        fresh = AdaptiveCandle.objects.create(
            symbol=symbol, date_from=candle.date_from, json_data=candle.json_data
        )
        collect_derived(fresh, DAY + day, DAY + 4 * day)
        candle.refresh_from_db()
        self.assertEqual(self.state(candle), self.state(fresh))
        self.assertEqual(
            list(
                CandleData.objects.filter(candle=candle).values_list("close", flat=True)
            ),
            [102, 203],
        )

    def test_irrelevant_adaptive_write_does_not_scan_partition_history(self):
        day = 24 * HOUR
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=1,
        )
        candle.date_from = DAY.date()
        candle.save(update_fields=["date_from"])
        seed_trades(symbol, DAY - 40 * day, HOUR, ticks([100], start=DAY - 40 * day))
        TradeData.objects.bulk_create(
            [
                TradeData(
                    symbol=symbol,
                    timestamp=DAY - i * HOUR,
                    frequency=60,
                    ok=True,
                    json_data={"candle": {"notional": Decimal(1)}},
                )
                for i in range(1, 242)
            ]
        )
        seed_trades(symbol, DAY, day, ticks([100] * 24))
        collect_derived(candle, DAY, DAY + day)
        with patch.object(
            TradeDataQuerySet,
            "connected_start",
            autospec=True,
            side_effect=TradeDataQuerySet.connected_start,
        ) as scan:
            at = DAY - 39 * day
            write(symbol, at, HOUR, ticks([100], start=at))
        scan.assert_not_called()
        candle.refresh_from_db()

    def test_older_insert_only_rebuilds_newly_usable_adaptive_warmup(self):
        day = 24 * HOUR
        for first_hour, quiet, failed, sample_type in (
            (0, False, False, "notional"),
            (12, False, False, "notional"),
            (24, False, False, "notional"),
            (1, True, False, "notional"),
            (1, False, True, "notional"),
            (1, True, False, "ticks"),
            (1, False, True, "ticks"),
        ):
            with self.subTest(
                first_hour=first_hour, quiet=quiet, failed=failed, sample=sample_type
            ):
                symbol = self.get_symbol(api_symbol=f"warmup-{first_hour}-{quiet}")
                candle = AdaptiveCandle.objects.create(
                    symbol=symbol,
                    date_from=DAY.date(),
                    json_data={
                        "source_data": FileData.RAW,
                        "sample_type": sample_type,
                        "moving_average_number_of_days": 1,
                        "target_candles_per_day": 1,
                    },
                )
                if first_hour == 0:
                    at = DAY - day + 30 * MINUTE
                    write(symbol, at, MINUTE, ticks([100], start=at))
                for hour in range(max(first_hour, 1), 48):
                    if hour != 36 and not (first_hour == 0 and hour in (12, 13)):
                        at = DAY - day + hour * HOUR
                        frame = ticks([100], start=at)
                        if sample_type == "ticks" and hour == 1:
                            frame["volume"] = frame["notional"] = Decimal(0)
                        elif quiet and hour < 24:
                            frame = frame.iloc[:0]
                        if failed and hour == 3:
                            reference = pd.DataFrame(
                                {"notional": [8], "volume": [800], "trades": [8]},
                                index=pd.DatetimeIndex([at], name="timestamp"),
                            )
                            (part,) = TradeData.write(
                                symbol, at, at + HOUR, reference, raw_trades=frame
                            )
                            self.assertIs(part.ok, False)
                        else:
                            write(symbol, at, HOUR, frame)
                for at in (DAY + day, DAY + 2 * day):
                    seed_trades(symbol, at, day, ticks([100] * 24, start=at))
                self.callback(symbol, DAY + 2 * day)
                before = self.state(candle)
                self.assertTrue(before)
                old = DAY - 40 * day
                write(symbol, old, HOUR, ticks([50], start=old))
                candle.refresh_from_db()
                if quiet:
                    self.assertEqual(self.state(candle), before)
                if failed:
                    self.callback(symbol, DAY + 3 * day)
                    self.assertTrue(
                        CandleData.objects.filter(
                            candle=candle, timestamp__lt=before[0]["timestamp"]
                        ).exists()
                    )
                collect_derived(candle, DAY + 2 * day, DAY + 3 * day)
                if not failed:
                    self.assertEqual(self.state(candle)[: len(before)], before)
                self.assertGreater(len(self.state(candle)), len(before))
                last = CandleCache.objects.filter(candle=candle).latest("timestamp")
                self.assertEqual(
                    last.timestamp + last.frequency * MINUTE, DAY + 3 * day
                )

    def test_daily_adaptive_average_is_loaded_once_for_minute_partitions(self):
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=7,
            target_candles_per_day=24,
        )
        target = DAY + 7 * 24 * HOUR
        for i in range(168):
            at = DAY + i * HOUR
            seed_trades(symbol, at, HOUR, ticks([100], start=at))
        for i in range(30):
            at = target + i * MINUTE
            write(symbol, at, MINUTE, ticks([101], start=at))
        loaded = []
        read = ValuesListIterable.__iter__

        def count(iterator):
            queryset = iterator.queryset
            if queryset.model is TradeData and tuple(queryset.query.values_select) == (
                "pk",
                "json_data",
            ):
                rows = list(read(iterator))
                loaded.append(len(rows))
                yield from rows
            else:
                yield from read(iterator)

        with patch.object(ValuesListIterable, "__iter__", count):
            collect_derived(candle, target, target + 30 * MINUTE)
        self.assertEqual(loaded, [168])
        self.assertEqual(CandleData.objects.filter(candle=candle).count(), 30)

    def test_replacing_pre_warmup_history_does_not_rebuild_adaptive_candles(self):
        day = 24 * HOUR
        symbol = self.get_symbol()
        candle = AdaptiveCandle.objects.create(
            symbol=symbol,
            date_from=DAY.date(),
            json_data={
                "source_data": FileData.RAW,
                "sample_type": "notional",
                "moving_average_number_of_days": 1,
                "target_candles_per_day": 1,
            },
        )
        old = DAY - 40 * day
        seed_trades(symbol, old, HOUR, ticks([50], start=old))
        for hour in range(1, 24):
            at = DAY - day + hour * HOUR
            seed_trades(symbol, at, HOUR, ticks([100], start=at))
        for hour in range(24):
            if hour != 12:
                at = DAY + hour * HOUR
                seed_trades(symbol, at, HOUR, ticks([100], start=at))
        for at in (DAY + day, DAY + 2 * day):
            seed_trades(symbol, at, day, ticks([100] * 24, start=at))
        self.callback(symbol, DAY + 2 * day)
        before = self.state(candle)
        write(symbol, old, HOUR, ticks([999], start=old))
        candle.refresh_from_db()
        collect_derived(candle, DAY + 2 * day, DAY + 3 * day)
        self.assertEqual(self.state(candle)[: len(before)], before)
        self.assertGreater(len(self.state(candle)), len(before))
        last = CandleCache.objects.filter(candle=candle).latest("timestamp")
        self.assertEqual(last.timestamp + last.frequency * MINUTE, DAY + 3 * day)

    def test_distinct_adaptive_warmups_share_invalidation_queries(self):
        day = 24 * HOUR
        symbol = self.get_symbol()
        config = {
            "source_data": FileData.RAW,
            "sample_type": "notional",
            "moving_average_number_of_days": 1,
            "target_candles_per_day": 1,
        }
        seed_trades(
            symbol, DAY - 40 * day, day, ticks([100] * 24, start=DAY - 40 * day)
        )
        counts = []
        days = 0
        for size in (1, 31):
            for _ in range(size):
                days += 1
                candle = AdaptiveCandle.objects.create(
                    symbol=symbol,
                    date_from=DAY.date(),
                    json_data=dict(config, moving_average_number_of_days=days),
                )
                CandleCache.objects.create(
                    candle=candle,
                    timestamp=DAY,
                    frequency=1440,
                    json_data={
                        "date": DAY.date(),
                        "history_from": DAY,
                        "target_value": 1,
                        "sample_value": 0,
                    },
                )
            old = DAY - (80 + size) * day
            with CaptureQueriesContext(connection) as captured:
                write(symbol, old, HOUR, ticks([100], start=old))
            counts.append(len(captured))
        self.assertLessEqual(counts[1], counts[0] + 1)

    def test_adaptive_callback_reads_its_history_anchor_once(self):
        day = 24 * HOUR
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=1,
        )
        seed_trades(symbol, DAY - day, day, ticks([100], start=DAY - day))
        for minute in range(60):
            at = DAY + minute * MINUTE
            write(symbol, at, MINUTE, ticks([100], start=at))
        with CaptureQueriesContext(connection) as captured:
            self.callback(symbol, DAY + HOUR)
        # Check the read shape, not SQLite's representation of field ordering.
        first_reads = [
            q["sql"]
            for q in captured
            if 'FROM "quant_tick_trade_data"' in q["sql"] and " ASC LIMIT 1" in q["sql"]
        ]
        self.assertEqual(len(first_reads), 1)
        self.assertEqual(len(self.state(candle)), 60)

    def test_adaptive_warmup_before_configured_start_still_invalidates(self):
        day = 24 * HOUR
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=1,
        )
        candle.date_from = DAY.date()
        candle.save(update_fields=["date_from"])
        seed_trades(symbol, DAY - day, day, ticks([100], start=DAY - day))
        seed_trades(symbol, DAY, day, ticks([100, 110]))
        collect_derived(candle, DAY, DAY + day)
        self.assertEqual(len(self.state(candle)), 2)
        write(symbol, DAY - day, day, ticks([100, 110], start=DAY - day))
        candle.refresh_from_db()
        collect_derived(candle, DAY, DAY + day)
        candle.refresh_from_db()
        self.assertEqual(len(self.state(candle)), 1)

    def test_callback_consumes_restart_after_skipping_the_warmup_day(self):
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=2,
        )
        day = 24 * HOUR
        end = DAY + 2 * day
        write(symbol, DAY, day, ticks([100] * 4))
        write(symbol, DAY + day, day, ticks([101, 102, 103, 104], start=DAY + day))
        self.callback(symbol, end)
        self.assertEqual(len(self.state(candle)), 2)

        write(symbol, DAY, day, ticks([100, 100]))
        restart = CandleCache.objects.get(candle=candle, frequency=0)
        self.assertEqual(restart.timestamp, DAY)
        with (
            patch.object(
                AdaptiveCandle, "write_data", side_effect=RuntimeError("failed")
            ),
            self.assertRaisesRegex(RuntimeError, "failed"),
        ):
            collect_derived(candle, DAY, end)
        self.assertEqual(CandleCache.objects.get(candle=candle), restart)

        self.callback(symbol, end)
        repaired = self.state(candle)
        self.assertEqual([row["open"] for row in repaired], [101, 102, 103, 104])
        self.callback(symbol, end)
        self.assertEqual(self.state(candle), repaired)
        self.assertFalse(
            CandleCache.objects.filter(candle=candle, frequency=0).exists()
        )

    def test_repeated_warmup_corrections_retain_initial_checkpoint(self):
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=1,
        )
        day = 24 * HOUR
        seed_trades(symbol, DAY, day, ticks([100]))
        for index in (1, 2):
            at = DAY + index * day
            seed_trades(symbol, at, day, ticks([100, 110], start=at))
        collect_derived(candle, DAY + day, DAY + 3 * day)
        for price in (110, 120):
            write(symbol, DAY, day, ticks([price]))
            self.assertEqual(CandleCache.objects.filter(candle=candle).count(), 1)
            cache = CandleCache.objects.get(candle=candle)
            self.assertEqual((cache.timestamp, cache.frequency), (DAY + day, 0))
        collect_derived(candle, DAY + 2 * day, DAY + 3 * day)
        fresh = AdaptiveCandle.objects.create(symbol=symbol, json_data=candle.json_data)
        collect_derived(fresh, DAY + day, DAY + 3 * day)
        self.assertEqual(self.state(candle), self.state(fresh))
