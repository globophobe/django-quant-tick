from unittest.mock import patch

import pandas as pd
from django.db import transaction

from quant_tick import storage
from quant_tick.constants import Exchange, FileData
from quant_tick.models import CandleCache, CandleData, TimeBasedCandle, TradeData
from quant_tick.services.aggregate_candles import (
    MAX_CALLBACK_CANDLE_GAP,
    aggregate_candle_data,
)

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


class FixedWindowRecoveryTest(CandleCheckpointTestCase):
    def test_daily_compaction_preserves_an_extended_history_start(self):
        for missing_history_from in (False, True):
            with self.subTest(missing_history_from=missing_history_from):
                symbol = self.get_symbol(
                    api_symbol=f"compaction-{missing_history_from}"
                )
                candle = TimeBasedCandle.objects.create(
                    symbol=symbol,
                    json_data={"source_data": FileData.RAW, "window": "1h"},
                )
                end = DAY + 25 * HOUR
                for i in range(25):
                    at = DAY + i * HOUR
                    seed_trades(symbol, at, HOUR, ticks([100 + i], start=at))
                collect_derived(candle, DAY + HOUR, end)
                if missing_history_from:
                    for row in CandleCache.objects.filter(candle=candle):
                        row.json_data.pop("history_from", None)
                        row.save(update_fields=["json_data"])
                collect_derived(candle, DAY - HOUR, DAY + HOUR, retry=True)
                storage.convert_candle_cache_to_daily(candle)
                self.assertEqual(
                    CandleCache.objects.get(candle=candle, timestamp=DAY).frequency,
                    1440,
                )
                write(symbol, DAY - HOUR, HOUR, ticks([999], start=DAY - HOUR))
                candle.refresh_from_db()
                self.callback(symbol, end)
                fresh = TimeBasedCandle.objects.create(
                    symbol=symbol, json_data=candle.json_data
                )
                collect_derived(fresh, DAY - HOUR, end)
                self.assertEqual(self.state(candle), self.state(fresh))
                self.assertEqual(len(self.state(candle)), 26)
                self.assertEqual(self.state(candle)[0]["close"], 999)

    def test_weekly_repair_includes_its_first_partial_window(self):
        day = 24 * HOUR
        for saved_days in (2, 7):
            with self.subTest(saved_days=saved_days):
                symbol, candle = self.model(TimeBasedCandle, window="7d")
                candle.date_from = DAY.date()
                candle.save(update_fields=["date_from"])
                for i in range(saved_days):
                    at = DAY + i * day
                    seed_trades(symbol, at, day, ticks([100 + i], start=at))
                collect_derived(candle, DAY, DAY + saved_days * day, retry=True)
                at = DAY + day
                write(symbol, at, day, ticks([999], start=at))
                for i in range(saved_days, 9):
                    at = DAY + i * day
                    write(symbol, at, day, ticks([100 + i], start=at))
                collect_derived(candle, DAY + saved_days * day, DAY + 9 * day)
                candle.refresh_from_db()
                fresh = TimeBasedCandle.objects.create(
                    symbol=symbol, date_from=DAY.date(), json_data=candle.json_data
                )
                collect_derived(fresh, DAY, DAY + 9 * day, retry=True)
                self.assertEqual(self.state(candle), self.state(fresh))
                self.assertEqual(self.state(candle)[0]["high"], 999)

    def test_verified_empty_repair_removes_the_opening_partial_window(self):
        day = 24 * HOUR
        symbol, candle = self.model(TimeBasedCandle, window="7d")
        candle.date_from = DAY.date()
        candle.save(update_fields=["date_from"])

        def empty(at):
            reference = pd.DataFrame(
                {"notional": [0], "volume": [0], "trades": [0]},
                index=pd.DatetimeIndex([at], name="timestamp"),
            )
            (row,) = TradeData.write(
                symbol, at, at + day, reference, raw_trades=ticks([0]).iloc[:0]
            )
            self.assertTrue(row.ok)

        for i in range(7):
            at = DAY + i * day
            if i in (1, 2):
                empty(at)
            else:
                seed_trades(symbol, at, day, ticks([100 + i], start=at))
        collect_derived(candle, DAY, DAY + 7 * day, retry=True)
        self.assertEqual(len(self.state(candle)), 1)
        self.assertLess(self.state(candle)[0]["timestamp"], DAY)
        empty(DAY)
        collect_derived(candle, DAY, DAY + 7 * day, retry=True)
        candle.refresh_from_db()
        self.assertEqual(self.state(candle), [])
        write(symbol, DAY, day, ticks([500]))
        collect_derived(candle, DAY, DAY + 7 * day)
        self.assertEqual(self.state(candle)[0]["open"], 500)

    def test_prestart_trade_correction_does_not_expand_requested_history(self):
        for empty_checkpoint in (False, True):
            with self.subTest(empty_checkpoint=empty_checkpoint):
                symbol, candle = self.model(TimeBasedCandle, window="1min")
                symbol.api_symbol = f"prestart-{empty_checkpoint}"
                symbol.save(update_fields=["api_symbol"])
                candle.date_from = DAY.date()
                candle.save(update_fields=["date_from"])
                start = DAY + 24 * HOUR
                write(symbol, DAY, MINUTE, ticks([50]))
                for i in range(2):
                    at = start + i * MINUTE
                    write(symbol, at, MINUTE, ticks([100 + i], start=at))
                collect_derived(candle, start, start + 2 * MINUTE)
                if empty_checkpoint:
                    # d65fd8c writes {} for these completed minute checkpoints.
                    CandleCache.objects.filter(candle=candle).update(json_data={})
                write(symbol, DAY, MINUTE, ticks([60]))
                candle.refresh_from_db()
                at = start + 2 * MINUTE
                write(symbol, at, MINUTE, ticks([102], start=at))
                self.callback(symbol, start + 3 * MINUTE)
                self.assertEqual(
                    [(row["timestamp"], row["close"]) for row in self.state(candle)],
                    [(start + i * MINUTE, 100 + i) for i in range(3)],
                )

    def test_callback_repairs_saved_history_before_a_later_append_gap(self):
        for window in ("1min", "5min"):
            with self.subTest(window=window):
                symbol, candle = self.model(TimeBasedCandle, window=window)
                symbol.api_symbol = f"gap-{window}"
                symbol.save(update_fields=["api_symbol"])
                for minute in range(3):
                    at = DAY + minute * MINUTE
                    write(symbol, at, MINUTE, ticks([100 + minute], start=at))
                collect_derived(candle, DAY, DAY + 3 * MINUTE)
                at = DAY + MINUTE
                write(symbol, at, MINUTE, ticks([444], start=at))
                at = DAY + 4 * HOUR
                write(symbol, at, MINUTE, ticks([200], start=at))
                result = aggregate_candle_data(
                    [{"exchange": symbol.exchange, "api_symbol": symbol.api_symbol}]
                )
                self.assertTrue(result["ok"])
                candle.refresh_from_db()
                if window == "1min":
                    self.assertEqual(self.state(candle)[1]["close"], 444)
                else:
                    cache = CandleCache.objects.filter(candle=candle).latest(
                        "timestamp"
                    )
                    self.assertEqual(cache.json_data["next"]["high"], 444)
                for minute in (3, 4):
                    at = DAY + minute * MINUTE
                    write(symbol, at, MINUTE, ticks([100 + minute], start=at))
                collect_derived(candle, DAY + 3 * MINUTE, DAY + 5 * MINUTE)
                fresh = TimeBasedCandle.objects.create(
                    symbol=symbol, json_data=candle.json_data
                )
                collect_derived(fresh, DAY, DAY + 5 * MINUTE)
                self.assertEqual(self.state(candle), self.state(fresh))

    def test_configured_start_sets_the_initial_fixed_window(self):
        for bound in ("candle", "symbol"):
            with self.subTest(bound=bound):
                sym, candle = self.model(TimeBasedCandle, window="4h")
                owner = candle if bound == "candle" else sym
                owner.date_from = DAY.date()
                owner.save(update_fields=["date_from"])
                seed_trades(
                    sym,
                    DAY,
                    24 * HOUR,
                    ticks([100, 110, 120], offsets=[600, 4200, 15000]),
                )
                collect_derived(candle, DAY - HOUR, DAY + 8 * HOUR)
                result = self.state(candle)
                self.assertEqual(
                    [row["timestamp"] for row in result], [DAY, DAY + 4 * HOUR]
                )
                collect_derived(candle, DAY, DAY + 8 * HOUR, retry=True)
                self.assertEqual(self.state(candle), result)

    def test_daily_summary_cannot_span_a_shifted_candle_close(self):
        sym, candle = self.model(
            TimeBasedCandle,
            window="1d",
            min_volume_exponent=1,
            min_notional_exponent=1,
        )
        for hour in range(72):
            at = DAY + hour * HOUR
            frame = ticks([100 + hour], start=at, offsets=[300])
            frame["uid"] = str(hour)
            write(sym, at, HOUR, frame)
        collect_derived(candle, DAY + HOUR, DAY + 49 * HOUR)
        expected = self.state(candle)
        self.assertEqual([row["ticks"] for row in expected], [24, 24])
        storage.convert_trade_data_to_daily(sym, DAY, DAY + 72 * HOUR)
        self.assertEqual(TradeData.objects.filter(symbol=sym).count(), 3)
        collect_derived(candle, DAY + HOUR, DAY + 49 * HOUR, retry=True)
        self.assertEqual(self.state(candle), expected)

    def test_tolerated_gap_at_fixed_boundary_preserves_the_schedule(self):
        sym, candle = self.model(TimeBasedCandle, window="5min")
        for minute in [*range(5), *range(6, 15)]:
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([100 + minute], start=at))
        candle.candles(DAY, DAY + 15 * MINUTE, max_gap=MINUTE)
        result = self.state(candle)
        self.assertEqual([row["ticks"] for row in result], [5, 4, 5])
        self.assertEqual(
            [row["timestamp"] for row in result],
            [DAY, DAY + 5 * MINUTE, DAY + 10 * MINUTE],
        )
        at = DAY + 5 * MINUTE
        (quiet,) = TradeData.write(
            sym,
            at,
            at + MINUTE,
            pd.DataFrame([{"timestamp": at, "notional": 0, "volume": 0, "trades": 0}]),
            raw_trades=ticks([0], start=at).iloc[:0],
        )
        self.assertIs(quiet.ok, True)
        collect_derived(candle, DAY, DAY + 15 * MINUTE, retry=True)
        self.assertEqual(self.state(candle), result)

    def test_fixed_pending_window_is_independent_of_request_start(self):
        sym, candle = self.model(TimeBasedCandle, window="2h")
        seed_trades(
            sym,
            DAY,
            24 * HOUR,
            ticks([100, 200, 300, 400], offsets=[300, 3900, 7500, 11100]),
        )
        collect_derived(candle, DAY, DAY + 3 * HOUR)
        collect_derived(candle, DAY, DAY + 4 * HOUR)
        result = self.state(candle)
        self.assertEqual([row["ticks"] for row in result], [2, 2])
        collect_derived(candle, DAY, DAY + 4 * HOUR, retry=True)
        self.assertEqual(self.state(candle), result)

    def test_replaced_partial_input_discards_its_old_running_totals(self):
        sym, c = self.model(TimeBasedCandle, window="2h")
        prior = write(sym, DAY, HOUR, ticks([100, 500], offsets=[180, 2580]))
        collect_derived(c, DAY, DAY + HOUR)
        saved = list(CandleCache.objects.filter(candle=c).values())
        self.assertEqual(saved[0]["json_data"]["next"]["high"], 500)
        prior.delete()
        for minute in range(30):
            at = DAY + minute * MINUTE
            frame = ticks([100], start=at)
            write(sym, at, MINUTE, frame if minute == 3 else frame.iloc[:0])
        collect_derived(c, DAY, DAY + HOUR, retry=True)
        latest = CandleCache.objects.filter(candle=c).latest("timestamp")
        self.assertEqual(
            latest.timestamp + latest.frequency * MINUTE, DAY + 30 * MINUTE
        )
        self.assertEqual(latest.json_data["next"]["high"], 100)
        self.assertFalse(CandleData.objects.filter(candle=c).exists())

    def test_fixed_repairs_and_resume_keep_the_series_phase(self):
        sym, candle = self.model(TimeBasedCandle, window="4h")
        seed_trades(
            sym,
            DAY,
            24 * HOUR,
            ticks([450, 100, 200, 300, 900], offsets=[900, 4500, 8100, 11700, 36300]),
        )
        collect_derived(candle, DAY + HOUR, DAY + 2 * HOUR)
        collect_derived(candle, DAY + 2 * HOUR, DAY + 13 * HOUR)
        first = self.state(candle)[0]
        self.assertEqual(
            (first["timestamp"], first["ticks"], first["open"]), (DAY + HOUR, 3, 100)
        )
        write(
            sym,
            DAY,
            24 * HOUR,
            ticks(
                [450, 100, 200, 300, 600, 900],
                offsets=[900, 4500, 8100, 11700, 21900, 36300],
            ),
        )
        collect_derived(
            candle,
            DAY + 6 * HOUR + 30 * MINUTE,
            DAY + 7 * HOUR + 30 * MINUTE,
            retry=True,
        )
        collect_derived(candle, DAY + 9 * HOUR, DAY + 13 * HOUR)
        repaired = self.state(candle)
        self.assertEqual(
            [row["timestamp"] for row in repaired],
            [DAY + hour * HOUR for hour in (1, 5, 9)],
        )
        collect_derived(candle, DAY + HOUR, DAY + 13 * HOUR, retry=True)
        self.assertEqual(self.state(candle), repaired)

    def test_second_fixed_repair_uses_the_split_checkpoints_original_phase(self):
        sym, candle = self.model(TimeBasedCandle, window="4h")
        seed_trades(
            sym,
            DAY,
            24 * HOUR,
            ticks([10, 30, 150], offsets=[3900, 14700, 61500]),
        )
        collect_derived(candle, DAY - HOUR, DAY + 23 * HOUR)
        collect_derived(candle, DAY + 7 * HOUR, DAY + 11 * HOUR, retry=True)
        write(
            sym,
            DAY,
            24 * HOUR,
            ticks([10, 30, 80, 150], offsets=[3900, 14700, 29100, 61500]),
        )
        collect_derived(
            candle, DAY + 8 * HOUR, DAY + 8 * HOUR + 30 * MINUTE, retry=True
        )
        collect_derived(candle, DAY + 11 * HOUR, DAY + 23 * HOUR)
        repaired = self.state(candle)
        self.assertEqual(
            [row["timestamp"] for row in repaired],
            [DAY + hour * HOUR for hour in (-1, 3, 7, 15)],
        )
        fresh = TimeBasedCandle.objects.create(symbol=sym, json_data=candle.json_data)
        collect_derived(fresh, DAY - HOUR, DAY + 23 * HOUR)
        self.assertEqual(self.state(fresh), repaired)

    def test_repaired_prefix_rebuilds_affected_pending_windows(self):
        for pending_price in (300, 350):
            with self.subTest(pending_price=pending_price):
                sym, candle = self.model(TimeBasedCandle, window="2h")
                offsets = [300, 3900, 7500, 11100]
                seed_trades(
                    sym, DAY, 24 * HOUR, ticks([100, 200, 300, 400], offsets=offsets)
                )
                collect_derived(candle, DAY, DAY + 3 * HOUR)
                write(
                    sym,
                    DAY,
                    24 * HOUR,
                    ticks([550, 200, pending_price, 400], offsets=offsets),
                )
                collect_derived(
                    candle, DAY + 30 * MINUTE, DAY + 90 * MINUTE, retry=True
                )
                self.assertEqual(self.state(candle)[0]["high"], 550)
                collect_derived(candle, DAY + 3 * HOUR, DAY + 4 * HOUR)
                repaired = self.state(candle)
                self.assertEqual(len(repaired), 2)
                collect_derived(candle, DAY, DAY + 4 * HOUR, retry=True)
                self.assertEqual(self.state(candle), repaired)

    def test_pending_hour_includes_a_backfilled_first_minute(self):
        sym, c = self.model(TimeBasedCandle, window="1h")
        write(sym, DAY + MINUTE, MINUTE, ticks([100], start=DAY + MINUTE))
        collect_derived(c, DAY, DAY + 2 * MINUTE)
        for minute in [0, *range(2, 60)]:
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([500 if minute == 0 else 200], start=at))
        collect_derived(c, DAY, DAY + HOUR)
        first = self.state(c)[0]
        self.assertEqual((first["timestamp"], first["ticks"]), (DAY, 60))

    def test_older_fixed_checkpoint_retains_its_established_start(self):
        sym, candle = self.model(TimeBasedCandle, window="5min")
        write(sym, DAY + MINUTE, MINUTE, ticks([100], start=DAY + MINUTE))
        collect_derived(candle, DAY + MINUTE, DAY + 2 * MINUTE)
        cache = CandleCache.objects.get(candle=candle)
        cache.save(update_fields=["json_data"])
        for minute, price in ((0, 500), (2, 200), (3, 300), (4, 400), (5, 600)):
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([price], start=at))
        collect_derived(candle, DAY, DAY + 6 * MINUTE)
        first = self.state(candle)[0]
        self.assertEqual(
            (first["timestamp"], first["ticks"], first["open"]), (DAY + MINUTE, 5, 100)
        )

    def test_fixed_windows_agree_before_and_after_trade_compaction(self):
        sym = self.get_symbol(exchange=Exchange.BITFINEX, save_raw=True)
        candle = TimeBasedCandle.objects.create(
            symbol=sym, json_data={"source_data": FileData.RAW, "window": "5min"}
        )
        for minute in range(60):
            at = DAY + minute * MINUTE
            frame = ticks([100 + minute], start=at)
            frame["uid"] = str(minute)
            write(sym, at, MINUTE, frame if minute in (2, 5, 8) else frame.iloc[:0])
        collect_derived(candle, DAY, DAY + HOUR)
        result = self.state(candle)
        self.assertEqual(
            [(row["timestamp"], row["ticks"]) for row in result],
            [(DAY, 1), (DAY + 5 * MINUTE, 2)],
        )
        storage.convert_trade_data(
            sym, TradeData.objects.filter(symbol=sym), DAY, DAY + HOUR
        )
        self.assertEqual(TradeData.objects.filter(symbol=sym).count(), 1)
        collect_derived(candle, DAY, DAY + HOUR, retry=True)
        self.assertEqual(self.state(candle), result)

    def test_strict_resume_checks_entire_previously_skipped_gap(self):
        sym, c = self.model(TimeBasedCandle, window="5min")
        for minute, price in ((0, 100), (3, 110)):
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([price], start=at))
        c.candles(DAY, DAY + 4 * MINUTE, max_gap=MAX_CALLBACK_CANDLE_GAP)
        for minute, price in ((2, 350), (4, 120)):
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([price], start=at))
        saved = list(CandleCache.objects.filter(candle=c).values())
        collect_derived(c, DAY + 4 * MINUTE, DAY + 5 * MINUTE)
        self.assertEqual(list(CandleCache.objects.filter(candle=c).values()), saved)
        c.candles(DAY, DAY + 5 * MINUTE, retry=True, max_gap=MAX_CALLBACK_CANDLE_GAP)
        self.assertEqual(
            (self.state(c)[0]["ticks"], self.state(c)[0]["high"]), (4, 350)
        )

    def test_fixed_repair_uses_the_saved_start_after_a_gap(self):
        for prefix in ("saved", "unrelated", "none"):
            for operation in ("retry", "callback"):
                with self.subTest(prefix=prefix, operation=operation):
                    symbol = self.get_symbol(api_symbol=f"restart-{prefix}-{operation}")
                    candle = TimeBasedCandle.objects.create(
                        symbol=symbol,
                        json_data={"source_data": FileData.RAW, "window": "1min"},
                    )
                    start = DAY + 3 * HOUR
                    end = start + 3 * MINUTE
                    if prefix == "saved":
                        write(symbol, DAY, MINUTE, ticks([100]))
                        collect_derived(candle, DAY, DAY + MINUTE)
                    for index in range(3):
                        at = start + index * MINUTE
                        write(symbol, at, MINUTE, ticks([200 + index], start=at))
                    collect_derived(
                        candle,
                        start if prefix == "saved" else DAY,
                        end,
                        retry=prefix == "saved",
                    )
                    if prefix == "unrelated":
                        old = DAY - 72 * HOUR
                        write(symbol, old, MINUTE, ticks([55], start=old))
                    write(symbol, start, MINUTE, ticks([999], start=start))
                    restart = CandleCache.objects.get(candle=candle, frequency=0)
                    self.assertEqual(restart.timestamp, start)
                    if operation == "callback":
                        self.callback(symbol, end)
                    else:
                        collect_derived(candle, start, end, retry=True)
                    self.assertEqual(
                        [row["close"] for row in self.state(candle)],
                        ([100] if prefix == "saved" else []) + [999, 201, 202],
                    )

    def test_fixed_correction_preserves_independent_later_candles_and_append(self):
        symbol, candle = self.model(TimeBasedCandle, window="1min")
        later = DAY + 3 * HOUR
        for at, price in (
            (DAY, 100),
            (DAY + MINUTE, 101),
            (later, 200),
            (later + MINUTE, 201),
        ):
            write(symbol, at, MINUTE, ticks([price], start=at))
        collect_derived(candle, DAY, DAY + 2 * MINUTE)
        collect_derived(candle, later, later + 2 * MINUTE, retry=True)
        saved = list(
            CandleData.objects.filter(candle=candle, timestamp__gte=later).values()
        )
        for price in (998, 999):
            at = DAY + MINUTE
            write(symbol, at, MINUTE, ticks([price], start=at))
            self.assertEqual(
                list(
                    CandleData.objects.filter(
                        candle=candle, timestamp__gte=later
                    ).values()
                ),
                saved,
            )
            self.assertEqual(
                CandleCache.objects.filter(candle=candle, frequency=0).count(), 1
            )
        self.callback(symbol, later + 2 * MINUTE)
        self.assertEqual(
            [row["close"] for row in self.state(candle)], [100, 999, 200, 201]
        )
        at = later + 2 * MINUTE
        write(symbol, at, MINUTE, ticks([202], start=at))
        self.callback(symbol, at + MINUTE)
        self.assertEqual(
            [row["close"] for row in self.state(candle)], [100, 999, 200, 201, 202]
        )
        self.assertEqual(
            list(
                CandleData.objects.filter(pk__in=[row["id"] for row in saved]).values()
            ),
            saved,
        )

    def test_partial_repair_finishes_before_the_next_restart(self):
        for later in (DAY + 2 * MINUTE, DAY + 3 * HOUR):
            with self.subTest(later=later):
                symbol = self.get_symbol(api_symbol=f"repair-{later.hour}")
                candle = TimeBasedCandle.objects.create(
                    symbol=symbol,
                    json_data={"source_data": FileData.RAW, "window": "2min"},
                )
                for start in (DAY, later):
                    for i in range(2):
                        at = start + i * MINUTE
                        seed_trades(symbol, at, MINUTE, ticks([100 + i], start=at))
                end = later + 2 * MINUTE
                collect_derived(candle, DAY, DAY + 2 * MINUTE)
                collect_derived(candle, later, end, retry=True)

                for start, price in ((DAY, 200), (later, 202)):
                    write(symbol, start, MINUTE, ticks([price], start=start))
                collect_derived(candle, DAY, DAY + MINUTE)
                self.callback(symbol, end)
                self.assertEqual(
                    [(row["timestamp"], row["open"]) for row in self.state(candle)],
                    [(DAY, 200), (later, 202)],
                )

    def test_interrupted_repair_preserves_the_next_completed_window(self):
        symbol, candle = self.model(TimeBasedCandle, window="2min")
        for i in range(6):
            at = DAY + i * MINUTE
            write(symbol, at, MINUTE, ticks([100 + i], start=at))
        end = DAY + 6 * MINUTE
        collect_derived(candle, DAY, end)
        later = DAY + 4 * MINUTE
        saved = CandleData.objects.get(candle=candle, timestamp=later)
        retained = CandleCache.objects.filter(candle=candle, timestamp__gte=later)
        checkpoints = list(retained.values())

        changed = DAY + 2 * MINUTE
        write(symbol, changed, MINUTE, ticks([777], start=changed))
        collect_derived(candle, DAY, changed + MINUTE)
        # The next run ends halfway through a window that is already complete.
        collect_derived(candle, DAY, later + MINUTE)
        self.assertEqual(CandleData.objects.get(candle=candle, timestamp=later), saved)
        self.assertEqual(list(retained.values()), checkpoints)

        for i in (6, 7):
            at = DAY + i * MINUTE
            write(symbol, at, MINUTE, ticks([100 + i], start=at))
        self.callback(symbol, end + 2 * MINUTE)
        self.assertEqual(
            [row["open"] for row in self.state(candle)], [100, 777, 104, 106]
        )
        self.assertEqual(CandleData.objects.get(candle=candle, timestamp=later), saved)
        fresh = TimeBasedCandle.objects.create(
            symbol=symbol, json_data=candle.json_data
        )
        collect_derived(fresh, DAY, end + 2 * MINUTE)
        self.assertEqual(self.state(candle), self.state(fresh))

    def test_repair_closes_across_a_gap_before_retained_windows_and_appends(self):
        symbol, candle = self.model(TimeBasedCandle, window="2min")

        def save(minute, price):
            at = DAY + minute * MINUTE
            write(symbol, at, MINUTE, ticks([price], start=at))

        # The 00:02 window opens during a gap. Its first trade arrives at 00:03.
        for minute in (0, 3, 4, 5, 7, 8, 9):
            save(minute, 100 + minute)
        self.callback(symbol, DAY + 10 * MINUTE)
        retained = CandleData.objects.filter(
            candle=candle, timestamp__in=[DAY + 2 * MINUTE, DAY + 8 * MINUTE]
        )
        saved = list(retained.values())
        for minute in (0, 4, 7):
            save(minute, 200 + minute)
        for minute in (10, 11):
            save(minute, 100 + minute)

        self.callback(symbol, DAY + 12 * MINUTE)
        self.assertEqual(
            [(row["ticks"], row["open"]) for row in self.state(candle)],
            [(1, 200), (1, 103), (2, 204), (1, 207), (2, 108), (2, 110)],
        )
        self.assertEqual(list(retained.values()), saved)
        self.assertFalse(
            CandleCache.objects.filter(candle=candle, frequency=0).exists()
        )

    def test_partial_fixed_rebuild_resumes_before_retained_later_checkpoints(self):
        for partial_retry in (None, False, True):
            for retain_later in (False, True):
                with (
                    self.subTest(
                        partial_retry=partial_retry, retain_later=retain_later
                    ),
                    transaction.atomic(),
                ):
                    symbol, candle = self.model(TimeBasedCandle, window="30min")
                    write(symbol, DAY, HOUR, ticks([100, 110], offsets=[1, 1801]))
                    if retain_later:
                        write(
                            symbol,
                            DAY + HOUR,
                            HOUR,
                            ticks([120, 130], start=DAY + HOUR, offsets=[1, 1801]),
                        )
                    end = DAY + (2 if retain_later else 1) * HOUR
                    collect_derived(candle, DAY, end)
                    write(symbol, DAY, HOUR, ticks([101, 111], offsets=[1, 1801]))
                    if partial_retry is not None:
                        collect_derived(
                            candle, DAY, DAY + 30 * MINUTE, retry=partial_retry
                        )
                    self.callback(symbol, end)
                    self.callback(symbol, end)
                    fresh = TimeBasedCandle.objects.create(
                        symbol=symbol, json_data=candle.json_data
                    )
                    collect_derived(fresh, DAY, end)
                    self.assertEqual(self.state(candle), self.state(fresh))
                    transaction.set_rollback(True)

    def test_fixed_daily_summary_resume_reads(self):
        sym, c = self.model(
            TimeBasedCandle, window="1d", min_volume_exponent=1, min_notional_exponent=1
        )
        for i in range(24):
            seed_trades(
                sym, DAY + i * HOUR, HOUR, ticks([100 + i], start=DAY + i * HOUR)
            )
        orig = TradeData.get_data_frame
        calls = []

        def record(self, *args, **kw):
            calls.append(self.pk)
            return orig(self, *args, **kw)

        with patch.object(TradeData, "get_data_frame", new=record):
            for i in range(24):
                collect_derived(c, DAY + i * HOUR, DAY + (i + 1) * HOUR)
        self.assertEqual(self.state(c)[0]["ticks"], 24)
        self.assertLessEqual(len(calls), 24)

    def test_unchanged_inputs_can_resume_after_trade_compaction(self):
        sym, c = self.model(TimeBasedCandle, window="2h")
        for i in range(60):
            at = DAY + i * MINUTE
            frame = ticks([100 + i], start=at)
            frame["timestamp"] = frame.timestamp.astype(
                "datetime64[ms, UTC]" if i < 30 else "datetime64[us, UTC]"
            )
            write(sym, at, MINUTE, frame)
        collect_derived(c, DAY, DAY + HOUR)
        storage.convert_trade_data(
            sym, TradeData.objects.filter(symbol=sym), DAY, DAY + HOUR
        )
        self.assertEqual(TradeData.objects.filter(symbol=sym).count(), 1)
        write(sym, DAY + HOUR, HOUR, ticks([200], start=DAY + HOUR))
        c.refresh_from_db()
        original = TradeData.get_data_frame
        reads = []

        def read(row, *args, **kwargs):
            reads.append(row.pk)
            return original(row, *args, **kwargs)

        compacted = TradeData.objects.get(symbol=sym, timestamp=DAY)
        with patch.object(TradeData, "get_data_frame", read):
            collect_derived(c, DAY + HOUR, DAY + 2 * HOUR)
        self.assertEqual(reads.count(compacted.pk), 0)
        actual = self.state(c)
        self.assertEqual((actual[0]["ticks"], actual[0]["close"]), (61, 200))
        collect_derived(c, DAY, DAY + 2 * HOUR, retry=True)
        self.assertEqual(actual, self.state(c))
