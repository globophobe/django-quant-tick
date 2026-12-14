from decimal import Decimal
from itertools import product

import pandas as pd
from django.core.management import call_command

from quant_tick.constants import Frequency
from quant_tick.lib import aggregate_candle
from quant_tick.models import TradeData
from quant_tick.storage import clean_trade_data_overlaps, convert_trade_data

from .base import TradeStorageTransactionTestCase


class SummaryCoverageTest(TradeStorageTransactionTestCase):
    def test_fileless_partial_coverage_keeps_side_totals_and_first_trade_constraints(
        self,
    ):
        for conflict in (
            "sell_quantity",
            "empty_first_minute",
            "later_first_trade",
            "first_price",
        ):
            with self.subTest(conflict=conflict):
                symbol = self.get_symbol(save_raw=False)
                start, end = (
                    self.timestamp_from,
                    self.timestamp_from + pd.Timedelta(hours=1),
                )
                minute_at = start + pd.Timedelta(minutes=30)
                trades = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=minute_at + pd.Timedelta(seconds=i + 5),
                            price=Decimal(100),
                            notional=Decimal(1),
                            tick_rule=-1,
                        )
                        for i in range(2)
                    ]
                )
                extra = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=start + pd.Timedelta(minutes=40),
                            price=Decimal(100),
                            notional=Decimal(1),
                            tick_rule=1,
                        )
                    ]
                )
                correct = aggregate_candle(
                    pd.concat([trades, extra], ignore_index=True)
                )
                payload = aggregate_candle(trades)
                altered = dict(correct)
                if conflict == "sell_quantity":
                    altered.update(volume=Decimal(500), notional=Decimal(5))
                elif conflict == "empty_first_minute":
                    payload = None
                elif conflict == "first_price":
                    # The hour identifies this exact first trade, even without
                    # finer coverage for the quiet prefix of the hour.
                    payload["open"] = Decimal(110)
                else:
                    payload["timestamp"] = minute_at + pd.Timedelta(seconds=35)
                finer = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=minute_at,
                    frequency=1,
                    ok=True,
                    json_data={"candle": payload} if payload else None,
                )
                covering = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=60,
                    ok=True,
                    json_data={"candle": altered},
                )
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
                self.assertTrue(TradeData.objects.filter(pk=finer.pk).exists())
                finer.json_data = {"candle": aggregate_candle(trades)}
                finer.save(update_fields=["json_data"])
                covering.json_data = {"candle": correct}
                covering.save(update_fields=["json_data"])
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 1)

    def test_fileless_partial_coverage_preserves_signed_prices(self):
        for prices in ((0, 100, 110), (90, 100, 0)):
            with self.subTest(prices=prices):
                symbol = self.get_symbol(save_raw=False)
                start, end = (
                    self.timestamp_from,
                    self.timestamp_from + pd.Timedelta(hours=1),
                )
                frames = []
                for i, price in enumerate(prices):
                    at = start + pd.Timedelta(
                        minutes=i + (57 if prices[-1] == 0 else 0)
                    )
                    frame = pd.DataFrame(
                        [
                            self.get_random_trade(
                                timestamp=at,
                                price=Decimal(100),
                                notional=Decimal(1),
                                tick_rule=1,
                            )
                        ]
                    )
                    frame["price"] = frame["volume"] = Decimal(price)
                    frames.append(frame)
                    if i != 1:
                        TradeData.objects.create(
                            symbol=symbol,
                            timestamp=at,
                            frequency=1,
                            ok=True,
                            json_data={"candle": aggregate_candle(frame)},
                        )
                TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=60,
                    ok=True,
                    json_data={
                        "candle": aggregate_candle(pd.concat(frames, ignore_index=True))
                    },
                )
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 2)

    def test_fileless_cleanup_preserves_sell_counts(self):
        symbol = self.get_symbol(save_raw=False)
        start, end = (
            self.timestamp_from,
            self.timestamp_from + pd.Timedelta(hours=1),
        )
        frames = [
            pd.DataFrame(
                [
                    self.get_random_trade(
                        timestamp=start + pd.Timedelta(minutes=i),
                        price=Decimal(price),
                        notional=Decimal(1),
                        tick_rule=-1,
                    )
                ]
            )
            for i, price in enumerate((90, 110))
        ]
        for i, frame in enumerate(frames):
            TradeData.objects.create(
                symbol=symbol,
                timestamp=start + pd.Timedelta(minutes=i),
                frequency=1,
                ok=True,
                json_data={"candle": aggregate_candle(frame)},
            )
        full = pd.concat(
            [
                *frames,
                pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=start + pd.Timedelta(minutes=30),
                            price=Decimal(100),
                            notional=Decimal(1),
                            tick_rule=1,
                        )
                    ]
                ),
            ],
            ignore_index=True,
        )
        expected = aggregate_candle(full)
        altered = dict(expected)
        altered.update(
            buyTicks=3,
            buyVolume=altered["volume"],
            buyNotional=altered["notional"],
        )
        covering = TradeData.objects.create(
            symbol=symbol,
            timestamp=start,
            frequency=60,
            ok=True,
            json_data={"candle": altered},
        )
        self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
        covering.json_data = {"candle": expected}
        covering.save(update_fields=["json_data"])
        self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 2)

    def test_fileless_compaction_and_cleanup_preserve_zero_prices(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                symbol = self.get_symbol(save_raw=False)
                start, end = (
                    self.timestamp_from,
                    self.timestamp_from + pd.Timedelta(hours=1),
                )
                frames = [
                    pd.DataFrame(
                        [
                            self.get_random_trade(
                                timestamp=start + pd.Timedelta(minutes=i),
                                price=Decimal(price),
                                notional=Decimal(1),
                                tick_rule=1,
                            )
                        ]
                    )
                    for i, price in enumerate((90, 0, 110))
                ]
                frames[1] = frames[1].assign(price=Decimal(0), volume=Decimal(0))
                for i, frame in enumerate(frames):
                    summary = aggregate_candle(frame)
                    TradeData.objects.create(
                        symbol=symbol,
                        timestamp=start + pd.Timedelta(minutes=i),
                        frequency=1,
                        ok=True,
                        json_data={"candle": summary},
                    )
                expected = aggregate_candle(pd.concat(frames, ignore_index=True))
                if compact:
                    TradeData.objects.bulk_create(
                        [
                            TradeData(
                                symbol=symbol,
                                timestamp=start + pd.Timedelta(minutes=i),
                                frequency=1,
                                ok=True,
                            )
                            for i in range(3, 60)
                        ]
                    )
                    convert_trade_data(
                        symbol, TradeData.objects.filter(symbol=symbol), start, end
                    )
                else:
                    TradeData.objects.create(
                        symbol=symbol,
                        timestamp=start,
                        frequency=60,
                        ok=True,
                        json_data={"candle": expected},
                    )
                    self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 3)
                summary = TradeData.objects.get(symbol=symbol).json_data["candle"]
                self.assertEqual(summary["low"], 0)
                self.assertEqual(summary, expected)

    def test_fileless_cleanup_preserves_boundaries_precision_and_sides(self):
        for ok, conflict in product(
            (True, None, False),
            (
                "open",
                "close",
                "precision",
                "buyTicks",
                "buyVolume",
                "buyNotional",
            ),
        ):
            with self.subTest(ok=ok, conflict=conflict):
                symbol = self.get_symbol(save_raw=False)
                start, end = (
                    self.timestamp_from,
                    self.timestamp_from + pd.Timedelta(hours=1),
                )
                at = start + pd.Timedelta(minutes=59 if conflict == "close" else 0)
                raw = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=at + pd.Timedelta(seconds=i),
                            price=Decimal(price),
                            notional=Decimal(1),
                            tick_rule=1,
                        )
                        for i, price in enumerate((90, 110))
                    ]
                )
                summary = aggregate_candle(raw)
                finer = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=at,
                    frequency=1,
                    ok=ok,
                    json_data={"candle": summary},
                )
                full = raw
                if conflict in ("open", "close"):
                    extra = pd.DataFrame(
                        [
                            self.get_random_trade(
                                timestamp=start + pd.Timedelta(minutes=30),
                                price=Decimal(100),
                                notional=Decimal(1),
                                tick_rule=1,
                            )
                        ]
                    )
                    full = pd.concat(
                        [extra, raw] if conflict == "close" else [raw, extra],
                        ignore_index=True,
                    )
                expected = aggregate_candle(full)
                altered = dict(expected)
                if conflict == "precision":
                    altered["low"] += Decimal(".00000001")
                elif conflict in ("open", "close"):
                    altered[conflict] = Decimal(100)
                else:
                    altered[conflict] = 0
                covering = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=60,
                    ok=True,
                    json_data={"candle": altered},
                )
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
                self.assertTrue(TradeData.objects.filter(pk=finer.pk).exists())
                covering.json_data = {"candle": expected}
                covering.save(update_fields=["json_data"])
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 1)

    def test_cleanup_preserves_conflicting_fileless_price_summaries(self):
        symbol = self.get_symbol(save_raw=False, save_aggregated=False)
        start = self.timestamp_from
        original = pd.DataFrame(
            [
                self.get_random_trade(
                    timestamp=start + pd.Timedelta(seconds=i),
                    price=Decimal(price),
                    notional=Decimal(1),
                    tick_rule=1,
                )
                for i, price in enumerate((90, 110))
            ]
        )
        finer = TradeData.objects.create(
            symbol=symbol,
            timestamp=start,
            frequency=1,
            ok=True,
            json_data={"candle": aggregate_candle(original)},
        )
        covering = TradeData.objects.create(
            symbol=symbol,
            timestamp=start,
            frequency=60,
            ok=True,
            json_data={
                "candle": aggregate_candle(
                    original.assign(price=Decimal(100), volume=Decimal(100))
                )
            },
        )
        end = start + pd.Timedelta(hours=1)
        self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
        finer.refresh_from_db()
        self.assertEqual(finer.json_data["candle"]["low"], 90)
        self.assertEqual(finer.json_data["candle"]["high"], 110)
        covering.json_data = {"candle": aggregate_candle(original)}
        covering.save(update_fields=["json_data"])
        self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 1)

    def test_summary_only_cleanup_requires_matching_verified_totals(self):
        for complete in (False, True):
            with self.subTest(complete=complete):
                symbol = self.get_symbol(save_raw=False)
                start = self.timestamp_from
                end = start + pd.Timedelta("1h")
                raw = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=start, price=Decimal(100), notional=Decimal(1)
                        )
                    ]
                )
                payload = aggregate_candle(raw)
                finer = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=Frequency.MINUTE,
                    ok=True,
                    json_data={"candle": payload},
                )
                covering = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=Frequency.HOUR,
                    ok=True,
                    json_data={"candle": payload} if complete else None,
                )

                call_command(
                    "clean_trade_data",
                    code_name=[symbol.code_name],
                    date_from=start.strftime("%Y-%m-%d"),
                    time_from="00:00",
                    date_to=end.strftime("%Y-%m-%d"),
                    time_to="01:00",
                )

                self.assertEqual(
                    TradeData.objects.filter(pk=finer.pk).exists(), not complete
                )
                covering.refresh_from_db()
                if complete:
                    self.assertEqual(
                        covering.json_data["candle"]["volume"], Decimal(100)
                    )
                else:
                    finer.refresh_from_db()
                    self.assertEqual(finer.json_data["candle"]["volume"], Decimal(100))

    def test_partial_signed_summaries_require_matching_totals_before_cleanup(self):
        for frequency, field, (values, conflict) in product(
            (Frequency.HOUR, Frequency.DAY),
            ("volume", "notional"),
            (([-30], -10), ([-100, 200], 120), ([100], 120)),
        ):
            with self.subTest(frequency=frequency, field=field, values=values):
                symbol = self.get_symbol(save_raw=False)
                start = self.timestamp_from
                end = start + pd.Timedelta(minutes=frequency)
                # A positive minute total can hide two signed trades, -100 and +200.
                ticks_per_row = 2 if values == [100] else 1
                totals = {
                    "ticks": ticks_per_row * len(values),
                    "volume": 100 * len(values),
                    "notional": len(values),
                    field: sum(values),
                }
                finer = [
                    TradeData.objects.create(
                        symbol=symbol,
                        timestamp=start + pd.Timedelta(minutes=i),
                        frequency=1,
                        ok=True,
                        json_data={
                            "candle": {
                                "ticks": ticks_per_row,
                                "volume": 100,
                                "notional": 1,
                                field: value,
                            }
                        },
                    )
                    for i, value in enumerate(values)
                ]
                covering = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=frequency,
                    ok=True,
                    json_data={"candle": totals | {field: conflict}},
                )
                existing = TradeData.objects.filter(pk__in=[row.pk for row in finer])
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
                self.assertEqual(existing.count(), len(values))
                covering.json_data = {"candle": totals}
                covering.save(update_fields=["json_data"])
                self.assertEqual(
                    clean_trade_data_overlaps(symbol, start, end), len(values)
                )
                self.assertFalse(existing.exists())

    def test_daily_cleanup_combines_disjoint_and_overlapping_summary_coverage(self):
        for overlap in (False, True):
            for complete in (False, True):
                with self.subTest(overlap=overlap, complete=complete):
                    symbol = self.get_symbol(save_raw=False)
                    start = self.timestamp_from
                    end = start + pd.Timedelta(days=1)
                    frames = []
                    for hour in range(24 if overlap else 23):
                        at = start + pd.Timedelta(hours=hour)
                        frame = pd.DataFrame(
                            [
                                self.get_random_trade(
                                    timestamp=at,
                                    price=Decimal(100),
                                    notional=Decimal(1),
                                    tick_rule=1,
                                )
                            ]
                        )
                        payload = (
                            {"candle": aggregate_candle(frame)}
                            if hour in (0, 23)
                            else None
                        )
                        TradeData.objects.create(
                            symbol=symbol,
                            timestamp=at,
                            frequency=60,
                            ok=True,
                            json_data=payload,
                        )
                        if hour == 0:
                            frames.append(frame)
                    for minute in range(60):
                        at = start + pd.Timedelta(hours=23, minutes=minute)
                        frame = pd.DataFrame(
                            [
                                self.get_random_trade(
                                    timestamp=at,
                                    price=Decimal(100),
                                    notional=Decimal(1),
                                    tick_rule=1,
                                )
                            ]
                        )
                        TradeData.objects.create(
                            symbol=symbol,
                            timestamp=at,
                            frequency=1,
                            ok=True,
                            json_data={"candle": aggregate_candle(frame)}
                            if minute == 0
                            else None,
                        )
                        if minute == 0:
                            frames.append(frame)
                    finer = list(TradeData.objects.filter(symbol=symbol).values())
                    covering = TradeData.objects.create(
                        symbol=symbol,
                        timestamp=start,
                        frequency=1440,
                        ok=True,
                        json_data={
                            "candle": aggregate_candle(
                                pd.concat(frames) if complete else frames[0]
                            )
                        },
                    )
                    clean_trade_data_overlaps(symbol, start, end)
                    remaining = TradeData.objects.filter(symbol=symbol).exclude(
                        pk=covering.pk
                    )
                    expected = (
                        []
                        if complete
                        else [
                            row
                            for row in finer
                            if not overlap or row["frequency"] == 60
                        ]
                    )
                    self.assertEqual(list(remaining.values()), expected)
