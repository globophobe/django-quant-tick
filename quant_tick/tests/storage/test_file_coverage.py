from decimal import Decimal
from itertools import product
from unittest.mock import patch

import pandas as pd
from django.core.management import call_command

from quant_tick.constants import FileData, Frequency
from quant_tick.lib import aggregate_candle, aggregate_trades
from quant_tick.models import TradeData
from quant_tick.services.check_trade_data import trade_totals
from quant_tick.storage import (
    clean_trade_data_overlaps,
    convert_trade_data,
    convert_trade_data_to_daily,
)

from .base import TradeStorageTransactionTestCase


class FileCoverageTest(TradeStorageTransactionTestCase):
    def test_cleanup_and_compaction_preserve_first_trade_time(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                symbol = self.get_symbol(save_raw=compact)
                start, end = (
                    self.timestamp_from,
                    self.timestamp_from + pd.Timedelta(hours=1),
                )
                original = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=start + pd.Timedelta(seconds=5),
                            price=Decimal(100),
                            notional=Decimal(1),
                            tick_rule=1,
                        )
                    ]
                )
                shifted = original.assign(timestamp=start + pd.Timedelta(seconds=35))
                minute = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=1,
                    ok=True,
                    json_data={"candle": aggregate_candle(original)},
                    **(
                        {"raw_data": TradeData.prepare_data(shifted)} if compact else {}
                    ),
                )
                if compact:
                    TradeData.objects.bulk_create(
                        [
                            TradeData(
                                symbol=symbol,
                                timestamp=start + pd.Timedelta(minutes=i),
                                frequency=1,
                                ok=True,
                            )
                            for i in range(1, 60)
                        ]
                    )
                    convert_trade_data(
                        symbol, TradeData.objects.filter(symbol=symbol), start, end
                    )
                    self.assertEqual(
                        TradeData.objects.filter(symbol=symbol).count(), 60
                    )
                    minute.raw_data.save(
                        "repaired-time.parquet", TradeData.prepare_data(original)
                    )
                    convert_trade_data(
                        symbol, TradeData.objects.filter(symbol=symbol), start, end
                    )
                    self.assertEqual(TradeData.objects.filter(symbol=symbol).count(), 1)
                else:
                    covering = TradeData.objects.create(
                        symbol=symbol,
                        timestamp=start,
                        frequency=60,
                        ok=True,
                        json_data={"candle": aggregate_candle(shifted)},
                    )
                    self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
                    covering.json_data = minute.json_data
                    covering.save(update_fields=["json_data"])
                    self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 1)
                self.assertEqual(
                    TradeData.objects.get(symbol=symbol).json_data["candle"][
                        "timestamp"
                    ],
                    start + pd.Timedelta(seconds=5),
                )

    def test_cleanup_and_compaction_compare_each_stored_representation(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                symbol = self.get_symbol(save_raw=True, save_aggregated=True)
                start, end = (
                    self.timestamp_from,
                    self.timestamp_from + pd.Timedelta(hours=1),
                )
                raw = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=start,
                            price=Decimal(price),
                            notional=Decimal(1),
                            tick_rule=1,
                        )
                        for price in (90, 110)
                    ]
                )
                aggregated = aggregate_trades(raw)
                payload = {"candle": aggregate_candle(aggregated)}
                minute = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=1,
                    ok=True,
                    json_data=payload,
                    raw_data=TradeData.prepare_data(raw),
                    aggregated_data=TradeData.prepare_data(aggregated),
                )
                if compact:
                    TradeData.objects.bulk_create(
                        [
                            TradeData(
                                symbol=symbol,
                                timestamp=start + pd.Timedelta(minutes=i),
                                frequency=1,
                                ok=True,
                            )
                            for i in range(1, 60)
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
                        json_data=payload,
                        raw_data=TradeData.prepare_data(raw),
                        aggregated_data=TradeData.prepare_data(aggregated),
                    )
                    self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 1)
                self.assertFalse(TradeData.objects.filter(pk=minute.pk).exists())
                hour = TradeData.objects.get(symbol=symbol)
                self.assertEqual(
                    hour.get_data_frame(FileData.RAW).price.tolist(), [90, 110]
                )
                self.assertEqual(hour.json_data["candle"]["low"], 110)
                TradeData.objects.bulk_create(
                    [
                        TradeData(
                            symbol=symbol,
                            timestamp=start + pd.Timedelta(hours=i),
                            frequency=60,
                            ok=True,
                        )
                        for i in range(1, 24)
                    ]
                )
                self.assertEqual(
                    trade_totals(symbol, start, start + pd.Timedelta(days=1))[0][
                        "volume"
                    ],
                    200,
                )

    def test_compaction_keeps_all_three_files_and_uses_the_filtered_trades(self):
        symbol = self.get_symbol(
            save_raw=True, save_aggregated=True, significant_trade_filter=200
        )
        start = self.timestamp_from
        raw = pd.DataFrame(
            [
                self.get_random_trade(
                    timestamp=start + pd.Timedelta(seconds=second),
                    price=Decimal(price),
                    notional=Decimal(1),
                    tick_rule=1,
                )
                for second, price in ((0, 90), (0, 100), (1, 210), (2, 50))
            ]
        )
        reference = pd.DataFrame(
            [{"timestamp": start, "volume": 450, "notional": 4, "trades": 4}]
        )
        (minute,) = TradeData.write(
            symbol, start, start + pd.Timedelta("1min"), reference, raw_trades=raw
        )
        TradeData.objects.bulk_create(
            [
                TradeData(
                    symbol=symbol,
                    timestamp=start + pd.Timedelta(minutes=i),
                    frequency=1,
                    ok=True,
                )
                for i in range(1, 60)
            ]
        )
        originals = {field: minute.get_data_frame(field) for field in FileData}
        self.assertTrue(pd.isna(originals[FileData.FILTERED].ticks.iloc[-1]))
        self.assertEqual(
            [
                originals[field].price.iloc[0]
                for field in (FileData.RAW, FileData.AGGREGATED, FileData.FILTERED)
            ],
            [90, 100, 210],
        )

        with patch.object(
            TradeData,
            "get_data_frame",
            autospec=True,
            side_effect=TradeData.get_data_frame,
        ) as read:
            convert_trade_data_to_daily(symbol, start, start + pd.Timedelta("1h"))
        self.assertCountEqual(
            [call.args for call in read.call_args_list],
            [(minute, field) for field in FileData],
        )
        hour = TradeData.objects.get(symbol=symbol, frequency=Frequency.HOUR)
        for field, frame in originals.items():
            pd.testing.assert_frame_equal(hour.get_data_frame(field), frame)
        self.assertEqual(
            hour.json_data["candle"],
            aggregate_candle(
                originals[FileData.FILTERED],
                min_volume_exponent=1,
                min_notional_exponent=1,
            ),
        )

    def test_compaction_preserves_prices_that_disagree_with_the_source_summary(self):
        symbol = self.get_symbol(save_raw=True)
        start, end = self.timestamp_from, self.timestamp_from + pd.Timedelta(hours=1)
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
        minute = TradeData.objects.create(
            symbol=symbol,
            timestamp=start,
            frequency=1,
            ok=True,
            json_data={"candle": aggregate_candle(original)},
            raw_data=TradeData.prepare_data(
                original.assign(price=Decimal(100), volume=Decimal(100))
            ),
        )
        TradeData.objects.bulk_create(
            [
                TradeData(
                    symbol=symbol,
                    timestamp=start + pd.Timedelta(minutes=i),
                    frequency=1,
                    ok=True,
                )
                for i in range(1, 60)
            ]
        )
        convert_trade_data(symbol, TradeData.objects.filter(symbol=symbol), start, end)
        self.assertEqual(TradeData.objects.filter(symbol=symbol).count(), 60)
        minute.refresh_from_db()
        self.assertEqual(minute.json_data["candle"]["low"], 90)
        minute.raw_data.save("repaired.parquet", TradeData.prepare_data(original))
        convert_trade_data(symbol, TradeData.objects.filter(symbol=symbol), start, end)
        self.assertEqual(
            TradeData.objects.get(symbol=symbol).json_data["candle"]["low"], 90
        )

    def test_cleanup_checks_the_covering_files_own_saved_prices(self):
        symbol = self.get_symbol(save_raw=True)
        start, end = self.timestamp_from, self.timestamp_from + pd.Timedelta(hours=1)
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
            raw_data=TradeData.prepare_data(original),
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
            raw_data=TradeData.prepare_data(original),
        )
        self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
        self.assertTrue(TradeData.objects.filter(pk=finer.pk).exists())
        covering.json_data = finer.json_data
        covering.save(update_fields=["json_data"])
        self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 1)

    def test_cleanup_preserves_original_trade_prices_until_the_file_matches(self):
        for field, ok in product(
            (FileData.RAW, FileData.AGGREGATED), (True, None, False)
        ):
            with self.subTest(field=field, ok=ok):
                symbol = self.get_symbol(
                    save_raw=field == FileData.RAW,
                    save_aggregated=field == FileData.AGGREGATED,
                )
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
                extra = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=start + pd.Timedelta(minutes=2),
                            price=Decimal(100),
                            notional=Decimal(1),
                            tick_rule=1,
                        )
                    ]
                )
                altered = original.assign(price=Decimal(100), volume=Decimal(100))
                covering_frame = pd.concat([altered, extra], ignore_index=True)
                finer = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=1,
                    ok=ok,
                    json_data={"candle": aggregate_candle(original)}
                    if ok is not None
                    else None,
                    **{field: TradeData.prepare_data(original)},
                )
                covering = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=60,
                    ok=True,
                    json_data={"candle": aggregate_candle(covering_frame)},
                    **{field: TradeData.prepare_data(covering_frame)},
                )
                end = start + pd.Timedelta(hours=1)
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
                finer.refresh_from_db()
                self.assertEqual(finer.get_data_frame(field).price.tolist(), [90, 110])
                repaired = pd.concat([original, extra], ignore_index=True)
                covering.json_data = {"candle": aggregate_candle(repaired)}
                getattr(covering, field).save(
                    "repaired.parquet", TradeData.prepare_data(repaired), save=True
                )
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 1)
                self.assertFalse(TradeData.objects.filter(pk=finer.pk).exists())
                self.assertEqual(
                    covering.get_data_frame(field).price.tolist(), [90, 110, 100]
                )

    def create_overlapping_files(self, symbol, end, frequency, condition):
        start = self.timestamp_from
        step = pd.Timedelta(minutes=frequency)
        count = (end - start) // step
        # Use the same three intervals for sparse coverage and its damaged variants.
        offsets = (
            range(count) if condition == "complete" else (0, count // 2, count - 1)
        )
        raw = pd.DataFrame(
            [
                self.get_random_trade(
                    timestamp=start + index * step,
                    price=Decimal(100 + index),
                    notional=Decimal(1),
                    tick_rule=1,
                )
                for index in offsets
            ]
        )
        candles = raw[["timestamp", "notional"]].set_index("timestamp")
        if condition == "aggregate_only":
            frames = {"aggregated_trades": aggregate_trades(raw)}
        else:
            frames = {"raw_trades": raw.iloc[:1] if condition == "invalid" else raw}
        (larger,) = TradeData.write(symbol, start, end, candles, **frames)
        self.assertEqual(larger.ok, condition != "invalid")
        if condition == "unknown":
            larger.ok = None
            larger.save(update_fields=["ok"])
        if condition == "aggregate_only":
            self.assertFalse(larger.raw_data.name)

        finer = []
        for index, timestamp in enumerate(raw.timestamp):
            frame = raw.iloc[[index]]
            finer.append(
                TradeData.objects.create(
                    symbol=symbol,
                    timestamp=timestamp,
                    frequency=frequency,
                    ok=True,
                    json_data={"candle": aggregate_candle(frame)},
                    raw_data=TradeData.prepare_data(frame),
                    aggregated_data=TradeData.prepare_data(aggregate_trades(frame)),
                )
            )
        return larger, finer, raw

    def damage_covering_file(self, larger, field, condition, raw):
        stored = getattr(larger, field)
        if condition == "missing":
            stored.storage.delete(stored.name)
            return

        if condition == "corrupt":
            content = b"PAR1truncated"
        else:
            frame = raw.iloc[:1] if condition == "incomplete" else raw.copy()
            if condition == "misplaced":
                frame.loc[1, "timestamp"] = frame.loc[0, "timestamp"]
            if field == FileData.AGGREGATED:
                frame = aggregate_trades(frame)
            content = TradeData.prepare_data(frame).read()
        with stored.storage.open(stored.name, "wb") as output:
            output.write(content)
            output.truncate()

    def assert_cleanup_result(self, symbol, larger, finer, condition, damaged):
        rows = list(TradeData.objects.filter(symbol=symbol))
        fields = symbol.trade_data_fields
        if condition in ("complete", "sparse"):
            self.assertEqual(rows, [larger])
            for field in fields:
                self.assertEqual(len(rows[0].get_data_frame(field)), len(finer))
                for row in finer:
                    deleted = getattr(row, field)
                    self.assertFalse(deleted.storage.exists(deleted.name))
            return

        expected = finer if condition == "missing" else [larger, *finer]
        self.assertCountEqual(rows, expected)
        for row in rows:
            if row != larger:
                self.assertTrue(row.ok)
                for field in fields:
                    self.assertFalse(row.get_data_frame(field).empty)
                continue
            for field in fields:
                if condition == "corrupt" and field == damaged:
                    with self.assertRaises((OSError, ValueError)):
                        row.get_data_frame(field)
                elif condition == "aggregate_only" and field == FileData.RAW:
                    self.assertFalse(row.raw_data.name)
                else:
                    self.assertFalse(row.get_data_frame(field).empty)

    def test_overlap_cleanup_requires_validated_coverage_for_each_file_type(self):
        partitions = (
            (Frequency.HOUR, Frequency.MINUTE),
            (Frequency.DAY, Frequency.HOUR),
        )
        cases = [
            ("complete", None),
            ("sparse", None),
            ("invalid", None),
            ("unknown", None),
            ("aggregate_only", None),
            *product(
                ("missing", "corrupt", "incomplete", "misplaced"),
                (FileData.RAW, FileData.AGGREGATED),
            ),
        ]
        start = self.timestamp_from
        for (covering, frequency), (condition, damaged) in product(partitions, cases):
            with self.subTest(covering=covering, condition=condition, field=damaged):
                symbol = self.get_symbol(save_raw=True, save_aggregated=True)
                end = start + pd.Timedelta(minutes=covering)
                larger, finer, raw = self.create_overlapping_files(
                    symbol, end, frequency, condition
                )
                if damaged:
                    self.damage_covering_file(larger, damaged, condition, raw)

                call_command(
                    "clean_trade_data",
                    code_name=[symbol.code_name],
                    date_from=start.strftime("%Y-%m-%d"),
                    time_from=start.strftime("%H:%M"),
                    date_to=end.strftime("%Y-%m-%d"),
                    time_to=end.strftime("%H:%M"),
                )
                self.assert_cleanup_result(symbol, larger, finer, condition, damaged)

    def test_signed_partial_coverage_uses_exact_raw_intervals(self):
        symbol = self.get_symbol(save_raw=True)
        start = self.timestamp_from
        frame = pd.DataFrame(
            [
                self.get_random_trade(
                    timestamp=start + pd.Timedelta(minutes=i),
                    price=Decimal(100),
                    notional=Decimal(1),
                    tick_rule=1,
                )
                | {"volume": Decimal(volume)}
                for i, volume in enumerate((-100, 200, 50))
            ]
        )
        for i in range(2):
            subset = frame.iloc[i : i + 1]
            row = TradeData.objects.create(
                symbol=symbol,
                timestamp=start + pd.Timedelta(minutes=i),
                frequency=1,
                ok=True,
                json_data={"candle": aggregate_candle(subset)},
            )
            row.raw_data.save("data.parquet", TradeData.prepare_data(subset), save=True)
        covering = TradeData.objects.create(
            symbol=symbol,
            timestamp=start,
            frequency=60,
            ok=True,
            json_data={"candle": aggregate_candle(frame)},
        )
        covering.raw_data.save("data.parquet", TradeData.prepare_data(frame), save=True)
        self.assertEqual(
            clean_trade_data_overlaps(symbol, start, start + pd.Timedelta(hours=1)), 2
        )
        self.assertEqual(TradeData.objects.filter(symbol=symbol).count(), 1)
        totals, _ = trade_totals(symbol, start, start + pd.Timedelta(hours=1))
        self.assertEqual(totals["volume"], 150)
        self.assertEqual(totals["ticks"], 3)

    def test_cleanup_skips_malformed_file_and_continues_to_next_hour(self):
        symbol = self.get_symbol()
        start = self.timestamp_from - pd.Timedelta(days=1)
        finer = []
        for hour in range(2):
            at = start + pd.Timedelta(hours=hour)
            frame = pd.DataFrame(
                [
                    self.get_random_trade(
                        timestamp=at + pd.Timedelta(minutes=minute),
                        price=Decimal(100),
                        notional=Decimal(1),
                    )
                    for minute in range(60)
                ]
            )
            TradeData.objects.create(
                symbol=symbol,
                timestamp=at,
                frequency=60,
                ok=True,
                json_data={"candle": aggregate_candle(frame)},
                raw_data=TradeData.prepare_data(
                    frame.drop(columns="tickRule") if hour == 0 else frame
                ),
            )
            for minute in range(60):
                subset = frame.iloc[[minute]]
                row = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=at + pd.Timedelta(minutes=minute),
                    frequency=1,
                    ok=True,
                    json_data={"candle": aggregate_candle(subset)},
                    raw_data=TradeData.prepare_data(subset),
                )
                finer.append((hour, row))
        with self.assertLogs("quant_tick.storage", level="WARNING"):
            call_command(
                "clean_trade_data",
                code_name=[symbol.code_name],
                date_from=start.strftime("%Y-%m-%d"),
                time_from="00:00",
                date_to=start.strftime("%Y-%m-%d"),
                time_to="02:00",
            )
        for hour, row in finer:
            self.assertEqual(TradeData.objects.filter(pk=row.pk).exists(), hour == 0)
            self.assertEqual(row.raw_data.storage.exists(row.raw_data.name), hour == 0)
