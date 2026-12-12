import os
from contextlib import ExitStack
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd
from django.core.files.storage import InMemoryStorage
from django.db import transaction
from django.test import TestCase
from storages.backends.gcloud import GoogleCloudStorage

from quant_tick.constants import Exchange, FileData, Frequency, SymbolType
from quant_tick.controllers.iterators import TradeDataIterator
from quant_tick.lib import get_min_time
from quant_tick.models import TradeData
from quant_tick.storage import clean_unlinked_trade_data_files

from ..base import BaseWriteTradeDataTest


class WriteTradeDataTest(BaseWriteTradeDataTest, TestCase):
    def test_compacted_partition_covers_a_slice_across_the_dst_fold(self):
        zone = ZoneInfo("America/New_York")
        start = datetime(2026, 11, 1, 1, 15, fold=0, tzinfo=zone)
        end = datetime(2026, 11, 1, 1, 15, fold=1, tzinfo=zone)
        lower, upper = start.astimezone(UTC), end.astimezone(UTC)
        symbol = self.get_symbol()
        day = pd.Timestamp(lower).normalize()
        TradeData.objects.create(symbol=symbol, timestamp=day, frequency=1440, ok=True)
        for bounds in ((start, end), (lower, upper)):
            self.assertTrue(TradeData.objects.has_timestamps(symbol, *bounds))
        self.assertEqual(list(TradeDataIterator(symbol).iter_all(lower, upper)), [])
        for lower, upper, covered in (
            (day - pd.Timedelta("1min"), day + pd.Timedelta("1min"), False),
            (day - pd.Timedelta("30s"), day + pd.Timedelta("30s"), False),
            (day + pd.Timedelta("1h59s"), day + pd.Timedelta("1h61s"), True),
        ):
            with self.subTest(lower=lower, upper=upper):
                self.assertEqual(
                    TradeData.objects.has_timestamps(symbol, lower, upper), covered
                )
        TradeData.objects.create(
            symbol=symbol, timestamp=day - pd.Timedelta("1d"), frequency=1440, ok=True
        )
        for offset in ("1ns", "1us"):
            with self.subTest(offset=offset):
                self.assertTrue(
                    TradeData.objects.has_timestamps(
                        symbol, day - pd.Timedelta("30s"), day + pd.Timedelta(offset)
                    )
                )
                self.assertTrue(
                    TradeData.objects.has_timestamps(
                        symbol, day - pd.Timedelta(offset), day + pd.Timedelta("30s")
                    )
                )

    def test_trade_retry_fetches_the_missing_leading_partial_minute(self):
        day = pd.Timestamp("2026-01-05T00:00Z")
        symbol = self.get_symbol()
        TradeData.objects.create(symbol=symbol, timestamp=day, frequency=1440, ok=True)
        for seconds in (0, 30):
            with self.subTest(seconds=seconds):
                lower = day - pd.Timedelta(seconds=60 - seconds)
                upper = day + pd.Timedelta("30s")
                self.assertFalse(TradeData.objects.has_timestamps(symbol, lower, upper))
                self.assertEqual(
                    list(TradeDataIterator(symbol).iter_all(lower, upper, retry=True)),
                    [(day - pd.Timedelta("1min"), day)],
                )

    def test_direct_iterator_recognizes_hourly_coverage_across_spring_dst(self):
        start = pd.Timestamp("2026-03-08T07:00Z")
        symbol = self.get_symbol()
        TradeData.objects.create(symbol=symbol, timestamp=start, frequency=60, ok=True)
        lower, upper = start + pd.Timedelta("15min"), start + pd.Timedelta("30min")
        zone = ZoneInfo("America/New_York")
        for bounds in (
            (lower, upper),
            tuple(at.tz_convert(zone).to_pydatetime() for at in (lower, upper)),
        ):
            self.assertEqual(list(TradeDataIterator(symbol).iter_all(*bounds)), [])

    def test_write_partition_duration_uses_utc_across_dst(self):
        lord_howe = ZoneInfo("Australia/Lord_Howe")
        new_york = ZoneInfo("America/New_York")
        for start, end, minutes, partitions in (
            (
                datetime(2026, 10, 4, 1, 30, tzinfo=lord_howe),
                datetime(2026, 10, 4, 2, 30, tzinfo=lord_howe),
                30,
                30,
            ),
            (
                datetime(2026, 11, 1, 1, tzinfo=new_york, fold=0),
                datetime(2026, 11, 1, 1, tzinfo=new_york, fold=1),
                60,
                1,
            ),
        ):
            self.timestamp_from = start.astimezone(UTC)
            for utc in (False, True):
                with self.subTest(start=start, utc=utc):
                    symbol = self.get_symbol(
                        api_symbol=f"dst-{minutes}-{utc}", save_raw=True
                    )
                    lower = self.timestamp_from if utc else start
                    upper = end.astimezone(UTC) if utc else end
                    self.assertFalse(
                        TradeData.objects.has_timestamps(symbol, lower, upper)
                    )
                    self.assertTrue(
                        TradeData.validate(
                            symbol,
                            lower,
                            upper,
                            self.get_exchange_candles("10"),
                            raw_trades=self.get_raw_validation_data("dst"),
                        )
                    )
                    rows = TradeData.write(
                        symbol,
                        lower,
                        upper,
                        self.get_exchange_candles("10"),
                        raw_trades=self.get_raw_validation_data("dst"),
                    )
                    self.assertEqual(sum(row.frequency for row in rows), minutes)
                    self.assertEqual(len(rows), partitions)
                    self.assertTrue(rows[0].ok)
                    self.assertTrue(
                        TradeData.objects.has_timestamps(symbol, lower, upper)
                    )
                    self.assertEqual(
                        rows[0].get_data_frame(FileData.RAW).price.tolist(), [100]
                    )

    def setUp(self):
        super().setUp()
        self.timestamp_to = self.timestamp_from + pd.Timedelta("1min")

    def get_raw_validation_data(self, uid: str) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "uid": uid,
                    "timestamp": self.timestamp_from + pd.Timedelta("10s"),
                    "nanoseconds": 0,
                    "price": Decimal(100),
                    "volume": Decimal(1000),
                    "notional": Decimal(10),
                    "tickRule": 1,
                    "ticks": 1,
                }
            ]
        )

    def get_aggregated_validation_data(self, uid: str) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "uid": uid,
                    "timestamp": self.timestamp_from + pd.Timedelta("10s"),
                    "nanoseconds": 0,
                    "price": Decimal(100),
                    "volume": Decimal(1000),
                    "notional": Decimal(10),
                    "tickRule": 1,
                    "ticks": 1,
                    "high": Decimal(101),
                    "low": Decimal(99),
                    "totalBuyVolume": Decimal(1000),
                    "totalVolume": Decimal(1000),
                    "totalBuyNotional": Decimal(10),
                    "totalNotional": Decimal(10),
                    "totalBuyTicks": 1,
                    "totalTicks": 1,
                }
            ]
        )

    def get_exchange_candles(self, notional: str) -> pd.DataFrame:
        return pd.DataFrame(
            [{"timestamp": self.timestamp_from, "notional": Decimal(notional)}]
        ).set_index("timestamp")

    def get_validation_cases(self):
        return (
            (
                "raw",
                {"save_raw": True},
                {"raw_trades": self.get_raw_validation_data("raw-1")},
                FileData.RAW,
            ),
            (
                "aggregated",
                {"save_aggregated": False},
                {
                    "aggregated_trades": self.get_aggregated_validation_data(
                        "aggregated-1"
                    )
                },
                None,
            ),
            (
                "significant",
                {"significant_trade_filter": 1000},
                {
                    "filtered_trades": self.get_aggregated_validation_data(
                        "significant-1"
                    )
                },
                FileData.FILTERED,
            ),
        )

    def test_write_trade_data(self):
        symbol = self.get_symbol()
        raw = self.get_raw(self.timestamp_from)
        TradeData.write(
            symbol,
            self.timestamp_from,
            self.timestamp_to,
            pd.DataFrame([]),
            raw_trades=raw,
        )
        row = raw.iloc[0]
        trade_data = TradeData.objects.all()
        self.assertEqual(trade_data.count(), 1)
        t = trade_data[0]
        self.assertEqual(t.symbol, symbol)
        self.assertEqual(t.uid, row.uid)
        self.assertEqual(t.timestamp, row.timestamp)
        self.assertFalse(t.ok)

    def test_write_rejects_lost_lease_before_replacing_partition(self):
        symbol = self.get_symbol(api_symbol="lease-test")
        TradeData.write(
            symbol,
            self.timestamp_from,
            self.timestamp_to,
            pd.DataFrame([]),
            raw_trades=self.get_raw_validation_data("original"),
        )

        def reject_lease():
            type(symbol).objects.filter(pk=symbol.pk).update(api_symbol="stale-write")
            raise RuntimeError("lease ownership lost")

        with self.assertRaisesRegex(RuntimeError, "ownership lost"):
            TradeData.write(
                symbol,
                self.timestamp_from,
                self.timestamp_to,
                pd.DataFrame([]),
                raw_trades=self.get_raw_validation_data("replacement"),
                assert_lease_owned=reject_lease,
            )

        symbol.refresh_from_db()
        self.assertEqual(symbol.api_symbol, "lease-test")
        self.assertEqual(
            TradeData.objects.get(symbol=symbol, timestamp=self.timestamp_from).uid,
            "original",
        )

    def test_write_trade_data_validates_exchange_candle(self):
        for (
            name,
            symbol_kwargs,
            trade_kwargs,
            stored_data,
        ) in self.get_validation_cases():
            with self.subTest(name=name):
                symbol = self.get_symbol(api_symbol=name, **symbol_kwargs)

                rows = TradeData.write(
                    symbol,
                    self.timestamp_from,
                    self.timestamp_to,
                    self.get_exchange_candles("10"),
                    **trade_kwargs,
                )

                self.assertEqual(len(rows), 1)
                trade_data = TradeData.objects.get(symbol=symbol)
                self.assertTrue(trade_data.ok)
                self.assertEqual(trade_data.uid, f"{name}-1")
                self.assertEqual(set(trade_data.json_data), {"candle"})
                for file_data in FileData:
                    self.assertEqual(
                        trade_data.has_data_frame(file_data),
                        file_data == stored_data,
                    )
                self.assertEqual(
                    trade_data.json_data["candle"]["notional"],
                    Decimal(10),
                )

    def test_write_trade_data_marks_mismatched_candle_not_ok(self):
        for (
            name,
            symbol_kwargs,
            trade_kwargs,
            _stored_data,
        ) in self.get_validation_cases():
            with self.subTest(name=name):
                symbol = self.get_symbol(api_symbol=name, **symbol_kwargs)

                rows = TradeData.write(
                    symbol,
                    self.timestamp_from,
                    self.timestamp_to,
                    self.get_exchange_candles("11"),
                    **trade_kwargs,
                )

                self.assertEqual(len(rows), 1)
                self.assertFalse(TradeData.objects.get(symbol=symbol).ok)

    def test_validate_trade_data_does_not_write(self):
        symbol = self.get_symbol(save_raw=True)

        ok = TradeData.validate(
            symbol,
            self.timestamp_from,
            self.timestamp_to,
            self.get_exchange_candles("10"),
            raw_trades=self.get_raw_validation_data("raw-1"),
        )

        self.assertTrue(ok)
        self.assertFalse(TradeData.objects.filter(symbol=symbol).exists())

    def test_missing_minutes_cannot_cancel_each_others_trade_quantities(self):
        for partial in (False, True):
            with self.subTest(partial=partial):
                symbol = self.get_symbol(
                    exchange=Exchange.PHOENIX,
                    api_symbol=f"cancellation-{partial}",
                    save_raw=True,
                )
                start = self.timestamp_from
                quantities = [1, 1, -1] if partial else [1, -1]
                candles = pd.DataFrame(
                    {
                        "notional": [Decimal(value) for value in quantities],
                        "volume": [Decimal(value * 100) for value in quantities],
                    },
                    index=[
                        start + pd.Timedelta(minutes=i) for i in range(len(quantities))
                    ],
                )
                raw = (
                    pd.DataFrame(
                        [
                            self.get_random_trade(
                                timestamp=start,
                                price=Decimal(100),
                                notional=Decimal(1),
                            )
                        ]
                    )
                    if partial
                    else pd.DataFrame()
                )
                TradeData.write(
                    symbol,
                    start,
                    start + pd.Timedelta(hours=1),
                    candles,
                    raw_trades=raw,
                )
                self.assertTrue(TradeData.objects.filter(symbol=symbol).exists())
                self.assertFalse(
                    TradeData.objects.filter(symbol=symbol, ok=True).exists()
                )

    def test_bybit_inverse_validates_contract_volume_despite_rounded_turnover(self):
        symbol = self.get_symbol(
            exchange=Exchange.BYBIT_INVERSE,
            api_symbol="BTCUSD",
            symbol_type=SymbolType.PERPETUAL,
        )
        raw = pd.DataFrame(
            [
                {
                    "uid": f"inverse-{index}",
                    "timestamp": self.timestamp_from + pd.Timedelta(seconds=index),
                    "nanoseconds": 0,
                    "price": Decimal(price),
                    "volume": Decimal(size),
                    "notional": Decimal(size) / Decimal(price),
                    "tickRule": side,
                    "ticks": 1,
                }
                for index, (size, price, side) in enumerate(
                    [
                        ("13", "81268.00", -1),
                        ("6", "81268.10", 1),
                        ("13", "81268.00", -1),
                        ("6", "81268.10", 1),
                    ]
                )
            ]
        )
        candles = self.get_exchange_candles("0.00046756")
        candles["volume"] = Decimal(38)
        original_candles = candles.copy()

        for name, frame, reference, expected in (
            ("complete", raw, candles, True),
            ("missing_trade", raw.iloc[:-1], candles, False),
            ("missing_minute", raw.iloc[:0], candles, False),
            ("missing_reference", raw, pd.DataFrame([]), None),
        ):
            with self.subTest(name=name):
                self.assertIs(
                    TradeData.validate(
                        symbol,
                        self.timestamp_from,
                        self.timestamp_to,
                        reference,
                        raw_trades=frame,
                    ),
                    expected,
                )
                rows = TradeData.write(
                    symbol,
                    self.timestamp_from,
                    self.timestamp_to,
                    reference,
                    raw_trades=frame,
                )
                stored = TradeData.objects.get(pk=rows[0].pk)
                self.assertIs(stored.ok, expected)
                if not frame.empty:
                    self.assertEqual(
                        stored.json_data["candle"]["notional"],
                        frame["notional"].sum(),
                    )
                pd.testing.assert_frame_equal(candles, original_candles)

    def test_bybit_spot_and_linear_validate_base_quantity(self):
        raw = self.get_raw_validation_data("trade")
        for exchange, symbol_type in (
            (Exchange.BYBIT, SymbolType.SPOT),
            (Exchange.BYBIT_LINEAR, SymbolType.PERPETUAL),
        ):
            symbol = self.get_symbol(
                exchange=exchange,
                api_symbol="BTCUSDT",
                symbol_type=symbol_type,
            )
            for notional, expected in (("10", True), ("11", False)):
                with self.subTest(exchange=exchange, notional=notional):
                    candles = self.get_exchange_candles(notional)
                    candles["volume"] = Decimal("999.99999998")
                    self.assertIs(
                        TradeData.validate(
                            symbol,
                            self.timestamp_from,
                            self.timestamp_to,
                            candles,
                            raw_trades=raw,
                        ),
                        expected,
                    )

    def test_write_trade_data_marks_bitfinex_omitted_candle_no_trade_ok(self):
        symbol = self.get_symbol(exchange=Exchange.BITFINEX, api_symbol="tBTCF0:USTF0")
        empty_raw = self.get_raw_validation_data("raw-1").iloc[0:0]

        rows = TradeData.write(
            symbol,
            self.timestamp_from,
            self.timestamp_to,
            pd.DataFrame([]),
            raw_trades=empty_raw,
        )

        self.assertEqual(len(rows), 1)
        self.assertTrue(TradeData.objects.get(symbol=symbol).ok)

    def test_omitted_bitfinex_candle_still_requires_an_explicit_trade_frame(self):
        symbol = self.get_symbol(exchange=Exchange.BITFINEX, api_symbol="tBTCF0:USTF0")
        args = symbol, self.timestamp_from, self.timestamp_to, pd.DataFrame()
        for method in (TradeData.validate, TradeData.write):
            with (
                self.subTest(method=method.__name__),
                self.assertRaisesRegex(ValueError, "is required"),
            ):
                method(*args)

        ok = TradeData.validate(*args, raw_trades=pd.DataFrame())

        self.assertTrue(ok)
        self.assertFalse(TradeData.objects.filter(symbol=symbol).exists())

    def test_write_trade_data_uses_provided_frames_without_reaggregating(self):
        symbol = self.get_symbol(
            save_raw=True,
            save_aggregated=True,
            significant_trade_filter=1000,
        )
        raw = self.get_raw_validation_data("raw-1")
        aggregated = self.get_aggregated_validation_data("aggregated-1")
        filtered = self.get_aggregated_validation_data("filtered-1")
        filtered["high"] = Decimal(105)

        with (
            patch("quant_tick.lib.trade_partition.aggregate_trades") as aggregate_mock,
            patch(
                "quant_tick.lib.trade_partition.volume_filter_with_time_window"
            ) as filter_mock,
        ):
            rows = TradeData.write(
                symbol,
                self.timestamp_from,
                self.timestamp_to,
                self.get_exchange_candles("10"),
                raw_trades=raw,
                aggregated_trades=aggregated,
                filtered_trades=filtered,
            )

        aggregate_mock.assert_not_called()
        filter_mock.assert_not_called()
        self.assertEqual(len(rows), 1)
        trade_data = TradeData.objects.get(symbol=symbol)
        self.assertTrue(trade_data.ok)
        self.assertEqual(trade_data.uid, "raw-1")
        self.assertEqual(trade_data.json_data["candle"]["high"], Decimal(105))
        self.assertTrue(trade_data.has_data_frame(FileData.RAW))
        self.assertTrue(trade_data.has_data_frame(FileData.AGGREGATED))
        self.assertTrue(trade_data.has_data_frame(FileData.FILTERED))

    def test_write_trade_data_does_not_save_unconfigured_provided_frames(self):
        symbol = self.get_symbol(
            save_raw=False,
            save_aggregated=False,
            significant_trade_filter=0,
        )

        rows = TradeData.write(
            symbol,
            self.timestamp_from,
            self.timestamp_to,
            self.get_exchange_candles("10"),
            raw_trades=self.get_raw_validation_data("raw-1"),
            aggregated_trades=self.get_aggregated_validation_data("aggregated-1"),
            filtered_trades=self.get_aggregated_validation_data("filtered-1"),
        )

        self.assertEqual(len(rows), 1)
        trade_data = TradeData.objects.get(symbol=symbol)
        self.assertTrue(trade_data.ok)
        self.assertEqual(trade_data.uid, "raw-1")
        for file_data in FileData:
            self.assertFalse(trade_data.has_data_frame(file_data))

    def test_write_trade_data_rejects_mismatched_frame_totals(self):
        cases = (
            (
                "aggregated-volume",
                "aggregated_trades",
                "totalVolume",
                Decimal(999),
                "aggregated_trades volume",
            ),
            (
                "filtered-notional",
                "filtered_trades",
                "totalNotional",
                Decimal(11),
                "filtered_trades notional",
            ),
        )

        for api_symbol, frame_name, field, value, message in cases:
            with self.subTest(frame_name=frame_name, field=field):
                symbol = self.get_symbol(
                    api_symbol=api_symbol,
                    save_raw=True,
                    save_aggregated=True,
                    significant_trade_filter=1000,
                )
                existing = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=self.timestamp_from,
                    frequency=Frequency.MINUTE,
                    ok=True,
                )
                raw = self.get_raw_validation_data("raw-1")
                aggregated = self.get_aggregated_validation_data("aggregated-1")
                filtered = self.get_aggregated_validation_data("filtered-1")
                frames = {
                    "raw_trades": raw,
                    "aggregated_trades": aggregated,
                    "filtered_trades": filtered,
                }
                frames[frame_name].loc[0, field] = value

                with self.assertRaisesRegex(ValueError, message):
                    TradeData.write(
                        symbol,
                        self.timestamp_from,
                        self.timestamp_to,
                        self.get_exchange_candles("10"),
                        **frames,
                    )

                rows = list(TradeData.objects.filter(symbol=symbol))
                self.assertEqual(rows, [existing])
                self.assertTrue(rows[0].ok)

    def test_retry_raw_trade(self):
        symbol = self.get_symbol(save_raw=True)
        raw = self.get_raw(self.timestamp_from)
        for i in range(2):
            with self.captureOnCommitCallbacks(execute=True):
                TradeData.write(
                    symbol,
                    self.timestamp_from,
                    self.timestamp_to,
                    pd.DataFrame([]),
                    raw_trades=raw,
                )
        trade_data = TradeData.objects.all()
        self.assertEqual(trade_data.count(), 1)
        t = trade_data[0]
        filename = Path(t.raw_data.name).name
        self.assertRegex(
            filename,
            rf"^{self.timestamp_from:%H%M}-{int(Frequency.MINUTE)}m-[0-9a-f]{{32}}\.parquet$",
        )

        storage = t.raw_data.storage
        path = Path("test-trades") / Path("/".join(t.symbol.upload_path)) / "raw"
        p = str(path.resolve())

        directories, _ = storage.listdir(p)
        self.assertEqual(len(directories), 1)
        directory = directories[0]
        d = path / directory
        _, files = storage.listdir(d)
        self.assertEqual(len(files), 1)
        fname = files[0]
        self.assertEqual(filename, fname)

    def test_failed_replacement_preserves_validated_files_until_commit(self):
        original_save = TradeData.save

        def fail_after_upload(instance, *args, **kwargs):
            original_save(instance, *args, **kwargs)
            raise OSError("replacement failed")

        for failure in ("upload", "database"):
            with self.subTest(failure=failure):
                symbol = self.get_symbol(
                    api_symbol=failure, save_raw=True, save_aggregated=True
                )
                raw = self.get_raw_validation_data("original")
                candles = self.get_exchange_candles("10")
                original = TradeData.write(
                    symbol,
                    self.timestamp_from,
                    self.timestamp_to,
                    candles,
                    raw_trades=raw,
                )[0]
                self.assertTrue(original.ok)
                originals = {
                    field: getattr(original, field).name
                    for field in (FileData.RAW, FileData.AGGREGATED)
                }
                storage = original.raw_data.storage
                contents = {}
                for name in originals.values():
                    with storage.open(name, "rb") as stream:
                        contents[name] = stream.read()
                save = storage.save
                calls = []

                def upload(
                    name,
                    content,
                    *,
                    calls=calls,
                    originals=originals,
                    failure=failure,
                    save=save,
                    **kwargs,
                ):
                    calls.append(name)
                    self.assertNotIn(name, originals.values())
                    if failure == "upload" and len(calls) == 2:
                        raise OSError("replacement failed")
                    return save(name, content, **kwargs)

                with (
                    self.captureOnCommitCallbacks(execute=True),
                    patch.object(storage, "save", side_effect=upload),
                    patch.object(
                        TradeData,
                        "save",
                        autospec=True,
                        side_effect=fail_after_upload
                        if failure == "database"
                        else original_save,
                    ),
                    self.assertRaisesRegex(OSError, "replacement failed"),
                ):
                    TradeData.write(
                        symbol,
                        self.timestamp_from,
                        self.timestamp_to,
                        candles,
                        raw_trades=self.get_raw_validation_data("replacement"),
                    )
                restored = TradeData.objects.get(pk=original.pk)
                self.assertTrue(restored.ok)
                for field, name in originals.items():
                    self.assertEqual(getattr(restored, field).name, name)
                    with storage.open(name, "rb") as stream:
                        self.assertEqual(stream.read(), contents[name])
                    self.assertFalse(restored.get_data_frame(field).empty)

                with self.captureOnCommitCallbacks(execute=True):
                    replacement = TradeData.write(
                        symbol,
                        self.timestamp_from,
                        self.timestamp_to,
                        candles,
                        raw_trades=self.get_raw_validation_data("success"),
                    )[0]
                    for name in originals.values():
                        self.assertTrue(storage.exists(name))
                self.assertTrue(replacement.ok)
                for field, name in originals.items():
                    self.assertFalse(storage.exists(name))
                    current = getattr(replacement, field)
                    self.assertTrue(storage.exists(current.name))
                    _, files = storage.listdir(str(Path(current.name).parent))
                    self.assertEqual(files, [Path(current.name).name])

                with (
                    self.assertRaisesRegex(RuntimeError, "outer rollback"),
                    transaction.atomic(),
                ):
                    TradeData.write(
                        symbol,
                        self.timestamp_from,
                        self.timestamp_to,
                        candles,
                        raw_trades=self.get_raw_validation_data("rolled-back"),
                    )
                    raise RuntimeError("outer rollback")
                self.assertTrue(TradeData.objects.filter(pk=replacement.pk).exists())
                self.assertFalse(replacement.get_data_frame(FileData.RAW).empty)
                clean_unlinked_trade_data_files(
                    symbol, self.timestamp_from, self.timestamp_to
                )

    def test_long_storage_paths_preserve_unique_replacement_files(self):
        naming = GoogleCloudStorage(file_overwrite=True)
        for length in (201, 255):
            with self.subTest(code_name_length=length):
                symbol = self.get_symbol(
                    exchange=Exchange.HYPERLIQUID,
                    api_symbol="BTC",
                    save_raw=True,
                    save_aggregated=length == 255,
                    significant_trade_filter=1 if length == 255 else 0,
                )
                symbol.code_name = "x" * length
                symbol.save(update_fields=["code_name"])
                storage = InMemoryStorage()
                with ExitStack() as patches:
                    patches.enter_context(
                        patch.object(
                            storage,
                            "get_available_name",
                            side_effect=naming.get_available_name,
                        )
                    )
                    for field in symbol.trade_data_fields:
                        patches.enter_context(
                            patch.object(
                                TradeData._meta.get_field(field), "storage", storage
                            )
                        )
                    original = TradeData.write(
                        symbol,
                        self.timestamp_from,
                        self.timestamp_to,
                        self.get_exchange_candles("10"),
                        raw_trades=self.get_raw_validation_data("original"),
                    )[0]
                    with self.captureOnCommitCallbacks(execute=True):
                        replacement = TradeData.write(
                            symbol,
                            self.timestamp_from,
                            self.timestamp_to,
                            self.get_exchange_candles("10"),
                            raw_trades=self.get_raw_validation_data("replacement"),
                        )[0]
                    self.assertTrue(replacement.ok)
                    for field in symbol.trade_data_fields:
                        old = getattr(original, field)
                        current = getattr(replacement, field)
                        self.assertNotEqual(current.name, old.name)
                        self.assertIn(replacement.file_token, current.name)
                        self.assertFalse(storage.exists(old.name))
                        self.assertFalse(replacement.get_data_frame(field).empty)

    def test_retry_aggregated_trade(self):
        symbol = self.get_symbol(save_aggregated=True)
        aggregated = self.get_aggregated(self.timestamp_from)
        for i in range(2):
            with self.captureOnCommitCallbacks(execute=True):
                TradeData.write(
                    symbol,
                    self.timestamp_from,
                    self.timestamp_to,
                    pd.DataFrame([]),
                    aggregated_trades=aggregated,
                )
        trade_data = TradeData.objects.all()
        self.assertEqual(trade_data.count(), 1)
        t = trade_data[0]
        _, filename = os.path.split(t.aggregated_data.name)
        self.assertRegex(
            filename,
            rf"^{self.timestamp_from:%H%M}-{int(Frequency.MINUTE)}m-[0-9a-f]{{32}}\.parquet$",
        )

        storage = t.aggregated_data.storage
        path = Path("test-trades") / Path("/".join(t.symbol.upload_path)) / "aggregated"
        p = str(path.resolve())

        directories, _ = storage.listdir(p)
        self.assertEqual(len(directories), 1)
        directory = directories[0]
        d = path / directory
        _, files = storage.listdir(d)
        self.assertEqual(len(files), 1)
        fname = files[0]
        self.assertEqual(filename, fname)

    def test_write_day_deletes_overlapping_hourly_and_minute_rows(self):
        symbol = self.get_symbol()
        day_from = get_min_time(self.timestamp_from, "1d")
        TradeData.objects.create(
            symbol=symbol,
            timestamp=day_from,
            frequency=Frequency.HOUR,
        )
        TradeData.objects.create(
            symbol=symbol,
            timestamp=day_from + pd.Timedelta("1min"),
            frequency=Frequency.MINUTE,
        )

        TradeData.write(
            symbol,
            day_from,
            day_from + pd.Timedelta("1d"),
            pd.DataFrame([]),
            raw_trades=self.get_raw(day_from),
        )

        rows = list(
            TradeData.objects.filter(symbol=symbol).order_by("timestamp", "frequency")
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].timestamp, day_from)
        self.assertEqual(rows[0].frequency, Frequency.DAY)

    def test_write_hour_deletes_overlapping_daily_and_minute_rows(self):
        symbol = self.get_symbol()
        day_from = get_min_time(self.timestamp_from, "1d")
        hour_from = day_from + pd.Timedelta("3h")
        TradeData.objects.create(
            symbol=symbol,
            timestamp=day_from,
            frequency=Frequency.DAY,
        )
        TradeData.objects.create(
            symbol=symbol,
            timestamp=hour_from + pd.Timedelta("1min"),
            frequency=Frequency.MINUTE,
        )

        TradeData.write(
            symbol,
            hour_from,
            hour_from + pd.Timedelta("1h"),
            pd.DataFrame([]),
            raw_trades=self.get_raw(hour_from),
        )

        rows = list(
            TradeData.objects.filter(symbol=symbol).order_by("timestamp", "frequency")
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].timestamp, hour_from)
        self.assertEqual(rows[0].frequency, Frequency.HOUR)

    def test_write_rejects_unaligned_timestamp_ranges(self):
        symbol = self.get_symbol()
        day_from = get_min_time(self.timestamp_from, "1d")
        cases = (
            (day_from + pd.Timedelta("30s"), pd.Timedelta("1d")),
            (day_from + pd.Timedelta("3h30s"), pd.Timedelta("1h")),
            (day_from + pd.Timedelta("3h30s"), pd.Timedelta("1min")),
        )

        for timestamp_from, delta in cases:
            with (
                self.subTest(timestamp_from=timestamp_from, delta=delta),
                self.assertRaises(ValueError),
            ):
                TradeData.write(
                    symbol,
                    timestamp_from,
                    timestamp_from + delta,
                    pd.DataFrame([]),
                    raw_trades=self.get_raw(timestamp_from),
                )
