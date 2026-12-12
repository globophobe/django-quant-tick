from quant_tick.management.base import BaseCandleCommand
from quant_tick.storage import convert_candle_cache_to_daily


class Command(BaseCandleCommand):
    help = "Combine candle checkpoints into daily checkpoints for fully covered days."

    def handle(self, *args, **options) -> None:
        kwargs = super().handle(*args, **options)
        for k in kwargs:
            convert_candle_cache_to_daily(k["candle"])
