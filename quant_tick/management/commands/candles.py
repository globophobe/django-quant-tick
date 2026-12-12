from quant_tick.management.base import BaseCandleCommand


class Command(BaseCandleCommand):
    help = (
        "Resume candle aggregation from stored trades and checkpoints. "
        "Use whole-minute boundaries for --time-from and --time-to."
    )
    retry_help = (
        "Rebuild from stored trades without fetching exchange data. "
        "Fixed-window retries expand to cover whole candles."
    )

    def handle(self, *args, **options) -> None:
        for k in super().handle(*args, **options):
            k["candle"].candles(k["timestamp_from"], k["timestamp_to"], k["retry"])
