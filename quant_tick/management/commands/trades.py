from django.core.management.base import CommandError, CommandParser

from quant_tick.constants import RETRY_INDETERMINATE
from quant_tick.exchanges.api import api
from quant_tick.management.base import BaseTradeDataWithRetryCommand
from quant_tick.services.trade_retries import PartialTradeRetry


class Command(BaseTradeDataWithRetryCommand):
    help = (
        "Fill gaps in stored trades. Retries must cover the entire stored hour "
        "or day. Fresh minute candles determine which trades need repair. "
        "Avoid overlap with other writers to the same data, including scheduled jobs."
    )
    retry_help = "Also retry partitions that failed validation (ok=False)."

    def add_arguments(self, parser: CommandParser) -> None:
        super().add_arguments(parser)
        parser.add_argument(
            "--retry-indeterminate",
            action="store_true",
            help=(
                "Also retry failed and unverified partitions (ok=False or ok=None). "
                "Takes precedence over --retry."
            ),
        )

    def handle(self, *args, **options) -> None:
        retry_indeterminate = options["retry_indeterminate"]
        kwargs = super().handle(*args, **options)
        for k in kwargs:
            if retry_indeterminate:
                k["retry"] = RETRY_INDETERMINATE
            try:
                api(**k, require_full_partitions=True)
            except PartialTradeRetry as exc:
                raise CommandError(str(exc)) from exc
