from django.core.management.base import CommandParser

from quant_tick.constants import RETRY_INDETERMINATE
from quant_tick.exchanges.api import api
from quant_tick.management.base import BaseTradeDataWithRetryCommand


class Command(BaseTradeDataWithRetryCommand):
    help = (
        "Fill gaps in stored trades. Request the full hour or day to revalidate "
        "stored trades against fresh minute candles before retrying downloads. "
        "A partial write can replace the whole partition."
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
            api(**k)
