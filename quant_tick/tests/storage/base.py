from django.test import TransactionTestCase, override_settings

from quant_tick.tests.base import BaseRandomTradeTest, BaseSymbolTest


@override_settings(
    STORAGES={"default": {"BACKEND": "django.core.files.storage.InMemoryStorage"}}
)
class TradeStorageTransactionTestCase(
    BaseRandomTradeTest, BaseSymbolTest, TransactionTestCase
):
    pass
