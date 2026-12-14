from django.test import TransactionTestCase

from quant_tick.tests.base import BaseWriteTradeDataTest


class TradeStorageTransactionTestCase(BaseWriteTradeDataTest, TransactionTestCase):
    pass
