from contextlib import contextmanager
from unittest.mock import patch

from django.db import OperationalError, connection
from django.test import TransactionTestCase

SOLANA_RPC = {
    "QUICKNODE_SOLANA_URL": "https://solana.quiknode.pro/",
    "QUICKNODE_SOLANA_TOKEN": "solana-test-token",
}
HYPERCORE_RPC = {
    "QUICKNODE_HYPERCORE_URL": "https://hype.quiknode.pro",
    "QUICKNODE_HYPERCORE_TOKEN": "hypercore-test-token",
}


class FileTransactionTestCase(TransactionTestCase):
    @contextmanager
    def lost_commit_reply(self):
        """Commit the real transaction, then lose its acknowledgement."""
        commit = connection.commit

        def lose_reply():
            commit()
            raise OperationalError("lost commit reply")

        with (
            patch.object(connection, "commit", lose_reply),
            self.assertRaisesRegex(OperationalError, "lost commit reply"),
        ):
            yield
