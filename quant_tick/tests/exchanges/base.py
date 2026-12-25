from contextlib import contextmanager
from unittest.mock import patch

from django.db import OperationalError, connection
from django.test import TransactionTestCase


class CheckpointTransactionTestCase(TransactionTestCase):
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
