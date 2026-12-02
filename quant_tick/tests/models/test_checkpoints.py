import gzip
import hashlib
import json

from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from django.test import SimpleTestCase, override_settings

from quant_tick.models import Checkpoint


@override_settings(
    STORAGES={"default": {"BACKEND": "django.core.files.storage.InMemoryStorage"}}
)
class CheckpointTest(SimpleTestCase):
    def test_storage_decompression_preserves_state_and_checksum_validation(self):
        state = {"positions": {"account": 25}, "before": "saved-boundary"}
        raw = json.dumps(state, separators=(",", ":")).encode()
        damaged = raw.replace(b"25", b"24")
        for compressed in (True, False):
            with self.subTest(compressed=compressed):
                name = f"checkpoints/{compressed}.json.gz"
                for payload, valid in ((raw, True), (damaged, False)):
                    default_storage.delete(name)
                    default_storage.save(
                        name,
                        ContentFile(gzip.compress(payload) if compressed else payload),
                    )
                    checkpoint = Checkpoint(
                        file_data=name,
                        json_data={"sha256": hashlib.sha256(raw).hexdigest()},
                    )
                    if valid:
                        self.assertEqual(checkpoint.read_state(), state)
                    else:
                        with self.assertRaisesRegex(ValueError, "checksum"):
                            checkpoint.read_state()
