from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock
import tempfile
from app.services.neural import parse, adapter_file
from app.data_models.targets import validate_target


class PlanTests(TestCase):
    def test_strict_decoder(self):
        for invalid in [
            "{}",
            "null",
            '"pull"',
            '["a",3]',
            'text ["pull"]',
            "[]",
            '[""]',
        ]:
            self.assertIsNone(parse(invalid))
        self.assertEqual(
            parse('["post","ui","12","Ready."]'),
            {"operation": "post", "arguments": ["ui", "12", "Ready."]},
        )

    def test_feedback_is_scoped(self):
        t = parse('["post","ui","12","Ready."]')
        validate_target("github_action", t)
        for intent, target in [
            ("jira_context", t),
            ("github_action", dict(t, token="test")),
            ("github_action", dict(t, arguments=["ui"])),
        ]:
            with self.assertRaises(ValueError):
                validate_target(intent, target)

    def test_invalid_cached_weights_never_load(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "meeting"
            folder.mkdir()
            digest = (
                (Path(__file__).parents[1] / "app/services/meeting.sha256")
                .read_text()
                .strip()
            )
            (folder / (digest + ".safetensors")).write_bytes(b"partial")
            client = Mock()
            with self.assertRaises(ValueError):
                adapter_file(root, client, "test", "test")
            client.assert_not_called()
