"""Regression checks: no networking or physics needed."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_local_hold import connect_mirror, publish_snapshot


class MirrorTransportTests(unittest.TestCase):
    def test_explicit_connect_required(self):
        transport = Mock(connected=False)
        transport.connect.side_effect = lambda: setattr(transport, "connected", True)
        self.assertIs(connect_mirror(SimpleNamespace(mqtt=transport)), transport)
        transport.connect.assert_called_once()

    def test_failed_connect_stops(self):
        with self.assertRaises(ConnectionError):
            connect_mirror(SimpleNamespace(mqtt=Mock(connected=False)))

    def test_disconnect_prevents_publish(self):
        transport = Mock(connected=False)
        with self.assertRaises(ConnectionError):
            publish_snapshot(transport, "twin", ({}, {}, {}, 1), "run")
        transport.publish.assert_not_called()

    def test_rejected_publish_is_failure(self):
        transport = Mock(connected=True, topic_prefix="")
        transport.publish.return_value = False
        with self.assertRaises(ConnectionError):
            publish_snapshot(transport, "twin", ({}, {}, {}, 1), "run")

    def test_publishes_simulated_measurement_not_target(self):
        transport = Mock(connected=True, topic_prefix="")
        transport.publish.return_value = True
        publish_snapshot(transport, "twin", ({"_2": 0.01}, {}, {}, 1), "run")
        topic, payload = transport.publish.call_args.args
        self.assertEqual(topic, "cyberwave/joint/twin/update")
        self.assertEqual(payload["source_type"], "sim")
        self.assertEqual(payload["positions"], {"_2": 0.01})
        self.assertNotIn("target_positions", payload)


if __name__ == "__main__":
    unittest.main()
