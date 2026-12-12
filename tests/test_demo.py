"""Tests for the integrated service, client, and test workflow."""

import unittest
from unittest.mock import patch

from penguins_ml.demo import main


class DemoTests(unittest.TestCase):
    def test_runs_client_and_tests_between_start_and_stop(self) -> None:
        events: list[str] = []

        with (
            patch(
                "penguins_ml.demo.start_services",
                side_effect=lambda: events.append("start"),
            ),
            patch(
                "penguins_ml.demo.run_client",
                side_effect=lambda: events.append("client"),
            ),
            patch(
                "penguins_ml.demo.subprocess.run",
                side_effect=lambda *args, **kwargs: events.append("tests"),
            ),
            patch(
                "penguins_ml.demo.stop_services",
                side_effect=lambda: events.append("stop"),
            ),
        ):
            main()

        self.assertEqual(events, ["start", "client", "tests", "stop"])

    def test_stops_services_if_client_fails(self) -> None:
        with (
            patch("penguins_ml.demo.start_services"),
            patch(
                "penguins_ml.demo.run_client",
                side_effect=RuntimeError("client failed"),
            ),
            patch("penguins_ml.demo.stop_services") as stop_services,
        ):
            with self.assertRaisesRegex(RuntimeError, "client failed"):
                main()

        stop_services.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
