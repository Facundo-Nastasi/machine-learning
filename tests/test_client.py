"""Tests for the example prediction client."""

import unittest
from unittest.mock import Mock, patch

from penguins_ml.client import SERVICE_URLS, main


class ClientTests(unittest.TestCase):
    @patch("penguins_ml.client.requests.post")
    def test_sends_two_examples_to_each_model_service(
        self,
        post: Mock,
    ) -> None:
        def successful_response(url: str, **kwargs: object) -> Mock:
            model_name = next(
                name for name, service_url in SERVICE_URLS.items()
                if service_url == url
            )
            response = Mock()
            response.json.return_value = {
                "model": model_name,
                "species": "Adelie",
            }
            return response

        post.side_effect = successful_response

        main()

        self.assertEqual(post.call_count, len(SERVICE_URLS) * 2)
        for url in SERVICE_URLS.values():
            calls_for_service = [
                call for call in post.call_args_list if call.args[0] == url
            ]
            self.assertEqual(len(calls_for_service), 2)


if __name__ == "__main__":
    unittest.main()
