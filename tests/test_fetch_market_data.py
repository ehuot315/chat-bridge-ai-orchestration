import json
import unittest
from unittest.mock import MagicMock
from urllib.parse import urlsplit, parse_qs

from fetch_market_data import fetch_bars, write_private_panel


def response(data):
    r=MagicMock()
    r.__enter__.return_value.read.return_value=json.dumps(data).encode()
    return r


class FetchTests(unittest.TestCase):
    def test_read_only_fixed_feed_and_pagination(self):
        opener=MagicMock()
        opener.open.side_effect=[response({"bars":{"QQQ":[{"t":"2020-01-02T05:00:00Z","c":200}]},"next_page_token":"p2"}),
                                 response({"bars":{"SPY":[{"t":"2020-01-02T05:00:00Z","c":300}]},"next_page_token":None})]
        bars,pages=fetch_bars("test-id","test-secret",opener)
        self.assertEqual(pages,2)
        self.assertEqual(bars["QQQ"]["2020-01-02"],200)
        for call in opener.open.call_args_list:
            req=call.args[0]
            url=urlsplit(req.full_url)
            self.assertEqual(req.method,"GET")
            self.assertEqual(url.netloc,"data.alpaca.markets")
            self.assertEqual(url.path,"/v2/stocks/bars")
            self.assertEqual(parse_qs(url.query)["feed"],["iex"])
            self.assertNotIn("test-secret",req.full_url)
        self.assertEqual(parse_qs(urlsplit(opener.open.call_args_list[1].args[0].full_url).query)["page_token"],["p2"])

    def test_duplicate_bars_rejected(self):
        opener=MagicMock()
        opener.open.return_value=response({"bars":{"QQQ":[{"t":"2020-01-02T05:00:00Z","c":200},{"t":"2020-01-02T05:00:00Z","c":201}]}})
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            fetch_bars("test-id","test-secret",opener)

    def test_insufficient_data_rejected_without_write(self):
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            write_private_panel({"QQQ":{},"SPY":{}},1,"never-created.csv")
