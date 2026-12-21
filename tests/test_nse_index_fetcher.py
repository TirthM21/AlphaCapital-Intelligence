from src.data.nse_fetcher import NSEFetcher


class FakeResponse:
    def __init__(self, payload=None):
        self.payload = payload or {}

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self):
        self.headers = {}

    def get(self, url, **kwargs):
        if url == "https://www.nseindia.com":
            return FakeResponse()
        assert url == NSEFetcher.INDEX_API
        assert kwargs["params"]["index"] == "NIFTY 50"
        return FakeResponse(
            {
                "data": [
                    {"symbol": "NIFTY 50"},
                    {"symbol": "RELIANCE"},
                    {"symbol": "TCS"},
                    {"symbol": "RELIANCE"},
                ]
            }
        )

    def close(self):
        pass


def test_index_fetcher_uses_current_nse_api(monkeypatch, tmp_path):
    monkeypatch.setattr("src.data.nse_fetcher.requests.Session", FakeSession)
    fetcher = NSEFetcher(download_folder=str(tmp_path))

    symbols = fetcher.get_index_stocks("NIFTY 50")

    assert symbols == ["RELIANCE", "TCS"]
