from unittest.mock import Mock

from src.notifications.telegram_notifier import TelegramNotifier


def test_send_message_requires_telegram_ok(monkeypatch):
    notifier = TelegramNotifier(bot_token="123:test", chat_id="42")
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"ok": True, "result": {"message_id": 7}}
    post = Mock(return_value=response)
    monkeypatch.setattr("src.notifications.telegram_notifier.requests.post", post)
    assert notifier.send_message("test")
    response.json.return_value = {"ok": False, "description": "rejected"}
    assert notifier.send_message("test") is False


def test_send_document_requires_confirmed_file_id(tmp_path, monkeypatch):
    notifier = TelegramNotifier(bot_token="123:test", chat_id="42")
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"ok": True, "result": {"document": {"file_id": "telegram-file-id"}}}
    post = Mock(return_value=response)
    monkeypatch.setattr("src.notifications.telegram_notifier.requests.post", post)
    assert notifier.send_document(str(pdf), "test report")
    response.json.return_value = {"ok": True, "result": {"document": {}}}
    assert notifier.send_document(str(pdf), "test report") is False
