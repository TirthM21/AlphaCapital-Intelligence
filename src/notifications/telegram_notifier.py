import logging
import os
import requests
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Optional

logger = logging.getLogger(__name__)

class TelegramNotifier:
    """Sends notifications to Telegram channel/bot."""
    
    def __init__(self, bot_token: Optional[str] = None, chat_id: Optional[str] = None):
        # Credentials must be supplied through environment variables or explicit
        # constructor arguments. Never commit bot tokens to source control.
        self.bot_token = bot_token or os.getenv('TELEGRAM_BOT_TOKEN')
        self.chat_id = chat_id or os.getenv('TELEGRAM_CHAT_ID')
        
    def send_message(self, message: str) -> bool:
        """Send a simple text message."""
        if not self.bot_token or not self.chat_id:
            logger.warning("Telegram credentials not configured. Skipping notification.")
            return False
            
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            'chat_id': self.chat_id,
            'text': message,
            'parse_mode': 'Markdown'
        }
        
        try:
            response = requests.post(url, json=payload, timeout=10)
            response.raise_for_status()
            result = response.json()
            if not result.get("ok"):
                logger.error("Telegram rejected message: %s", result.get("description", "unknown API error"))
                return False
            logger.info("Telegram notification sent successfully (message_id=%s).", result.get("result", {}).get("message_id"))
            return True
        except Exception as e:
            logger.error(f"Error sending Telegram notification: {e}")
            return False

    def send_document(self, file_path: str, caption: str) -> bool:
        """Send a generated report as a Telegram document."""
        if not self.bot_token or not self.chat_id:
            logger.warning("Telegram credentials not configured. Skipping document notification.")
            return False

        url = f"https://api.telegram.org/bot{self.bot_token}/sendDocument"
        try:
            with open(file_path, "rb") as report_file:
                response = requests.post(
                    url,
                    data={"chat_id": self.chat_id, "caption": caption},
                    files={"document": (os.path.basename(file_path), report_file, "application/pdf")},
                    timeout=120,
                )
            response.raise_for_status()
            result = response.json()
            document = result.get("result", {}).get("document", {})
            if not result.get("ok") or not document.get("file_id"):
                logger.error("Telegram did not confirm document upload: %s", result.get("description", "missing document file_id"))
                return False
            logger.info("Telegram PDF report sent successfully: %s (file_id confirmed)", os.path.basename(file_path))
            return True
        except Exception as exc:
            logger.error("Error sending Telegram PDF report: %s", exc)
            return False

    def send_signals(self, signals: list, title: str, pdf_path: Optional[str] = None) -> bool:
        """Send the complete PDF report; use a compact text alert only if no PDF exists."""
        generated = datetime.now(ZoneInfo('Asia/Kolkata')).strftime('%Y-%m-%d %H:%M IST')
        if pdf_path and os.path.isfile(pdf_path):
            caption = (
                f"🚀 {title} Signal Report\n"
                f"Generated: {generated}\n"
                f"Signal-bearing stocks: {len(signals)}\n"
                "Full universe results, diagnostics and available charts are attached."
            )
            return self.send_document(pdf_path, caption)

        if not signals:
            logger.info("No signal-bearing stocks and no PDF available; no Telegram alert sent.")
            return False

        logger.warning("PDF report unavailable; sending compact text fallback.")
        msg = f"🚀 *{title} Signal Alert*\nGenerated: {generated}\n\n"
        
        # Sort by score if present
        if 'score' in signals[0]:
            signals = sorted(signals, key=lambda x: x.get('score', 0), reverse=True)
        elif 'alpha_score' in signals[0]:
            signals = sorted(signals, key=lambda x: x.get('alpha_score', 0), reverse=True)

        for sig in signals[:15]: # Limit to top 15
            ticker = sig.get('ticker', 'Unknown')
            price = sig.get('price', sig.get('current_price', 'N/A'))
            
            msg += f"• *{ticker}* | Price: {price}\n"
            
            # Case 1: Advanced Regime Signals
            if 'strategy' in sig and 'stop' in sig:
                msg += f"  Type: {sig['strategy']} (Score: {sig.get('score', 0):.2f})\n"
                msg += f"  🎯 Target: {sig.get('target', 'N/A')} | 🛑 Stop: {sig.get('stop', 'N/A')}\n"
                msg += f"  📦 Qty: {sig.get('quantity', 'N/A')} (Risk: {sig.get('risk_pct', 'N/A')}%)\n"
            
            # Case 2: Extended Technical Signals
            elif 'signals' in sig:
                if 'combined_bias' in sig:
                    msg += (
                        f"  Final bias: {sig.get('combined_bias', 'neutral').upper()} "
                        f"({sig.get('bias_status', 'not available').replace('_', ' ')})\n"
                    )
                    msg += (
                        f"  Technical: {sig.get('directional_bias', 'neutral').upper()} | "
                        f"Forecast: {sig.get('forecast_bias', 'neutral').upper()} "
                        f"(heuristic strength {sig.get('forecast_strength', 0)}/100)\n"
                    )
                msg += f"  Signals: {', '.join(sig['signals'][:4])}\n"
                if sig.get('target') is not None and sig.get('stop') is not None:
                    msg += f"  Target: {sig['target']:.2f} | Stop: {sig['stop']:.2f} (volatility-scaled scenario)\n"
                if 'rsi' in sig and sig['rsi'] is not None:
                    msg += f"  RSI: {sig['rsi']:.1f}\n"

            msg += "\n"
            
        if len(signals) > 15:
            msg += f"\n... and {len(signals) - 15} more stocks found."
            
        return self.send_message(msg)
