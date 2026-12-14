"""
Market regime detection from real BTC futures data.
"""

from core import clock

import numpy as np

from config.constants import REF_SYMBOL as BTC_REF_SYMBOL
from data.market_data import MarketData
from meta.regime_classifier import RegimeClassifier


class MarketState:
    REF_SYMBOL = BTC_REF_SYMBOL

    def __init__(self):
        self.market = MarketData()
        self.regime_classifier = RegimeClassifier()
        self.current_state = {
            "timestamp": clock.now(),
            "regime": "sideways",
            "volatility": 0.5,
            "risk_on": True,
            "btc_change_24h": 0.0,
        }
        self._last_fallback_log: float = 0.0   # rate-limit log spam
        # Regime hysteresis: a new regime must persist CONFIRM_CYCLES cycles before it
        # takes effect, so single-cycle blips near a threshold don't flip the regime
        # (and churn mode selection). Light (2 cycles) so it can never get "stuck".
        self._confirmed_regime: str = "sideways"
        self._pending_regime: str | None = None
        self._pending_count: int = 0
        self._CONFIRM_CYCLES: int = 2

    def detect_regime(self, closes: np.ndarray) -> str:
        return self.regime_classifier.classify(closes)

    def calculate_volatility(self, closes: np.ndarray, atr: float) -> float:
        if len(closes) < 2 or closes[-1] <= 0:
            return 0.5
        atr_pct = atr / closes[-1]
        returns = np.diff(closes[-30:]) / closes[-30:-1]
        ret_vol = float(np.std(returns)) if len(returns) else 0.01
        combined = atr_pct * 0.6 + ret_vol * 0.4
        return round(float(np.clip(combined / 0.05, 0.05, 0.99)), 4)

    def _confirm_regime(self, raw: str) -> str:
        """Require a new regime to persist CONFIRM_CYCLES cycles before switching."""
        if raw == self._confirmed_regime:
            self._pending_regime, self._pending_count = None, 0
            return self._confirmed_regime
        if raw == self._pending_regime:
            self._pending_count += 1
        else:
            self._pending_regime, self._pending_count = raw, 1
        if self._pending_count >= self._CONFIRM_CYCLES:
            self._confirmed_regime = raw
            self._pending_regime, self._pending_count = None, 0
        return self._confirmed_regime

    def update(self, intel: dict | None = None) -> dict:
        try:
            df = self.market.get_ohlcv_df(self.REF_SYMBOL, timeframe="1h", limit=250)
            closes = df["close"].values
            atr = self.market.get_atr(self.REF_SYMBOL, timeframe="1h", period=14)

            change_24h = 0.0
            if len(closes) >= 24:
                change_24h = (closes[-1] - closes[-24]) / closes[-24]

            # Use market intel fusion when available — catches early regime shifts
            if intel:
                raw_regime = self.regime_classifier.classify_with_intel(closes, intel)
            else:
                raw_regime = self.detect_regime(closes)
            regime = self._confirm_regime(raw_regime)
            volatility = self.calculate_volatility(closes, atr)
            risk_on = self.regime_classifier.risk_on(regime, volatility)

            self.current_state = {
                "timestamp": clock.now(),
                "regime": regime,
                "volatility": volatility,
                "risk_on": risk_on,
                "btc_change_24h": round(float(change_24h), 4),
            }
        except Exception as e:
            now = clock.now()
            if now - self._last_fallback_log > 60:   # log at most once per minute
                print(f"[MarketState] fallback: {e}")
                self._last_fallback_log = now
            self.current_state["timestamp"] = now

        return self.current_state

    def get_market_state(self, intel: dict | None = None) -> dict:
        return self.update(intel=intel)
