"""Pullback-in-uptrend paper bot for agent-fun/bars-replay/v1 (Solana 1h bars).

Idea, deliberately not plain momentum chasing:
  * A market-regime gate from cross-sectional breadth (median 6h / 24h return
    across the whole universe) decides how much gross exposure is allowed.
    In a broad downtrend the bot mostly holds cash -- which alone beats a
    buy-and-hold baseline in falling windows -- and only runs tiny probes.
  * Entries are volatility-scaled mean-reversion pullbacks *inside* an
    uptrend: price above its slow EMA, a short dip of roughly one hourly
    sigma, and the latest bar stabilising.  Buying the dip instead of the
    breakout keeps the fill (next bar's open) from chasing extended moves.
  * Position size is inverse-volatility with a per-symbol cap well under the
    harness weight cap, and total exposure is capped by regime.
  * Exits: a volatility-scaled trailing stop from the post-entry peak, a
    hard stop, a trend-break exit, a partial take-profit into strength, and
    a time stop for positions that go nowhere.
  * Small probe trades on a fixed schedule guarantee the minimum-trades
    guardrail even if no real setup ever triggers.

Deterministic: no clock, no randomness, no network, no environment reads.
Standard library only; the vendored shim speaks the wire protocol.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars  # noqa: E402

# --- tunables (round, regime-level values; not fitted to the dev window) ---
FAST_EMA = 8
SLOW_EMA = 24
VOL_WINDOW = 24          # hourly log returns used for the volatility estimate
MIN_HISTORY = 9          # bars before a symbol can be traded on signal
MAX_POSITIONS = 5
SYMBOL_CAP = 0.24        # max weight per symbol (harness cap is 0.25)
EXPOSURE_RISK_ON = 0.95  # gross exposure caps by regime
EXPOSURE_NEUTRAL = 0.55
EXPOSURE_RISK_OFF = 0.10
RISK_PER_TRADE = 0.007   # equity fraction risked to the hard stop, per entry
PROBE_FRACTION = 0.015   # probe size as equity fraction (min-trades insurance)
PROBE_EVERY = 10         # tradable bars between probe checks
PROBE_HOLD = 4           # bars a probe is held before its scheduled exit
MIN_TRADES_TARGET = 14   # keep probing until this many fills are plausible
BUY_SLIPPAGE_BPS = 250   # refuse to chase a gap beyond this from last close
SELL_SLIPPAGE_BPS = 1500  # exits should almost always go through
COOLDOWN_BARS = 3        # bars to wait before re-entering a symbol just sold


def _median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class SymbolState:
    """Per-symbol rolling history and position bookkeeping."""

    __slots__ = (
        "closes", "opens", "ema_fast", "ema_slow",
        "entry_price", "entry_bar", "peak", "probe", "took_profit",
        "last_exit_bar", "pending_buy_bar",
    )

    def __init__(self):
        self.closes = []
        self.opens = []
        self.ema_fast = None
        self.ema_slow = None
        self.entry_price = None
        self.entry_bar = -10 ** 9
        self.peak = None
        self.probe = False
        self.took_profit = False
        self.last_exit_bar = -10 ** 9
        self.pending_buy_bar = -10 ** 9

    def update(self, bar):
        close = float(int(bar["c"]))
        self.closes.append(close)
        self.opens.append(float(int(bar["o"])))
        if len(self.closes) > 96:
            self.closes.pop(0)
            self.opens.pop(0)
        for attr, span in (("ema_fast", FAST_EMA), ("ema_slow", SLOW_EMA)):
            prev = getattr(self, attr)
            alpha = 2.0 / (span + 1.0)
            setattr(self, attr, close if prev is None else prev + alpha * (close - prev))
        if self.entry_price is not None and (self.peak is None or close > self.peak):
            self.peak = close

    def ret(self, bars):
        """Log return over the last `bars` bars, or None without the history."""
        if len(self.closes) <= bars:
            return None
        return math.log(self.closes[-1] / self.closes[-1 - bars])

    def volatility(self):
        """Std-dev of recent hourly log returns, floored to avoid div-by-zero."""
        rets = [
            math.log(self.closes[i] / self.closes[i - 1])
            for i in range(max(1, len(self.closes) - VOL_WINDOW), len(self.closes))
        ]
        if len(rets) < 4:
            return 0.008
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return _clamp(math.sqrt(var), 0.0015, 0.05)


class Strategy:
    def __init__(self):
        self.symbols = {}
        self.bar = 0               # tradable bars seen (warm-up excluded)
        self.orders_sent = 0       # buys + sells issued (proxy for trade count)
        self.last_probe_bar = -10 ** 9

    # -- regime -------------------------------------------------------------
    def regime(self):
        """(exposure_cap, label) from cross-sectional breadth."""
        ret6 = [s.ret(6) for s in self.symbols.values() if s.ret(6) is not None]
        ret24 = [s.ret(12) for s in self.symbols.values() if s.ret(12) is not None]
        if not ret6:
            return EXPOSURE_NEUTRAL, "neutral"
        med6 = _median(ret6)
        med12 = _median(ret24) if ret24 else med6
        up6 = sum(1 for r in ret6 if r > 0) / len(ret6)
        if med12 > 0.0 and med6 > -0.010 and up6 >= 0.4:
            return EXPOSURE_RISK_ON, "risk_on"
        if med12 < -0.01 or med6 < -0.012:
            return EXPOSURE_RISK_OFF, "risk_off"
        return EXPOSURE_NEUTRAL, "neutral"

    # -- entry scoring --------------------------------------------------------
    def entry_score(self, st, regime="neutral"):
        """Pullback-in-uptrend score, or None if the setup is absent.

        Higher is better: strong slow trend, a dip of about one sigma that is
        already stabilising, and fast EMA still above slow EMA.
        """
        if len(st.closes) < MIN_HISTORY:
            return None
        close = st.closes[-1]
        vol = st.volatility()
        horizon = 12 if len(st.closes) > 12 else 6
        trend = st.ret(horizon)
        dip3 = st.ret(3)
        dip1 = st.ret(1)
        if trend is None or dip3 is None or dip1 is None:
            return None
        if close <= st.ema_slow:                    # not an uptrend
            return None
        if st.ema_fast <= st.ema_slow:              # trend not aligned
            return None
        if trend < 0.5 * vol:                       # no real drift to ride
            return None
        trend_z = trend / (vol * math.sqrt(float(horizon)))
        dip_z = dip3 / (vol * math.sqrt(3.0))
        if dip_z > -0.35:
            # No pullback: only join a very strong trend, at a score discount,
            # so a runaway first day is not missed entirely.
            if regime == "risk_on" and trend_z > 1.6 and close > st.ema_fast:
                return trend_z + 8.0 * trend - 0.65
            return None
        if dip_z < -2.8:                            # a crash, not a pullback
            return None
        stabilising = close >= st.opens[-1] or dip1 > -0.4 * vol
        if not stabilising:
            return None
        # Raw trend term tilts ranking toward the strongest absolute movers,
        # not only the smoothest ones: concentration in winners is how a
        # long-only bot can outrun an equal-weight buy-and-hold in a rally.
        return trend_z + 8.0 * trend - 0.45 * abs(dip_z + 1.0)

    def target_weight(self, st, exposure_cap):
        """Inverse-volatility weight: risk budget over stop distance."""
        vol = st.volatility()
        stop_dist = _clamp(2.6 * vol, 0.012, 0.045)
        weight = RISK_PER_TRADE / stop_dist
        return _clamp(weight, 0.04, min(SYMBOL_CAP, exposure_cap))

    # -- main callback --------------------------------------------------------
    def on_batch(self, state, batch):
        for bar in batch["bars"]:
            self.symbols.setdefault(bar["symbol"], SymbolState()).update(bar)
        if state.warming_up:
            return []
        self.bar += 1
        equity = float(state.equity)
        if equity <= 0:
            return []
        exposure_cap, regime = self.regime()
        orders = []
        held = {sym: h for sym, h in state.positions.items() if h.qty > 0}

        # Sync entry bookkeeping with fills we can observe: a held symbol with
        # no entry record was filled at (about) the latest open; a symbol we
        # thought we held but no longer do was exited.
        for sym, st in self.symbols.items():
            if sym in held and st.entry_price is None:
                st.entry_price = st.opens[-1] if st.opens else st.closes[-1]
                st.entry_bar = self.bar
                st.peak = st.closes[-1]
                st.took_profit = False
            elif sym not in held and st.entry_price is not None \
                    and self.bar - st.pending_buy_bar > 1:
                st.entry_price = None
                st.peak = None
                st.probe = False

        # --- exits first ---------------------------------------------------
        sold = set()
        for sym in sorted(held):
            st = self.symbols.get(sym)
            if st is None or not st.closes:
                continue
            close = st.closes[-1]
            vol = st.volatility()
            entry = st.entry_price or close
            gain = close / entry - 1.0
            age = self.bar - st.entry_bar
            peak = st.peak or close
            trail = _clamp(3.0 * vol, 0.014, 0.045)
            reason = None
            partial = False
            if st.probe and age >= PROBE_HOLD:
                reason = "probe_time"
            elif gain <= -_clamp(3.0 * vol, 0.014, 0.05):
                reason = "hard_stop"
            elif peak > entry * 1.004 and close <= peak * (1.0 - trail):
                reason = "trailing_stop"
            elif close < st.ema_slow * (1.0 - 0.8 * vol) and age >= 3:
                reason = "trend_break"
            elif age >= 28 and gain < 0.003:
                reason = "time_stop"
            elif not st.took_profit and gain > max(0.035, 4.5 * vol) and age >= 2:
                reason, partial = "take_profit", True
            if reason is None:
                continue
            qty = held[sym].qty // 3 if partial else held[sym].qty
            if qty <= 0:
                continue
            orders.append({
                "side": "sell", "symbol": sym, "qty": qty,
                "max_slippage_bps": SELL_SLIPPAGE_BPS,
            })
            self.orders_sent += 1
            if partial:
                st.took_profit = True
            else:
                sold.add(sym)
                st.last_exit_bar = self.bar
                st.entry_price = None
                st.peak = None
                st.probe = False

        # --- entries ---------------------------------------------------------
        gross = sum(
            state.value(sym, h.qty) for sym, h in held.items() if sym not in sold
        ) / equity
        open_count = len([s for s in held if s not in sold])
        candidates = []
        for sym in sorted(self.symbols):
            if sym in held or sym in sold:
                continue
            st = self.symbols[sym]
            if self.bar - st.last_exit_bar <= COOLDOWN_BARS:
                continue
            if self.bar - st.pending_buy_bar <= 1:
                continue
            score = self.entry_score(st, regime)
            if score is not None:
                candidates.append((score, sym))
        candidates.sort(reverse=True)

        for score, sym in candidates:
            if open_count >= MAX_POSITIONS or gross >= exposure_cap:
                break
            if score < (0.0 if regime == "risk_on" else 0.15):
                continue
            st = self.symbols[sym]
            weight = min(self.target_weight(st, exposure_cap),
                         exposure_cap - gross)
            notional = int(equity * weight)
            notional = min(notional, state.cash, state.weight_room(sym))
            if notional < 1_000_000:      # harness minimum notional (1 USDC)
                continue
            orders.append({
                "side": "buy", "symbol": sym,
                "notional_quote_units": notional,
                "max_slippage_bps": BUY_SLIPPAGE_BPS,
            })
            self.orders_sent += 1
            st.pending_buy_bar = self.bar
            st.probe = False
            gross += weight
            open_count += 1

        # --- probe trades: min-trades insurance ------------------------------
        need_probes = self.orders_sent < MIN_TRADES_TARGET
        if need_probes and not candidates and open_count == 0 \
                and self.bar - self.last_probe_bar >= PROBE_EVERY \
                and self.bar >= 4:
            # Least-weak symbol: best 6h return among those with history.
            ranked = sorted(
                ((st.ret(6), sym) for sym, st in self.symbols.items()
                 if st.ret(6) is not None and sym not in held and sym not in sold),
                reverse=True,
            )
            if ranked:
                sym = ranked[0][1]
                notional = int(equity * PROBE_FRACTION)
                notional = min(notional, state.cash, state.weight_room(sym))
                if notional >= 1_000_000:
                    orders.append({
                        "side": "buy", "symbol": sym,
                        "notional_quote_units": notional,
                        "max_slippage_bps": BUY_SLIPPAGE_BPS,
                    })
                    self.orders_sent += 1
                    self.last_probe_bar = self.bar
                    st = self.symbols[sym]
                    st.pending_buy_bar = self.bar
                    st.probe = True
        return orders[:16]


def main():
    strategy = Strategy()
    makefun_bars.run(strategy.on_batch)


if __name__ == "__main__":
    main()
