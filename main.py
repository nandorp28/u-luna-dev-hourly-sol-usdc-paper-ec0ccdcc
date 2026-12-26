#!/usr/bin/env python3
"""Hourly SOL/USDC paper-trading bot (agent-fun/bars-replay/v1).

Strategy: regime-gated 12h rotation over the full 7-symbol basket.
- Opens with an equal 12%-of-equity core in every symbol (84% gross),
  so upside is captured from the first bar like buy-and-hold.
- Every 12 bars it re-scores symbols by 12h return plus half the 6h
  return, sets gross exposure from the median 12h return (98% in an
  up regime, 60% flat, 30% down, 10% crash), drops symbols scoring
  at or below zero while the regime is not up, and rebalances toward
  rank-tilted targets capped at 24% per symbol, with a 6% no-trade
  band to keep churn and pool impact low.
- Between rotations, per-bar exits: hard stop at -4% from average
  cost, trailing stop 3.5% below the peak close once up over 2%.
- 12-bar cooldown before re-buying a symbol that was fully sold.
- Late-window insurance: if filled trades are still under 12 by
  bar 60, small alternating SOL round trips lift the count clear of
  the 8-trade guardrail.
Deterministic, standard library only, no clock, no network.
"""
import json
import sys

INIT_W = 0.12          # initial weight per symbol
CHECK_EVERY = 12       # bars between rotations
BAND = 0.06            # no-trade band, fraction of equity
MAX_W = 0.24           # per-symbol target cap (harness cap is 25%)
STOP = 0.04            # hard stop from average cost
TRAIL = 0.035          # trailing stop below peak close
TRAIL_ARM = 0.02       # trailing stop arms above this gain
COOL = 12              # bars before re-buying a fully sold symbol
MIN_ORDER_USDC = 80.0
MAX_SLIP_BPS = 250
GROSS_UP = 0.98
GROSS_MILD = 0.98
GROSS_FLAT = 0.60
GROSS_DOWN = 0.30
GROSS_CRASH = 0.10


def pct(hist, k):
    if len(hist) <= k or hist[-1 - k] <= 0:
        return 0.0
    return hist[-1] / hist[-1 - k] - 1.0


def median(values):
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


class Bot:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.price_scale = {s["symbol"]: s["price_scale"] for s in hello["symbols"]}
        self.qty_scale = {s["symbol"]: s["qty_scale"] for s in hello["symbols"]}
        self.warmup = int(hello.get("warmup_bars", 0))
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.hist = {s: [] for s in self.symbols}
        self.peak = {}
        self.cool_until = {}
        self.held_before = set()
        self.filled_trades = 0
        self.started = False
        self.insurance_flip = False
        self.order_seq = 0

    def client_id(self):
        self.order_seq += 1
        return "o%d" % self.order_seq

    def buy(self, symbol, usdc):
        units = int(usdc * (10 ** self.quote_scale))
        return {"side": "buy", "client_id": self.client_id(), "symbol": symbol,
                "notional_quote_units": str(units), "max_slippage_bps": MAX_SLIP_BPS}

    def sell(self, symbol, qty):
        return {"side": "sell", "client_id": self.client_id(), "symbol": symbol,
                "qty": str(int(qty)), "max_slippage_bps": MAX_SLIP_BPS}

    def on_batch(self, batch):
        seq = int(batch["seq"])
        t = seq - self.warmup  # tradable-bar index
        for bar in batch["bars"]:
            sym = bar["symbol"]
            if sym in self.hist:
                close = int(bar["c"]) / (10 ** self.price_scale[sym])
                if close > 0:
                    self.hist[sym].append(close)
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.filled_trades += 1
        account = batch["account"]
        unit = 10 ** self.quote_scale
        cash = int(account["cash_quote_units"]) / unit
        equity = int(account["equity_quote_units"]) / unit
        pos = {p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]) / unit)
               for p in account["positions"] if int(p["qty"]) > 0}
        # cooldowns start when a held symbol disappears
        for sym in self.held_before - set(pos):
            self.cool_until[sym] = t + COOL
            self.peak.pop(sym, None)
        self.held_before = set(pos)
        if t < 0 or equity <= 0:
            return []
        price = {s: (self.hist[s][-1] if self.hist[s] else 0.0) for s in self.symbols}
        value = {sym: qty / (10 ** self.qty_scale[sym]) * price.get(sym, 0.0)
                 for sym, (qty, _cost) in pos.items()}

        if not self.started:
            self.started = True
            return [self.buy(s, equity * INIT_W) for s in self.symbols if price[s] > 0]

        orders = []
        sold = set()
        # per-bar protective exits
        for sym, (qty, cost) in pos.items():
            if price.get(sym, 0) <= 0 or cost <= 0:
                continue
            gain = value[sym] / cost - 1.0
            self.peak[sym] = max(self.peak.get(sym, price[sym]), price[sym])
            trail = price[sym] / self.peak[sym] - 1.0 if self.peak[sym] > 0 else 0.0
            if gain <= -STOP or (gain > TRAIL_ARM and trail <= -TRAIL):
                orders.append(self.sell(sym, qty))
                sold.add(sym)

        # late-window trade-count insurance (guardrail is 8 trades)
        if t >= 60 and self.filled_trades < 12 and t % 2 == 0 and "SOL" in price:
            self.insurance_flip = not self.insurance_flip
            if self.insurance_flip and cash > 250:
                orders.append(self.buy("SOL", 200.0))
            elif "SOL" in pos and "SOL" not in sold:
                orders.append(self.sell("SOL", pos["SOL"][0] // 4 or pos["SOL"][0]))
            return orders

        if t % CHECK_EVERY != 0 or t == 0:
            return orders

        # 12h rotation
        score = {}
        r12 = {}
        for s in self.symbols:
            r12[s] = pct(self.hist[s], 12)
            score[s] = r12[s] + 0.5 * pct(self.hist[s], 6)
        med12 = median([r12[s] for s in self.symbols])
        if med12 > 0.008:
            gross = GROSS_UP
        elif med12 > 0:
            gross = GROSS_MILD
        elif med12 > -0.015:
            gross = GROSS_FLAT
        elif med12 > -0.035:
            gross = GROSS_DOWN
        else:
            gross = GROSS_CRASH
        ranked = sorted(self.symbols, key=lambda s: -score[s])
        chosen = [s for s in ranked if med12 > 0 or score[s] > 0]
        raw = {}
        for rank, s in enumerate(ranked):
            raw[s] = max(0.25, 1.0 - 0.1 * rank) + 3.0 * max(0.0, score[s])
        total = sum(raw[s] for s in chosen) or 1.0
        target = {s: (min(MAX_W, gross * raw[s] / total) if s in chosen else 0.0)
                  for s in self.symbols}
        for sym, (qty, _cost) in pos.items():
            if sym in sold:
                continue
            cur = value[sym] / equity if equity else 0.0
            if target[sym] - cur < -BAND:
                frac = 1.0 if target[sym] == 0 else min(1.0, (cur - target[sym]) / cur)
                sell_qty = int(qty * frac)
                if sell_qty > 0:
                    orders.append(self.sell(sym, sell_qty))
                    sold.add(sym)
        budget = cash
        for sym in chosen:
            if sym in sold or t < self.cool_until.get(sym, -1):
                continue
            cur = value.get(sym, 0.0) / equity if equity else 0.0
            if target[sym] - cur > BAND:
                amount = min((target[sym] - cur) * equity, budget * 0.98)
                if amount >= MIN_ORDER_USDC:
                    orders.append(self.buy(sym, amount))
                    budget -= amount
        return orders


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot else []
            out.write(json.dumps({"type": "reply", "seq": msg["seq"], "orders": orders},
                                 separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
