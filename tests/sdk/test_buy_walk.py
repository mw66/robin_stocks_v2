"""Tests for buy_walk: slot sizing, holdings checks, force, tick walking and order safety."""

from __future__ import annotations

import datetime as dt
import logging
from decimal import Decimal
from unittest.mock import patch

import pytest

from robin_stocks.robinhood import walk as sw

CONTRACT = {
    "symbol": "IBM",
    "kind": "CALL",
    "strike": "150.0000",
    "expiration": "2027-03-19",
    "option_id": "opt-call",
    "url": "https://api.robinhood.com/options/instruments/opt-call/",
}
INSTRUMENT = {
    "url": CONTRACT["url"],
    "type": "call",
    "trade_value_multiplier": "100.0000",
    "min_ticks": {"below_tick": "0.05", "above_tick": "0.10", "cutoff_price": "3.00"},
}


@pytest.fixture(autouse=True)
def _logged_in():
    with patch("robin_stocks.robinhood.helper.LOGGED_IN", True):
        yield


class Broker:
    """A fake Robinhood with an individual and a Roth IRA account, scripted quotes and order states."""

    def __init__(self, quotes, equity=None, states=None, contract=CONTRACT):
        self.quotes = list(quotes)  # (bid, ask) per quote request; last one repeats
        self.states = list(states or [])  # (state, filled) per order info call; last one repeats
        self.equity = equity or {"IND1": "50000.00", "IRA1": "30000.00"}
        self.contract = contract
        self.option_positions = {"IND1": [], "IRA1": []}
        self.option_orders = {"IND1": [], "IRA1": []}
        self.stock_positions = {"IND1": [], "IRA1": []}
        self.stock_orders = {"IND1": [], "IRA1": []}
        self.instruments = {"opt-call": INSTRUMENT}
        self.placed = []
        self.cancelled = []
        self.since = []  # start_date passed to each open-order lookup

    def open_option_orders(self, account_number, start_date):
        self.since.append(("option", account_number, start_date))
        return self.option_orders[account_number]

    def open_stock_orders(self, account_number, start_date):
        self.since.append(("stock", account_number, start_date))
        return self.stock_orders[account_number]

    def accounts(self, **_):
        return [
            {"account_number": "IND1", "brokerage_account_type": "individual"},
            {"account_number": "IRA1", "brokerage_account_type": "ira_roth"},
        ]

    def choose(self, symbol, kind):
        return (self.contract, "") if self.contract else (None, "no IBM expirations between 63 and 126 days away")

    def _next_quote(self):
        return self.quotes.pop(0) if len(self.quotes) > 1 else self.quotes[0]

    def option_quote(self, *_args, **_kwargs):
        bid, ask = self._next_quote()
        return [{"bid_price": bid, "ask_price": ask}]

    def stock_quote(self, symbol):
        bid, ask = self._next_quote()
        return [{"bid_price": bid, "ask_price": ask}]

    def portfolio(self, account_number):
        return {"equity": self.equity[account_number]}

    def place_option(self, effect, direction, price, quantity, option_id, account_number=None, timeInForce=None):
        assert (effect, direction, timeInForce, option_id) == ("open", "debit", "gfd", "opt-call")
        self.placed.append((account_number, price, quantity))
        return {"id": f"ord{len(self.placed)}"}

    def place_stock(self, symbol, quantity, price, account_number=None, timeInForce=None):
        assert timeInForce == "gfd"
        self.placed.append((account_number, price, quantity))
        return {"id": f"ord{len(self.placed)}"}

    def _state(self):
        return self.states.pop(0) if len(self.states) > 1 else (self.states[0] if self.states else ("confirmed", "0"))

    def option_info(self, order_id):
        state, filled = self._state()
        return {"id": order_id, "state": state, "processed_quantity": filled}

    def stock_info(self, order_id):
        state, filled = self._state()
        return {"id": order_id, "state": state, "cumulative_quantity": filled}

    def cancel(self, order_id):
        self.cancelled.append(order_id)
        return {}


@pytest.fixture
def run():
    def _run(broker, kind="CALL", now=dt.time(10, 0), **kwargs):
        patches = [
            patch.object(sw, "load_account_profile", side_effect=broker.accounts),
            patch.object(sw, "load_portfolio_profile", side_effect=broker.portfolio),
            patch.object(sw, "choose_contract", side_effect=broker.choose),
            patch.object(sw, "get_option_instrument_data_by_id", side_effect=lambda i: broker.instruments.get(i)),
            patch.object(sw, "request_get", side_effect=broker.option_quote),
            patch.object(sw, "get_quotes", side_effect=broker.stock_quote),
            patch.object(
                sw, "get_open_option_positions", side_effect=lambda account_number: broker.option_positions[account_number]
            ),
            patch.object(sw, "get_all_open_option_orders", side_effect=broker.open_option_orders),
            patch.object(
                sw, "get_open_stock_positions", side_effect=lambda account_number: broker.stock_positions[account_number]
            ),
            patch.object(sw, "get_all_open_stock_orders", side_effect=broker.open_stock_orders),
            patch.object(sw, "get_symbol_by_url", side_effect=lambda url: url.rsplit("/", 2)[-2]),
            patch.object(sw, "order_buy_option_limit_by_id", side_effect=broker.place_option),
            patch.object(sw, "order_buy_limit", side_effect=broker.place_stock),
            patch.object(sw, "get_option_order_info", side_effect=broker.option_info),
            patch.object(sw, "get_stock_order_info", side_effect=broker.stock_info),
            patch.object(sw, "cancel_option_order", side_effect=broker.cancel),
            patch.object(sw, "cancel_stock_order", side_effect=broker.cancel),
            patch.object(sw.time, "sleep"),
            patch.object(sw, "_now_et", side_effect=now) if callable(now) else patch.object(sw, "_now_et", return_value=now),
        ]
        for p in patches:
            p.start()
        try:
            return sw.buy_walk("IBM", kind, **kwargs)
        finally:
            for p in patches:
                p.stop()

    return _run


# --------------------------------------------------------------------------- prices


def test_step_up_uses_the_tick_of_each_price_band():
    ticks = (Decimal("0.05"), Decimal("0.10"), Decimal("3.00"))
    assert sw._step_up(Decimal("2.90"), ticks) == Decimal("2.95")
    assert sw._step_up(Decimal("2.95"), ticks) == Decimal("3.00")
    assert sw._step_up(Decimal("3.00"), ticks) == Decimal("3.10")
    assert sw._step_up(Decimal("0.9999"), sw._STOCK_TICKS) == Decimal("1.0000")
    assert sw._step_up(Decimal("1.00"), sw._STOCK_TICKS) == Decimal("1.01")


# --------------------------------------------------------------------------- planning


def test_slot_is_one_per_cent_of_each_account_rounded_down(run):
    # IND: 1% of 50,000 = 500 -> 500 / (2.40 * 100) = 2.08 -> 2 contracts
    # IRA: 1% of 30,000 = 300 -> 300 / 240 = 1.25 -> 1 contract
    broker = Broker(quotes=[("2.20", "2.40")])
    rows = run(broker, preview=True)
    assert [(r["account_number"], r["slot"], r["quantity"]) for r in rows] == [
        ("IND1", Decimal("500.00"), 2),
        ("IRA1", Decimal("300.00"), 1),
    ]
    assert rows[0]["price"] == Decimal("2.20") and rows[0]["ceiling"] == Decimal("2.40")
    assert (rows[0]["strike"], rows[0]["expiration"], rows[0]["option_id"]) == ("150.0000", "2027-03-19", "opt-call")
    assert all(r["status"] == "preview" for r in rows)
    assert broker.placed == []


def test_slot_pct_changes_the_size(run):
    rows = run(Broker(quotes=[("2.20", "2.40")]), preview=True, slot_pct=2.0)
    assert [r["quantity"] for r in rows] == [4, 2]


def test_slot_too_small_buys_nothing(run):
    broker = Broker(quotes=[("2.20", "2.40")], equity={"IND1": "20000", "IRA1": "23999"})
    rows = run(broker)
    assert all(r["status"].startswith("skipped: slot") for r in rows)
    assert broker.placed == []


def test_existing_position_buys_nothing_in_that_account(run):
    broker = Broker(quotes=[("2.20", "2.40")], states=[("filled", "2")])
    broker.option_positions["IND1"] = [{"chain_symbol": "IBM", "type": "long", "option_id": "opt-call"}]
    rows = run(broker)
    assert rows[0]["status"] == "skipped: already holds a IBM CALL position"
    assert [p[0] for p in broker.placed] == ["IRA1"]


def test_a_put_position_does_not_block_a_call_buy(run):
    broker = Broker(quotes=[("2.20", "2.40")])
    broker.instruments["opt-put"] = {"type": "put"}
    broker.option_positions["IND1"] = [{"chain_symbol": "IBM", "type": "long", "option_id": "opt-put"}]
    rows = run(broker, preview=True)
    assert rows[0]["status"] == "preview"


def test_open_buy_order_counts_as_holding(run):
    broker = Broker(quotes=[("2.20", "2.40")])
    broker.option_orders["IRA1"] = [
        {"chain_symbol": "IBM", "legs": [{"side": "buy", "position_effect": "open", "option": CONTRACT["url"]}]}
    ]
    rows = run(broker, preview=True)
    assert rows[1]["status"] == "skipped: already has an open buy order for a IBM CALL"


def test_open_orders_are_read_from_yesterday_in_new_york(run):
    broker = Broker(quotes=[("2.20", "2.40")])
    with patch.object(sw, "_today_et", return_value=dt.date(2026, 12, 16)):
        run(broker, preview=True)
    assert broker.since == [("option", "IND1", "2026-12-15"), ("option", "IRA1", "2026-12-15")]


def test_stock_open_orders_are_read_from_yesterday_too(run):
    broker = Broker(quotes=[("150.00", "150.10")], contract=None)
    with patch.object(sw, "_today_et", return_value=dt.date(2027, 1, 1)):
        run(broker, kind="STOCK", preview=True)
    assert broker.since == [("stock", "IND1", "2026-12-31"), ("stock", "IRA1", "2026-12-31")]


def test_force_buys_one_even_when_held_and_slot_is_short(run):
    broker = Broker(quotes=[("2.20", "2.40")], equity={"IND1": "100", "IRA1": "100"}, states=[("filled", "1")])
    broker.option_positions["IND1"] = [{"chain_symbol": "IBM", "type": "long", "option_id": "opt-call"}]
    rows = run(broker, force=True)
    assert [(p[0], p[2]) for p in broker.placed] == [("IND1", 1), ("IRA1", 1)]
    assert all(r["status"] == "filled" for r in rows)


def test_no_contract_buys_nothing(run):
    broker = Broker(quotes=[("2.20", "2.40")], contract=None)
    rows = run(broker)
    assert all(r["status"].startswith("skipped: no IBM expirations") for r in rows)
    assert broker.placed == []


def test_sandbox_is_ignored(run):
    assert run(Broker(quotes=[("2.20", "2.40")]), preview=True, sandbox=True) == run(
        Broker(quotes=[("2.20", "2.40")]), preview=True
    )


def test_bad_kind():
    with pytest.raises(ValueError):
        sw.buy_walk("IBM", "STRADDLE")


# --------------------------------------------------------------------------- walking


def test_walk_rises_one_tick_at_a_time_and_stops_at_the_ask(run):
    broker = Broker(
        quotes=[("2.20", "2.40")],
        equity={"IND1": "30000", "IRA1": "0"},
        states=[("confirmed", "0"), ("cancelled", "0")] * 4 + [("filled", "1")],
    )
    rows = run(broker, accounts=("ind",))
    assert [p[1] for p in broker.placed] == [2.20, 2.25, 2.30, 2.35, 2.40]
    assert rows[0]["status"] == "filled"


def test_ceiling_follows_a_falling_ask(run):
    broker = Broker(
        quotes=[("2.20", "2.40"), ("2.20", "2.25")],
        equity={"IND1": "30000", "IRA1": "0"},
        states=[("confirmed", "0"), ("cancelled", "0"), ("confirmed", "0"), ("filled", "1")],
    )
    run(broker, accounts=("ind",))
    assert [p[1] for p in broker.placed] == [2.20, 2.25]


def test_partial_fill_replaces_only_the_rest(run):
    broker = Broker(
        quotes=[("2.20", "2.40")],
        states=[("confirmed", "1"), ("cancelled", "1"), ("filled", "1")],
    )
    run(broker, accounts=("ind",))
    assert [(p[1], p[2]) for p in broker.placed] == [(2.20, 2), (2.25, 1)]


def test_nothing_placed_after_end(run):
    broker = Broker(quotes=[("2.20", "2.40")])
    rows = run(broker, now=dt.time(16, 5))
    assert all(r["status"].startswith("not placed") for r in rows)
    assert broker.placed == []


def test_no_reply_is_never_resent(run):
    broker = Broker(quotes=[("2.20", "2.40")])
    broker.place_option = lambda *a, **k: None
    rows = run(broker, accounts=("ind",))
    assert rows[0]["status"].startswith("unknown")
    assert rows[0]["order_id"] is None


# --------------------------------------------------------------------------- shares


def test_stock_buys_whole_shares_with_the_slot(run):
    # IND: 500 / 150.10 -> 3 shares; IRA: 300 / 150.10 -> 1 share
    broker = Broker(quotes=[("150.00", "150.10")], states=[("filled", "3")])
    rows = run(broker, kind="stock")
    assert [(p[0], p[1], p[2]) for p in broker.placed] == [("IND1", 150.00, 3), ("IRA1", 150.00, 1)]
    assert rows[0]["kind"] == "STOCK" and rows[0]["option_id"] is None


def test_stock_already_held_buys_nothing(run):
    broker = Broker(quotes=[("150.00", "150.10")])
    broker.stock_positions["IND1"] = [{"instrument": "https://api.robinhood.com/instruments/IBM/", "quantity": "10"}]
    rows = run(broker, kind="STOCK", preview=True)
    assert rows[0]["status"] == "skipped: already holds 10 IBM shares"
    assert rows[1]["status"] == "preview"


def test_stock_walk_steps_a_cent(run):
    broker = Broker(
        quotes=[("150.00", "150.02")],
        equity={"IND1": "30000", "IRA1": "0"},
        states=[("confirmed", "0"), ("cancelled", "0")] * 2 + [("filled", "1")],
    )
    run(broker, kind="STOCK", accounts=("ind",))
    assert [p[1] for p in broker.placed] == [150.00, 150.01, 150.02]


# --------------------------------------------------------------------------- logging


def test_every_buy_order_is_logged_at_info(run, caplog):
    broker = Broker(
        quotes=[("2.20", "2.40")],
        equity={"IND1": "30000", "IRA1": "0"},
        states=[("confirmed", "0"), ("cancelled", "0"), ("filled", "1")],
    )
    with caplog.at_level(logging.INFO, logger="robin_stocks.robinhood.walk"):
        run(broker, accounts=("ind",))
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.INFO] == [
        "ind ...IND1 IBM 150 CALL 2027-03-19: buy 1 @ 2.20 limit gfd: placed, order ord1",
        "ind ...IND1 IBM 150 CALL 2027-03-19: buy 1 @ 2.25 limit gfd: placed, order ord2",
    ]


def test_share_orders_are_logged(run, caplog):
    broker = Broker(quotes=[("150.00", "150.10")], equity={"IND1": "30000", "IRA1": "0"}, states=[("filled", "2")])
    with caplog.at_level(logging.INFO, logger="robin_stocks.robinhood.walk"):
        run(broker, kind="STOCK", accounts=("ind",))
    assert [r.getMessage() for r in caplog.records] == ["ind ...IND1 IBM shares: buy 1 @ 150.00 limit gfd: placed, order ord1"]


def test_a_rejected_buy_is_logged_as_a_warning(run, caplog):
    broker = Broker(quotes=[("2.20", "2.40")], equity={"IND1": "30000", "IRA1": "0"})
    broker.place_option = lambda *a, **k: {"detail": "Not enough buying power."}
    with caplog.at_level(logging.INFO, logger="robin_stocks.robinhood.walk"):
        rows = run(broker, accounts=("ind",))
    assert rows[0]["status"] == "rejected: Not enough buying power."
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.WARNING, "ind ...IND1 IBM 150 CALL 2027-03-19: buy 1 @ 2.20 limit gfd: rejected: Not enough buying power.")
    ]
