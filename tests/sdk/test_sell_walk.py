"""Tests for sell_walk: account selection, cost/bid floors, tick walking and order safety."""

from __future__ import annotations

import datetime as dt
import io
import logging
from decimal import Decimal
from unittest.mock import patch

import pytest

from robin_stocks.robinhood import walk as sw

TICKS = (Decimal("0.05"), Decimal("0.10"), Decimal("3.00"))
INSTRUMENT = {
    "url": "https://api.robinhood.com/options/instruments/opt-call/",
    "type": "call",
    "strike_price": "150.0000",
    "expiration_date": "2027-01-15",
    "min_ticks": {"below_tick": "0.05", "above_tick": "0.10", "cutoff_price": "3.00"},
}


@pytest.fixture(autouse=True)
def _logged_in():
    with patch("robin_stocks.robinhood.helper.LOGGED_IN", True):
        yield


def _position(option_id="opt-call", quantity="2.0000", average_price="200.0000", symbol="IBM"):
    return {
        "chain_symbol": symbol,
        "type": "long",
        "option_id": option_id,
        "quantity": quantity,
        "pending_sell_quantity": "0.0000",
        "average_price": average_price,
        "trade_value_multiplier": "100.0000",
    }


class Broker:
    """A fake Robinhood: one IBM call in each account, scripted quotes and order states."""

    def __init__(self, quotes, states=None, positions=None):
        self.quotes = list(quotes)  # (bid, ask) per quote request; last one repeats
        self.states = list(states or [])  # order state per get_option_order_info call; last one repeats
        self.positions = positions or {"IND1": [_position()], "IRA1": [_position()]}
        self.instrument = INSTRUMENT
        self.placed = []
        self.cancelled = []

    def accounts(self, **_):
        return [
            {"account_number": "IND1", "brokerage_account_type": "individual"},
            {"account_number": "IRA1", "brokerage_account_type": "ira_roth"},
        ]

    def quote(self, *_args, **_kwargs):
        bid, ask = self.quotes.pop(0) if len(self.quotes) > 1 else self.quotes[0]
        return [{"bid_price": bid, "ask_price": ask}]

    def place(self, effect, direction, price, quantity, option_id, account_number=None, timeInForce=None):
        assert (effect, direction, timeInForce) == ("close", "credit", "gfd")
        self.placed.append((account_number, price, quantity))
        return {"id": f"ord{len(self.placed)}"}

    def info(self, order_id):
        state = self.states.pop(0) if len(self.states) > 1 else (self.states[0] if self.states else ("confirmed", "0"))
        return {"id": order_id, "state": state[0], "processed_quantity": state[1]}

    def cancel(self, order_id):
        self.cancelled.append(order_id)
        return {}


@pytest.fixture
def run():
    def _run(broker, now=dt.time(10, 0), **kwargs):
        patches = [
            patch.object(sw, "load_account_profile", side_effect=broker.accounts),
            patch.object(sw, "get_open_option_positions", side_effect=lambda account_number: broker.positions[account_number]),
            patch.object(sw, "get_option_instrument_data_by_id", side_effect=lambda _id: broker.instrument),
            patch.object(sw, "request_get", side_effect=broker.quote),
            patch.object(sw, "order_sell_option_limit_by_id", side_effect=broker.place),
            patch.object(sw, "get_option_order_info", side_effect=broker.info),
            patch.object(sw, "cancel_option_order", side_effect=broker.cancel),
            patch.object(sw.time, "sleep"),
            patch.object(sw, "_now_et", side_effect=now) if callable(now) else patch.object(sw, "_now_et", return_value=now),
        ]
        for p in patches:
            p.start()
        try:
            return sw.sell_walk("IBM", "CALL", **kwargs)
        finally:
            for p in patches:
                p.stop()

    return _run


# --------------------------------------------------------------------------- prices


def test_step_down_uses_the_tick_of_each_price_band():
    assert sw._step_down(Decimal("3.20"), TICKS) == Decimal("3.10")
    assert sw._step_down(Decimal("3.00"), TICKS) == Decimal("2.95")
    assert sw._step_down(Decimal("1.00"), TICKS) == Decimal("0.95")


def test_cost_floor_is_the_smallest_valid_price_at_or_above_cost():
    assert sw._at_or_above(Decimal("2.00"), TICKS) == Decimal("2.00")
    assert sw._at_or_above(Decimal("2.01"), TICKS) == Decimal("2.05")
    assert sw._at_or_above(Decimal("2.97"), TICKS) == Decimal("3.00")
    assert sw._at_or_above(Decimal("3.00"), TICKS) == Decimal("3.00")
    assert sw._at_or_above(Decimal("3.01"), TICKS) == Decimal("3.10")


# --------------------------------------------------------------------------- planning


def test_preview_covers_both_accounts_and_places_nothing(run):
    broker = Broker(quotes=[("2.20", "2.40")])
    rows = run(broker, preview=True)
    assert [r["account_number"] for r in rows] == ["IND1", "IRA1"]
    assert rows[0]["cost"] == Decimal("2")
    assert rows[0]["price"] == Decimal("2.40")
    assert rows[0]["floor"] == Decimal("2.20")
    assert all(r["status"] == "preview" for r in rows)
    assert broker.placed == []


def test_put_positions_are_ignored_for_a_call_walk(run):
    broker = Broker(quotes=[("2.20", "2.40")])
    broker.instrument = {**INSTRUMENT, "type": "put"}
    rows = run(broker, preview=True)
    assert rows == []


def test_bid_below_cost_still_sells_from_the_ask_down_to_the_cost(run):
    # The TVTX case: bid under cost used to skip the position entirely.
    one = {"IND1": [_position()], "IRA1": []}
    states = [("confirmed", "0"), ("cancelled", "0")] * 8 + [("filled", "2")]
    broker = Broker(quotes=[("1.90", "2.40")], states=states, positions=one)
    rows = run(broker)
    assert rows[0]["floor"] == Decimal("2.00")
    assert [p[1] for p in broker.placed] == [2.40, 2.35, 2.30, 2.25, 2.20, 2.15, 2.10, 2.05, 2.00]
    assert rows[0]["status"] == "filled"


def test_floor_is_the_bid_when_the_bid_is_above_cost(run):
    broker = Broker(quotes=[("2.20", "2.40")])
    rows = run(broker, preview=True)
    assert rows[0]["floor"] == Decimal("2.20")


def test_force_sells_down_to_the_bid(run):
    broker = Broker(quotes=[("1.90", "2.40")])
    rows = run(broker, force=True, preview=True)
    assert rows[0]["floor"] == Decimal("1.90")


def test_anyway_is_accepted_and_changes_nothing(run):
    broker = Broker(quotes=[("1.90", "2.40")])
    rows = run(broker, anyway=True, preview=True)
    assert rows[0]["status"] == "preview"
    assert rows[0]["floor"] == Decimal("2.00")


def test_qty_caps_the_total_across_accounts(run):
    broker = Broker(quotes=[("2.20", "2.40")])
    rows = run(broker, qty=3, preview=True)
    assert [r["quantity"] for r in rows] == [2, 1]


def test_sandbox_is_ignored(run):
    broker = Broker(quotes=[("2.20", "2.40")])
    rows = run(broker, sandbox=True, preview=True)
    assert len(rows) == 2


def test_unknown_account_label_is_refused(run):
    broker = Broker(quotes=[("2.20", "2.40")])
    with pytest.raises(ValueError):
        run(broker, accounts=("ind", "joint"))


# --------------------------------------------------------------------------- walking


def test_walks_down_one_tick_per_step_and_stops_at_the_floor(run):
    one = {"IND1": [_position()], "IRA1": []}
    # Each step: one sync (still working), then the cancel confirms; the 4th step's sync is filled.
    states = [("confirmed", "0"), ("cancelled", "0")] * 3 + [("filled", "2")]
    broker = Broker(quotes=[("2.20", "2.40")], states=states, positions=one)
    rows = run(broker)
    assert [p[1] for p in broker.placed] == [2.40, 2.35, 2.30, 2.25]
    assert rows[0]["status"] == "filled"
    assert rows[0]["filled"] == 2


def test_partial_fill_replaces_only_the_rest(run):
    one = {"IND1": [_position(quantity="3.0000")], "IRA1": []}
    states = [("partially_filled", "1"), ("cancelled", "1"), ("filled", "2")]
    broker = Broker(quotes=[("2.20", "2.40")], states=states, positions=one)
    rows = run(broker)
    assert [(p[1], p[2]) for p in broker.placed] == [(2.40, 3), (2.35, 2)]
    assert rows[0]["filled"] == 3


def test_no_new_order_while_the_cancel_is_unconfirmed(run):
    one = {"IND1": [_position()], "IRA1": []}
    broker = Broker(quotes=[("2.20", "2.40")], states=[("confirmed", "0")], positions=one)
    # Two steps before the end time; the cancel wait always runs out.
    clock = iter([dt.time(10, 0)] * 3 + [dt.time(16, 0)] * 10)
    with patch.object(sw.time, "monotonic", side_effect=[0, 0, 100] * 5):
        rows = run(broker, now=lambda: next(clock))
    assert len(broker.placed) == 1
    assert rows[0]["status"] == "working"


def test_no_reply_to_an_order_is_never_resent(run):
    one = {"IND1": [_position()], "IRA1": []}
    broker = Broker(quotes=[("2.20", "2.40")], positions=one)
    broker.place = lambda *a, **k: broker.placed.append(a) or None
    rows = run(broker)
    assert len(broker.placed) == 1
    assert rows[0]["status"].startswith("unknown")


def test_nothing_is_placed_after_end_time(run):
    broker = Broker(quotes=[("2.20", "2.40")])
    rows = run(broker, now=dt.time(16, 5))
    assert broker.placed == []
    assert all(r["status"].startswith("not placed") for r in rows)


# --------------------------------------------------------------------------- logging


def test_every_limit_order_is_logged_at_info(run, caplog):
    one = {"IND1": [_position()], "IRA1": []}
    states = [("confirmed", "0"), ("cancelled", "0")] * 3 + [("filled", "2")]
    broker = Broker(quotes=[("2.20", "2.40")], states=states, positions=one)
    with caplog.at_level(logging.INFO, logger="robin_stocks.robinhood.walk"):
        run(broker)
    lines = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert lines == [
        f"ind ...IND1 IBM 150 CALL 2027-01-15: sell 2 @ {price} limit gfd: placed, order ord{n}"
        for n, price in enumerate(["2.40", "2.35", "2.30", "2.25"], 1)
    ]


def test_an_order_with_no_reply_is_logged_as_a_warning(run, caplog):
    one = {"IND1": [_position()], "IRA1": []}
    broker = Broker(quotes=[("2.20", "2.40")], positions=one)
    broker.place = lambda *a, **k: None
    with caplog.at_level(logging.INFO, logger="robin_stocks.robinhood.walk"):
        run(broker)
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (
            logging.WARNING,
            "ind ...IND1 IBM 150 CALL 2027-01-15: sell 2 @ 2.40 limit gfd: no reply; the order may still have reached Robinhood",
        )
    ]


def test_log_lines_are_printed_when_logging_is_not_set_up():
    row = {
        "account": "ira",
        "account_number": "5PY12345678",
        "symbol": "IBM",
        "kind": "CALL",
        "strike": "150.0000",
        "expiration": "2027-01-15",
    }
    out = io.StringIO()
    with patch.object(sw._LOG, "hasHandlers", return_value=False), patch.object(sw, "get_output", return_value=out):
        sw._log_order(row, "sell", 1, Decimal("2.40"), {"id": "ord9"})
    assert out.getvalue() == "ira ...5678 IBM 150 CALL 2027-01-15: sell 1 @ 2.40 limit gfd: placed, order ord9\n"
