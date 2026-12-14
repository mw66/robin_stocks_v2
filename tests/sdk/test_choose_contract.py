"""Tests for choose_contract: expiration window, money-ness, spread limit and tie-breaks."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from unittest.mock import patch

import pytest

from robin_stocks.robinhood import walk as sw

TODAY = dt.date(2026, 12, 14)
IN_WINDOW = "2027-03-19"  # 95 days away
EDGE_LOW = "2027-02-15"  # exactly 63 days away
EDGE_HIGH = "2027-04-19"  # exactly 126 days away
TOO_NEAR = "2027-01-15"
TOO_FAR = "2027-06-18"


@pytest.fixture(autouse=True)
def _logged_in():
    with patch("robin_stocks.robinhood.helper.LOGGED_IN", True):
        yield


class Market:
    """A fake Robinhood: one stock price, a chain, and scripted option quotes keyed by option id."""

    def __init__(self, price="100.00", dates=(IN_WINDOW,), options=None, quotes=None):
        self.price = price
        self.dates = list(dates)
        self.options = options or {}  # (expiration, kind) -> [(option_id, strike)]
        self.quotes = quotes or {}  # option_id -> (bid, ask, volume)
        self.quote_requests = []
        self.searched = []

    def latest_price(self, symbol, includeExtendedHours=True):
        assert includeExtendedHours is False
        return [self.price]

    def chains(self, symbol):
        return {"expiration_dates": self.dates}

    def tradable(self, symbol, expirationDate=None, optionType=None):
        self.searched.append((expirationDate, optionType))
        return [
            {"id": oid, "url": f"https://api.robinhood.com/options/instruments/{oid}/", "strike_price": strike}
            for oid, strike in self.options.get((expirationDate, optionType), [])
        ]

    def request(self, url, data_type, payload):
        urls = payload["instruments"].split(",")
        self.quote_requests.append(urls)
        out = []
        for u in urls:
            oid = u.rstrip("/").rsplit("/", 1)[-1]
            if oid in self.quotes:
                bid, ask, volume = self.quotes[oid]
                out.append({"instrument": u, "bid_price": bid, "ask_price": ask, "volume": volume, "open_interest": 7})
        return out


def run(market, symbol="IBM", kind="CALL"):
    with (
        patch.object(sw, "get_latest_price", side_effect=market.latest_price),
        patch.object(sw, "get_chains", side_effect=market.chains),
        patch.object(sw, "find_tradable_options", side_effect=market.tradable),
        patch.object(sw, "request_get", side_effect=market.request),
        patch.object(sw, "_today_et", return_value=TODAY),
    ):
        return sw.choose_contract(symbol, kind)


def test_window_includes_both_ends_and_nothing_else():
    market = Market(dates=[TOO_NEAR, EDGE_LOW, IN_WINDOW, EDGE_HIGH, TOO_FAR])
    run(market)
    assert [d for d, _ in market.searched] == [EDGE_LOW, IN_WINDOW, EDGE_HIGH]


def test_no_expiration_in_window():
    contract, why = run(Market(dates=[TOO_NEAR, TOO_FAR]))
    assert contract is None
    assert "63 and 126 days" in why


def test_call_keeps_atm_and_otm_under_ten_percent():
    options = {
        (IN_WINDOW, "call"): [("c95", "95"), ("c99", "99"), ("c100", "100"), ("c105", "105"), ("c110", "110")],
    }
    quotes = {o: ("1.00", "1.10", 10) for o, _ in options[(IN_WINDOW, "call")]}
    market = Market(price="100.40", options=options, quotes=quotes)
    run(market)
    asked = [u.rstrip("/").rsplit("/", 1)[-1] for batch in market.quote_requests for u in batch]
    # 100 is the strike nearest 100.40 (at the money though slightly in it); 105 is 4.6% out;
    # 110 is 9.6% out; 95 and 99 are in the money.
    assert asked == ["c100", "c105", "c110"]


def test_put_is_out_of_the_money_below_the_price():
    options = {(IN_WINDOW, "put"): [("p85", "85"), ("p91", "91"), ("p100", "100"), ("p105", "105")]}
    quotes = {o: ("1.00", "1.10", 10) for o, _ in options[(IN_WINDOW, "put")]}
    market = Market(price="100.00", options=options, quotes=quotes)
    contract, _ = run(market, kind="PUT")
    asked = [u.rstrip("/").rsplit("/", 1)[-1] for batch in market.quote_requests for u in batch]
    assert asked == ["p91", "p100"]
    assert contract["kind"] == "PUT"
    assert market.searched == [(IN_WINDOW, "put")]


def test_tightest_spread_wins_then_volume():
    options = {(IN_WINDOW, "call"): [("a", "100"), ("b", "102"), ("c", "104")]}
    quotes = {"a": ("2.00", "2.40", 900), "b": ("2.00", "2.10", 5), "c": ("1.00", "1.05", 50)}
    contract, why = run(Market(options=options, quotes=quotes))
    assert why == ""
    assert contract["option_id"] == "c"  # 1.05 and 1.05: same ratio as b, more volume
    assert contract["ratio"] == Decimal("1.05")
    assert (contract["bid"], contract["ask"], contract["volume"]) == (Decimal("1.00"), Decimal("1.05"), 50)
    assert contract["strike"] == "104" and contract["expiration"] == IN_WINDOW and contract["days"] == 95


def test_ratio_at_limit_is_not_bought():
    options = {(IN_WINDOW, "call"): [("a", "100")]}
    contract, why = run(Market(options=options, quotes={"a": ("2.00", "2.50", 10)}))  # exactly 1.25
    assert contract is None
    assert "1.25" in why and "tightest is 1.25" in why


def test_no_bid_is_never_chosen():
    options = {(IN_WINDOW, "call"): [("a", "100"), ("b", "101")]}
    contract, why = run(Market(options=options, quotes={"a": ("0", "0.05", 0)}))
    assert contract is None
    assert "no bid" in why


def test_no_stock_price():
    contract, why = run(Market(price=None))
    assert contract is None
    assert "no stock price" in why


def test_quotes_are_batched():
    strikes = [(f"c{i}", str(100 + i * 0.25)) for i in range(25)]
    options = {(IN_WINDOW, "call"): strikes}
    quotes = {o: ("1.00", "1.10", 1) for o, _ in strikes}
    market = Market(options=options, quotes=quotes)
    run(market)
    assert [len(b) for b in market.quote_requests] == [20, 5]


def test_bad_kind():
    with pytest.raises(ValueError):
        sw.choose_contract("IBM", "STRADDLE")


def test_tightest_spread_wins_across_strikes_and_expirations():
    options = {
        (EDGE_LOW, "call"): [("near100", "100"), ("near105", "105")],
        (IN_WINDOW, "call"): [("mid100", "100"), ("mid105", "105")],
        (EDGE_HIGH, "call"): [("far100", "100"), ("far105", "105")],
    }
    quotes = {
        "near100": ("2.00", "2.30", 500),
        "near105": ("1.00", "1.20", 500),
        "mid100": ("3.00", "3.30", 500),
        "mid105": ("2.00", "2.10", 1),  # 1.05: the tightest of all six
        "far100": ("4.00", "4.40", 500),
        "far105": ("3.00", "3.20", 500),
    }
    market = Market(dates=[EDGE_LOW, IN_WINDOW, EDGE_HIGH], options=options, quotes=quotes)
    contract, why = run(market)
    assert why == ""
    assert (contract["option_id"], contract["strike"], contract["expiration"]) == ("mid105", "105", IN_WINDOW)
