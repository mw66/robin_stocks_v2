"""Sell long option positions with a limit order that walks down from the ask."""

import datetime as dt
import time
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from zoneinfo import ZoneInfo

from robin_stocks.robinhood.helper import *
from robin_stocks.robinhood.options import get_open_option_positions, get_option_instrument_data_by_id
from robin_stocks.robinhood.orders import cancel_option_order, get_option_order_info, order_sell_option_limit_by_id
from robin_stocks.robinhood.profiles import load_account_profile
from robin_stocks.robinhood.urls import *

_ET = ZoneInfo("America/New_York")
_ENDED = ("filled", "cancelled", "rejected", "failed")
_CANCEL_WAIT_S = 10.0


def _now_et():
    return dt.datetime.now(_ET).time()


def _dec(value):
    return Decimal(str(value)) if value not in (None, "") else Decimal(0)


def _ticks(instrument):
    """(below_tick, above_tick, cutoff_price) from the instrument's min_ticks."""
    min_ticks = instrument.get("min_ticks") or {}
    below = _dec(min_ticks.get("below_tick") or "0.01")
    above = _dec(min_ticks.get("above_tick")) or below
    cutoff = _dec(min_ticks["cutoff_price"]) if min_ticks.get("cutoff_price") else None
    return below, above, cutoff


def _tick_at(price, ticks):
    below, above, cutoff = ticks
    return above if cutoff is not None and price >= cutoff else below


def _snap(price, ticks, rounding):
    tick = _tick_at(price, ticks)
    return (price / tick).to_integral_value(rounding) * tick


def _step_down(price, ticks):
    """The next valid price one tick below `price`."""
    below, above, cutoff = ticks
    return price - (above if cutoff is not None and price > cutoff else below)


def _above(cost, ticks):
    """The smallest valid price strictly above `cost`."""
    price = _snap(cost, ticks, ROUND_CEILING)
    return price if price > cost else price + _tick_at(price, ticks)


def _quote(instrument_url):
    data = request_get(marketdata_options_url(), "results", {"instruments": instrument_url})
    quote = data[0] if data and data[0] else {}
    return _dec(quote.get("bid_price")), _dec(quote.get("ask_price"))


def _floor(bid, cost_floor, ticks):
    floor = max(_snap(bid, ticks, ROUND_CEILING), ticks[0])
    return floor if cost_floor is None else max(floor, cost_floor)


def _account_numbers(accounts):
    """Map 'ind' / 'ira' (or a literal account number) to Robinhood account numbers."""
    profiles = [p for p in (load_account_profile(dataType="results") or []) if p]
    found = []
    for want in accounts:
        if want == "ind":
            matches = [p for p in profiles if p.get("brokerage_account_type") == "individual"]
        elif want == "ira":
            matches = [p for p in profiles if str(p.get("brokerage_account_type", "")).startswith("ira")]
        else:
            matches = [p for p in profiles if p.get("account_number") == want]
        if not matches:
            raise ValueError(f"No Robinhood account matches {want!r}")
        found += [(want, p["account_number"]) for p in matches if (want, p["account_number"]) not in found]
    return found


def _place(row, price):
    remaining = row["quantity"] - row["filled"]
    order = order_sell_option_limit_by_id(
        "close", "credit", float(price), remaining, row["option_id"], account_number=row["account_number"], timeInForce="gfd"
    )
    if order is None:
        # The request may still have reached Robinhood, so never re-send blindly.
        row["status"] = "unknown: no reply to the order request; check open orders"
        return
    if "id" not in order:
        row["status"] = f"rejected: {order.get('detail', order)}"
        return
    row.update(order_id=order["id"], price=price, status="working")
    print(f"{row['account']} {row['symbol']} {row['strike']} {row['kind']}: sell {remaining} @ {price}", file=get_output())


def _sync(row, ctx):
    """Refresh the row's fill count from the working order; returns the order state."""
    info = get_option_order_info(row["order_id"]) or {}
    state = info.get("state")
    processed = _dec(info.get("processed_quantity"))
    row["filled"] = int(ctx["done"] + processed)
    if state in _ENDED:
        ctx["done"] += processed
        row["order_id"] = None
        row["status"] = state
    return state


def _cancel(row, ctx):
    """Cancel the working order and wait until Robinhood confirms it ended. False if not confirmed."""
    cancel_option_order(row["order_id"])
    deadline = time.monotonic() + _CANCEL_WAIT_S
    while time.monotonic() < deadline:
        if _sync(row, ctx) in _ENDED:
            return True
        time.sleep(0.5)
    return False


@login_required
def sell_walk(
    symbol,
    kind,
    accounts=("ind", "ira"),
    force=False,
    step_s=5.0,
    qty=None,
    sandbox=False,
    preview=False,
    anyway=False,
    end=dt.time(16, 0),
) -> list[dict]:
    """tradier_broker.sell_walk at Robinhood: sell every long `symbol` `kind` position
    with a day limit that starts at the ask and falls one tick every `step_s`
    seconds, never below the floor (the bid, or the smallest price above the cost
    price when that is higher; `force` drops the cost floor). The floor is read
    again at every step. Orders rest until they fill or `end`; Ctrl-C leaves them
    working at the broker.

    Robinhood specifics:

    * kind: 'CALL' or 'PUT'. accounts: 'ind' (individual), 'ira' (any IRA), or literal
      account numbers.
    * A position whose bid is not above its cost price is skipped unless `force`
      (sell down to the bid) or `anyway` (place it, but keep the cost floor).
    * qty: most contracts to sell in total, taken in account order; None sells all.
    * preview: return the plan (start price, floor, cost) without placing anything.
    * end: Eastern time; unfilled orders are cancelled then.
    * sandbox: ignored; Robinhood has no paper account.
    * The tick sizes come from each option's min_ticks, so a walk crosses the
      $3 penny/nickel cutoff correctly.

    :returns: One dict per position: account, account_number, symbol, kind, strike,
        expiration, option_id, quantity, cost, floor, price, filled, order_id, status.
    """
    kind = kind.upper()
    if kind not in ("CALL", "PUT"):
        raise ValueError(f"kind must be 'CALL' or 'PUT', got {kind!r}")
    symbol = symbol.upper().strip()

    rows, ctxs = [], []
    left = qty
    for label, account_number in _account_numbers(accounts):
        for pos in get_open_option_positions(account_number=account_number) or []:
            if not pos or pos.get("chain_symbol") != symbol or pos.get("type") != "long":
                continue
            instrument = get_option_instrument_data_by_id(pos["option_id"]) or {}
            if str(instrument.get("type", "")).upper() != kind:
                continue
            ticks = _ticks(instrument)
            cost = _dec(pos.get("average_price")) / (_dec(pos.get("trade_value_multiplier")) or Decimal(100))
            cost_floor = None if force else _above(cost, ticks)
            bid, ask = _quote(instrument["url"])
            skip = not (force or anyway) and bid <= cost
            held = int(_dec(pos.get("quantity")) - _dec(pos.get("pending_sell_quantity")))
            count = held if left is None or skip else min(held, left)
            if count <= 0:
                continue
            if left is not None and not skip:
                left -= count
            floor = _floor(bid, cost_floor, ticks)
            start = max(_snap(ask, ticks, ROUND_FLOOR), floor) if ask else floor
            row = {
                "account": label,
                "account_number": account_number,
                "symbol": symbol,
                "kind": kind,
                "strike": instrument.get("strike_price"),
                "expiration": instrument.get("expiration_date"),
                "option_id": pos["option_id"],
                "quantity": count,
                "cost": cost,
                "floor": floor,
                "price": start,
                "filled": 0,
                "order_id": None,
                "status": "preview" if preview else "pending",
            }
            if skip:
                row["status"] = f"skipped: bid {bid} is not above cost {cost}"
            rows.append(row)
            ctxs.append({"ticks": ticks, "url": instrument["url"], "cost_floor": cost_floor, "done": Decimal(0)})

    if preview:
        return rows
    if _now_et() >= end:
        for row in rows:
            if row["status"] == "pending":
                row["status"] = f"not placed: past end time {end}"
        return rows

    def working():
        return [(r, c) for r, c in zip(rows, ctxs, strict=True) if r["order_id"]]

    try:
        for row in rows:
            if row["status"] == "pending":
                _place(row, row["price"])

        while working() and _now_et() < end:
            time.sleep(step_s)
            for row, ctx in working():
                if _sync(row, ctx) in _ENDED:
                    continue
                bid, _ask = _quote(ctx["url"])
                row["floor"] = _floor(bid, ctx["cost_floor"], ctx["ticks"])
                target = max(_step_down(row["price"], ctx["ticks"]), row["floor"])
                if target == row["price"]:
                    continue
                if not _cancel(row, ctx):
                    continue  # still working; never stack a second order on top of it
                if row["status"] == "cancelled" and row["filled"] < row["quantity"]:
                    _place(row, target)

        for row, ctx in working():
            if _cancel(row, ctx) and row["status"] == "cancelled":
                row["status"] = f"cancelled at end time {end}"
    except KeyboardInterrupt:
        for row, _ctx in working():
            row["status"] = "left working (interrupted)"
        print("Interrupted; open orders are left working at Robinhood.", file=get_output())

    return rows
