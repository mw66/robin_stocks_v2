"""Pick an option contract to buy, buy it (or shares) with a limit order that
walks up from the bid, and sell long option positions with a limit order that
walks down from the ask."""

import datetime as dt
import logging
import time
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from zoneinfo import ZoneInfo

from robin_stocks.robinhood.account import get_open_stock_positions
from robin_stocks.robinhood.helper import *
from robin_stocks.robinhood.options import (
    find_tradable_options,
    get_chains,
    get_open_option_positions,
    get_option_instrument_data_by_id,
)
from robin_stocks.robinhood.orders import (
    cancel_option_order,
    cancel_stock_order,
    get_all_open_option_orders,
    get_all_open_stock_orders,
    get_option_order_info,
    get_stock_order_info,
    order_buy_limit,
    order_buy_option_limit_by_id,
    order_sell_option_limit_by_id,
)
from robin_stocks.robinhood.profiles import load_account_profile, load_portfolio_profile
from robin_stocks.robinhood.stocks import get_latest_price, get_quotes, get_symbol_by_url
from robin_stocks.robinhood.urls import *

_ET = ZoneInfo("America/New_York")
_LOG = logging.getLogger(__name__)
_ENDED = ("filled", "cancelled", "rejected", "failed")
_CANCEL_WAIT_S = 10.0
_QUOTE_BATCH = 20  # option instruments per market data request
_STOCK_TICKS = (Decimal("0.0001"), Decimal("0.01"), Decimal("1.00"))  # sub-penny below $1

BUY_MIN_DAYS, BUY_MAX_DAYS = 63, 126  # the expirations a hand buy searches
BUY_MAX_RATIO = 1.25  # a wider ask / bid is not bought at all
BUY_OTM = 0.10  # at the money, or out of it by less than this


def _now_et():
    return dt.datetime.now(_ET).time()


def _today_et():
    return dt.datetime.now(_ET).date()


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


def _log(level, message):
    """Log through the robin_stocks.robinhood.walk logger, and print to get_output()
    as well when the program has not set up logging, so the line is never lost."""
    _LOG.log(level, message)
    if not _LOG.hasHandlers():
        print(message, file=get_output())


def _log_order(row, side, quantity, price, order):
    """One line per limit order request: what, where, at what price, and how it went."""
    account = f"{row['account']} ...{str(row['account_number'])[-4:]}"
    if row["kind"] == "STOCK":
        what = f"{row['symbol']} shares"
    else:
        what = f"{row['symbol']} {_dec(row['strike']).normalize():f} {row['kind']} {row['expiration']}"
    head = f"{account} {what}: {side} {quantity} @ {price} limit gfd"
    if order is None:
        _log(logging.WARNING, f"{head}: no reply; the order may still have reached Robinhood")
    elif "id" not in order:
        _log(logging.WARNING, f"{head}: rejected: {order.get('detail', order)}")
    else:
        _log(logging.INFO, f"{head}: placed, order {order['id']}")


def _place(row, price):
    remaining = row["quantity"] - row["filled"]
    order = order_sell_option_limit_by_id(
        "close", "credit", float(price), remaining, row["option_id"], account_number=row["account_number"], timeInForce="gfd"
    )
    _log_order(row, "sell", remaining, price, order)
    if order is None:
        # The request may still have reached Robinhood, so never re-send blindly.
        row["status"] = "unknown: no reply to the order request; check open orders"
        return
    if "id" not in order:
        row["status"] = f"rejected: {order.get('detail', order)}"
        return
    row.update(order_id=order["id"], price=price, status="working")


def _sync(row, ctx):
    """Refresh the row's fill count from the working order; returns the order state."""
    if ctx.get("stock"):
        info = get_stock_order_info(row["order_id"]) or {}
        processed = _dec(info.get("cumulative_quantity"))
    else:
        info = get_option_order_info(row["order_id"]) or {}
        processed = _dec(info.get("processed_quantity"))
    state = info.get("state")
    row["filled"] = int(ctx["done"] + processed)
    if state in _ENDED:
        ctx["done"] += processed
        row["order_id"] = None
        row["status"] = state
    return state


def _cancel(row, ctx):
    """Cancel the working order and wait until Robinhood confirms it ended. False if not confirmed."""
    (cancel_stock_order if ctx.get("stock") else cancel_option_order)(row["order_id"])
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
        _log(logging.WARNING, "Interrupted; open orders are left working at Robinhood.")

    return rows


def _quotes(options):
    """Market data for many option instruments, keyed by option id."""
    found = {}
    for i in range(0, len(options), _QUOTE_BATCH):
        urls = ",".join(o["url"] for o in options[i : i + _QUOTE_BATCH])
        for quote in request_get(marketdata_options_url(), "results", {"instruments": urls}) or []:
            if not quote:
                continue
            option_id = quote.get("instrument_id") or str(quote.get("instrument", "")).rstrip("/").rsplit("/", 1)[-1]
            found[option_id] = quote
    return found


def choose_contract(symbol, kind):
    """The contract a hand buy opens: at the money, or out of it by less than
    BUY_OTM, expiring between BUY_MIN_DAYS and BUY_MAX_DAYS away, ask / bid under
    BUY_MAX_RATIO. The tightest spread wins, then the highest volume.
    Returns (contract, "") or (None, why).

    Robinhood specifics:

    * kind: 'CALL' or 'PUT'. Days are calendar days from today in New York, both
      ends included.
    * At the money is the listed strike nearest the stock's last regular-hours
      price, per expiration, even when it is slightly in the money. Every other
      strike must be out of the money: above the price for a CALL, below it for a
      PUT, by less than BUY_OTM of the price.
    * The spread is ask / bid; a contract with no bid is never chosen.
    * contract keys: symbol, kind, strike, expiration, days, option_id, url,
      underlying, otm, bid, ask, ratio, volume, open_interest. Prices and ratios
      are Decimals; strike and expiration are as Robinhood lists them.
    """
    kind = kind.upper()
    if kind not in ("CALL", "PUT"):
        raise ValueError(f"kind must be 'CALL' or 'PUT', got {kind!r}")
    symbol = symbol.upper().strip()

    price = _dec((get_latest_price(symbol, includeExtendedHours=False) or [None])[0])
    if price <= 0:
        return None, f"no stock price for {symbol}"

    today = _today_et()
    chain = get_chains(symbol) or {}
    dates = []
    for text in chain.get("expiration_dates") or []:
        days = (dt.date.fromisoformat(text) - today).days
        if BUY_MIN_DAYS <= days <= BUY_MAX_DAYS:
            dates.append((text, days))
    if not dates:
        return None, f"no {symbol} expirations between {BUY_MIN_DAYS} and {BUY_MAX_DAYS} days away"

    limit = Decimal(str(BUY_OTM))
    candidates = []
    for expiration, days in dates:
        options = [o for o in find_tradable_options(symbol, expirationDate=expiration, optionType=kind.lower()) or [] if o]
        if not options:
            continue
        atm = min(options, key=lambda o: abs(_dec(o.get("strike_price")) - price))
        for option in options:
            strike = _dec(option.get("strike_price"))
            otm = (strike - price if kind == "CALL" else price - strike) / price
            if otm < limit and (otm >= 0 or option is atm):
                candidates.append((option, expiration, days, otm))
    if not candidates:
        return None, f"no {symbol} {kind} at the money or less than {BUY_OTM:.0%} out of it in that window"

    quotes = _quotes([c[0] for c in candidates])
    priced = []
    for option, expiration, days, otm in candidates:
        quote = quotes.get(option.get("id")) or {}
        bid, ask = _dec(quote.get("bid_price")), _dec(quote.get("ask_price"))
        if bid <= 0 or ask <= 0:
            continue
        priced.append(
            {
                "symbol": symbol,
                "kind": kind,
                "strike": option.get("strike_price"),
                "expiration": expiration,
                "days": days,
                "option_id": option.get("id"),
                "url": option["url"],
                "underlying": price,
                "otm": otm,
                "bid": bid,
                "ask": ask,
                "ratio": ask / bid,
                "volume": int(_dec(quote.get("volume"))),
                "open_interest": int(_dec(quote.get("open_interest"))),
            }
        )
    if not priced:
        return None, f"no bid on any of the {len(candidates)} {symbol} {kind} contracts that fit"

    best = min(priced, key=lambda c: (c["ratio"], -c["volume"]))
    if best["ratio"] >= Decimal(str(BUY_MAX_RATIO)):
        return None, (
            f"every {symbol} {kind} that fits has ask / bid of at least {BUY_MAX_RATIO}; "
            f"the tightest is {best['ratio']:.2f} ({best['strike']} {best['expiration']})"
        )
    return best, ""


def _step_up(price, ticks):
    """The next valid price one tick above `price`."""
    return price + _tick_at(price, ticks)


def _stock_quote(symbol):
    quote = (get_quotes(symbol) or [None])[0] or {}
    return _dec(quote.get("bid_price")), _dec(quote.get("ask_price"))


def _option_id_of(url):
    return str(url or "").rstrip("/").rsplit("/", 1)[-1]


def _orders_since():
    """The start_date for open-order lookups: yesterday in New York. Without one, Robinhood
    pages through every order the account ever placed, which can take many minutes."""
    return (_today_et() - dt.timedelta(days=1)).isoformat()


def _holds(symbol, kind, account_number):
    """Why the account already has a `symbol` `kind` position or open buy, or "" when it has neither.
    Open orders are read from yesterday on (see _orders_since)."""
    since = _orders_since()
    if kind == "STOCK":
        for pos in get_open_stock_positions(account_number=account_number) or []:
            if pos and (pos.get("symbol") or get_symbol_by_url(pos.get("instrument"))) == symbol:
                return f"already holds {_dec(pos.get('quantity')).normalize():f} {symbol} shares"
        for order in get_all_open_stock_orders(account_number=account_number, start_date=since) or []:
            if order and order.get("side") == "buy":
                if (order.get("symbol") or get_symbol_by_url(order.get("instrument"))) == symbol:
                    return f"already has an open buy order for {symbol} shares"
        return ""

    def is_kind(option_id):
        instrument = get_option_instrument_data_by_id(option_id) or {}
        return str(instrument.get("type", "")).upper() == kind

    for pos in get_open_option_positions(account_number=account_number) or []:
        if pos and pos.get("chain_symbol") == symbol and pos.get("type") == "long" and is_kind(pos.get("option_id")):
            return f"already holds a {symbol} {kind} position"
    for order in get_all_open_option_orders(account_number=account_number, start_date=since) or []:
        if not order or order.get("chain_symbol") != symbol:
            continue
        for leg in order.get("legs") or []:
            if leg.get("side") == "buy" and leg.get("position_effect") == "open":
                leg_kind = str(leg.get("option_type") or "").upper()
                if leg_kind == kind or (not leg_kind and is_kind(_option_id_of(leg.get("option")))):
                    return f"already has an open buy order for a {symbol} {kind}"
    return ""


def _place_buy(row, price, ctx):
    remaining = row["quantity"] - row["filled"]
    if ctx["stock"]:
        order = order_buy_limit(
            row["symbol"], remaining, float(price), account_number=row["account_number"], timeInForce="gfd"
        )
    else:
        order = order_buy_option_limit_by_id(
            "open", "debit", float(price), remaining, row["option_id"], account_number=row["account_number"], timeInForce="gfd"
        )
    _log_order(row, "buy", remaining, price, order)
    if order is None:
        # The request may still have reached Robinhood, so never re-send blindly.
        row["status"] = "unknown: no reply to the order request; check open orders"
        return
    if "id" not in order:
        row["status"] = f"rejected: {order.get('detail', order)}"
        return
    row.update(order_id=order["id"], price=price, status="working")


@login_required
def buy_walk(
    symbol,
    kind,
    accounts=("ind", "ira"),
    force=False,
    step_s=5.0,
    slot_pct=1.0,
    sandbox=False,
    preview=False,
    end=dt.time(16, 0),
) -> list[dict]:
    """tradier_broker.buy_walk at Robinhood: open one `symbol` `kind` position with a
    day limit that starts at the bid and rises one tick every `step_s` seconds,
    never above the ask (read again at every step). The contract is chosen by
    choose_contract; "stock" is the share itself. The account spends `slot_pct`
    per cent of its equity; nothing when it already holds such a position, or the
    slot does not reach one, unless `force`, which buys one.

    Robinhood specifics:

    * kind: 'CALL', 'PUT' or 'STOCK' (any case). accounts: 'ind' (individual),
      'ira' (any IRA), or literal account numbers.
    * One contract is chosen for all accounts, before anything is bought.
    * Each account's slot is `slot_pct` per cent of its portfolio equity. The
      quantity is the whole number of contracts (100 shares each) or shares that
      the slot buys at the starting ask, rounded down.
    * "Such a position" is a long position, or an open buy-to-open order, in the
      same symbol and kind (any strike or expiration for options).
    * force: buy exactly one contract or share in each account, whatever it holds
      and whatever the slot.
    * preview: return the plan without placing anything.
    * end: Eastern time; nothing is placed after it, and unfilled orders are
      cancelled then. Ctrl-C leaves orders working at the broker.
    * sandbox: ignored; Robinhood has no paper account.
    * Tick sizes: an option's min_ticks; for shares, a cent, or $0.0001 below $1.

    :returns: One dict per account: account, account_number, symbol, kind, strike,
        expiration, option_id, equity, slot, quantity, price, ceiling, filled,
        order_id, status.
    """
    kind = kind.upper()
    if kind not in ("CALL", "PUT", "STOCK"):
        raise ValueError(f"kind must be 'CALL', 'PUT' or 'STOCK', got {kind!r}")
    symbol = symbol.upper().strip()
    stock = kind == "STOCK"
    accounts = _account_numbers(accounts)

    def blank(label, account_number):
        return {
            "account": label,
            "account_number": account_number,
            "symbol": symbol,
            "kind": kind,
            "strike": None,
            "expiration": None,
            "option_id": None,
            "equity": None,
            "slot": None,
            "quantity": 0,
            "price": None,
            "ceiling": None,
            "filled": 0,
            "order_id": None,
            "status": "",
        }

    if stock:
        ticks, multiplier, contract = _STOCK_TICKS, Decimal(1), {}

        def quote():
            return _stock_quote(symbol)

    else:
        contract, why = choose_contract(symbol, kind)
        if contract is None:
            rows = [blank(label, number) for label, number in accounts]
            for row in rows:
                row["status"] = f"skipped: {why}"
            return rows
        instrument = get_option_instrument_data_by_id(contract["option_id"]) or {}
        ticks = _ticks(instrument)
        multiplier = _dec(instrument.get("trade_value_multiplier")) or Decimal(100)

        def quote():
            return _quote(contract["url"])

    bid, ask = quote()
    rows, ctxs = [], []
    for label, account_number in accounts:
        row = blank(label, account_number)
        row.update(strike=contract.get("strike"), expiration=contract.get("expiration"), option_id=contract.get("option_id"))
        rows.append(row)
        ctxs.append({"stock": stock, "done": Decimal(0)})
        equity = _dec((load_portfolio_profile(account_number=account_number) or {}).get("equity"))
        slot = (equity * _dec(slot_pct) / 100).quantize(Decimal("0.01"))
        row.update(equity=equity, slot=slot)
        if bid <= 0 or ask <= 0 or ask < bid:
            row["status"] = f"skipped: no usable quote (bid {bid}, ask {ask})"
            continue
        ceiling = _snap(ask, ticks, ROUND_FLOOR)
        start = min(max(_snap(bid, ticks, ROUND_CEILING), ticks[0]), ceiling)
        row.update(price=start, ceiling=ceiling)
        if force:
            row["quantity"] = 1
        else:
            held = _holds(symbol, kind, account_number)
            if held:
                row["status"] = f"skipped: {held}"
                continue
            count = int(slot // (ask * multiplier))
            if count < 1:
                row["status"] = f"skipped: slot {slot} does not reach one at the ask {ask}"
                continue
            row["quantity"] = count
        row["status"] = "preview" if preview else "pending"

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
        for row, ctx in zip(rows, ctxs, strict=True):
            if row["status"] == "pending":
                _place_buy(row, row["price"], ctx)

        while working() and _now_et() < end:
            time.sleep(step_s)
            for row, ctx in working():
                if _sync(row, ctx) in _ENDED:
                    continue
                _bid, ask = quote()
                if ask > 0:
                    row["ceiling"] = _snap(ask, ticks, ROUND_FLOOR)
                target = min(_step_up(row["price"], ticks), row["ceiling"])
                if target == row["price"]:
                    continue
                if not _cancel(row, ctx):
                    continue  # still working; never stack a second order on top of it
                if row["status"] == "cancelled" and row["filled"] < row["quantity"]:
                    _place_buy(row, target, ctx)

        for row, ctx in working():
            if _cancel(row, ctx) and row["status"] == "cancelled":
                row["status"] = f"cancelled at end time {end}"
    except KeyboardInterrupt:
        for row, _ctx in working():
            row["status"] = "left working (interrupted)"
        _log(logging.WARNING, "Interrupted; open orders are left working at Robinhood.")

    return rows
