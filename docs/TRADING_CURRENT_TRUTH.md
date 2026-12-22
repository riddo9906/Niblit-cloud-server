# Trading: the current truth

This page states what the trading system does now, in plain terms. It lists
what is proven and what is not. It contains no account numbers and no machine
names.

## Who does what

**Cloud is the only broker executor.** Only the Cloud trading router can call
`order_check` and `order_send` on a MetaTrader terminal. No other process
places, changes or closes a broker order.

**Core owns approval consumption and the lease.** An operator approval is
minted in Core and is single use. Core consumes it against the exact ticket
Cloud built and then grants a short execution lease. A second lease must be
acquired for a close. A submit lease cannot close a position.

**The edge observes only.** The desktop, the mobile client and the market desk
read state. They do not hold the Cloud service token and they do not place
orders.

**A close goes through the same contract as an open.** A close is not a
separate path. It carries its own Core approval, its own lease for the
`demo.position.close` mutation, and the same trace that the opening dispatch
stamped into the broker comment. The audit receipt joins the open and the close
on that trace.

**Mode and readiness are Cloud reads.** The user interface reads governed mode
and governed readiness directly from Cloud. Core does not proxy them.

**The executor reads its own market view.** Before a demo dispatch, Cloud asks
the read-only market cognition service for a fresh view of the order symbol. An
explicit config map names the analysis symbol for each order symbol. The view's
bar close, invalidation price and confidence band are bound into the approval
digest. A second read at dispatch time must match all three, or the order is
refused. The view's own `mcs-…` trace id is recorded with the evidence, and the
Cloud trace id sits next to it. No fresh view, no order. The executor refuses
before it touches a terminal.

**The market view service has its own port.** Cloud reads it on
`127.0.0.1:8798`, moved from `8797` on 2026-12-09. Port `8797` is reserved for
the Local Model MCP. On `8798`, `/health` and `/mcs/health` share one readiness
check of the selected read-only market source and return the same status; both
return `503` with `market_source_unavailable` when that source is unreachable.
MCS state lives in the process and is lost on restart. Cloud runs its own
managed llama-server inference on `8791`; external llama.cpp on `8766` is for
the Local Model MCP.

## Which terminal the executor uses

The executor attaches to a terminal with its own data folder and its own demo
login, and to a different terminal from the observer. It refuses, before any
broker call, when:

- the attached account is not in demo mode (`trade_mode` other than `0`);
- the attached account is not the expected login;
- the terminal is the stock observer installation, regardless of its
  currently selected account;
- the executor data folder matches the observer path, or is the live account
  data folder, which is refused by its folder name read from
  `NIBLIT_LIVE_ACCOUNT_MT5_DATA_FOLDER` (no default; a missing value refuses
the executor with `live_account_data_folder_not_configured`);
- the executor login matches the observer login.

The terminal-isolation and account-identity guards are covered by tests that
assert refusals occur before any broker call.

## What is proven

- A fresh install runs every database migration and stops on failure.
- Focused Cloud executor isolation/dispatch tests pass (36 tests); Core executor authority tests pass (20 tests).
- `order_check` is a read-only preflight: no Core grant, no order, no state
  change, a bounded timeout, and an audit line that names the trace.
- `order_send` requires a Core grant. Without a grant it makes no broker call.
- The executor refuses a non-demo account, an unexpected login, the stock
  installation and the live account data folder, by test, with zero broker
  calls. A test switches the account inside one terminal and proves the next
  call is refused.
- Cloud exposes the governed flatten route and refuses a close without a grant.
- Step D has run on a demo account: one 0.01 lot buy and its close, each under
  its own Core approval and lease. Both leases ended with `clean_stop`.
- A replay of a used approval returns 409.
- The executor refuses an unmapped order symbol before any terminal call.

## What is not proven

- Only one demo open/close cycle has run, on the demo account. It is not a
  repeated daily run.
- The close leg does not read an MCS view; only the open binds one.
- No live or funded order has been placed by this system.
- The receipt gap is partial. `app/trading/router.py` writes the durable
  `dispatched` row only through `receipt()`, and `receipt()` returns `False`
  when the ledger write fails. The route is already past `order_send` at that
  point, so a broker-accepted order can leave no dispatched row
  (`app/trading/router.py:700-712`). The repeat guard counts that row, so a
  second order for the same symbol inside 15 minutes is possible after such a
  failure. The order itself is still reported to the caller as dispatched.
- The UI mode read from Cloud was changed but has not been viewed in a browser.
