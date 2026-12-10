# Step D demo runbook

Step D is the joint C4/C5 demo cycle: Cloud opens one small demo position under a
Core approval, then closes the same ticket under a second Core approval. It has
not run yet because the separate executor installation/data folder has not been created and signed in to the expected demo account.

This page names every variable and the exact start order. Do not paste secrets
into a file that is tracked by git.

## 1. Two terminals, two data folders

The executor terminal and the observer terminal must be separate installs with
separate data folders and separate logins.

The stock installation at
`C:\Program Files\MetaTrader 5` is the observer and is never an executor,
even if its active account reports demo mode. The executor must use a separate
supported installation directory and its own verified data folder.

| Variable | Value |
| --- | --- |
| `NIBLIT_EXECUTOR_MT5_TERMINAL_PATH` | full path to `terminal64.exe` in the separate executor installation directory |
| `NIBLIT_EXECUTOR_MT5_DATA_PATH` | exact normal-mode data folder created for that installation |
| `NIBLIT_EXECUTOR_MT5_EXPECTED_LOGIN` | the demo account login the executor must find |
| `NIBLIT_EXECUTOR_MT5_EXPECTED_SERVER` | the demo broker server name the executor must find |
| `NIBLIT_LIVE_MT5_DATA_PATH` | exact live-account data-folder path; executor startup refuses this path |
| `NIBLIT_OBSERVER_MT5_TERMINAL_PATH` | full path to the observer `terminal64.exe` |
| `NIBLIT_OBSERVER_MT5_DATA_PATH` | the observer data folder |
| `NIBLIT_OBSERVER_MT5_EXPECTED_LOGIN` | the observer account login |

The executor refuses to start when:

- the attached account `trade_mode` is not `0` (demo);
- the attached account login is not `NIBLIT_EXECUTOR_MT5_EXPECTED_LOGIN`;
- the attached account server is not `NIBLIT_EXECUTOR_MT5_EXPECTED_SERVER`;
- the executor path is the stock observer installation;
- the executor data folder matches the observer data folder, or is the live
account data folder, which is refused by its folder name.

These checks are performed before any broker order call; account and terminal
identity are verified again on every attach before `order_check` or `order_send`.

## 1A. MT5 process and data-folder isolation

The already-running Exness terminal is the observer. Leave its process, account,
installation and data folder unchanged. Cloud must attach only to a separate
executor process with a separately verified data folder and the operator-signed-in
demo login. Do not enumerate saved accounts or read, copy, decrypt or edit MT5's
private account store. The identity report is limited to the active executor
account's login, server and trade_mode.

**The D: executor copy is intentionally stopped.** Its previous startup attempt
failed to bind the MT5 MCP listener at 127.0.0.1:22346 because that port was
already owned by the running observer. Do not revive that copy or reuse its
data folder; resolve the listener design in a separately reviewed change.

MetaQuotes' documented launch contract matters here: two terminal copies cannot
run from the same installation directory. Normal-mode data folders are derived
from the installation path and user profile; /portable stores data in the
installation directory and does not accept an arbitrary data-folder argument.
Therefore, launching the exact same installed path twice is not an acceptable
isolation strategy. A second supported installation directory (same MT5 program
and build, separate path and data folder) is required before executor launch.
Riyaad must sign in manually in that isolated executor terminal; no password is
to be supplied to Niblit or ChatGPT. If that separate supported instance is not
available, stop before identity attachment and report the manual setup required.

The observer's data-folder path is a hard refusal for the executor. The live
account data folder is refused by its folder name. That name is read from
`NIBLIT_LIVE_ACCOUNT_MT5_DATA_FOLDER` in the Cloud process environment. There
is no default and no copy in the code. When the variable is missing or empty,
the executor refuses with `live_account_data_folder_not_configured` and names
the variable, before it touches a terminal.

## 2. Service identity

Cloud reads the demo mode and readiness from its own executor. Cloud calls Core
for approval consumption and for the execution lease.

| Variable | Where | Purpose |
| --- | --- | --- |
| `NIBLIT_TRADING_SERVICE_TOKEN` | Cloud environment and Core environment | the token Core and Cloud use for `/trading` control routes (at least 32 characters) |
| `NIBLIT_CONTROL_API_TOKEN` | Core environment | the operator identity that may mint an approval (at least 32 characters) |
| `NIBLIT_CORE_DESK_URL` | Cloud environment | `http://127.0.0.1:8801` |
| `NIBLIT_CORE_DESK_TOKEN` | Cloud environment | the Cloud-to-Core demo status token (at least 32 characters) |
| `NIBLIT_CLOUD_EXECUTOR_TOKEN` | Core environment and Cloud environment | the dedicated Cloud executor identity on `/v1/executor` |
| `NIBLIT_EXNESS_DEMO_PROFILE` | Cloud environment | path to the Core demo profile JSON used by readiness |
| `NIBLIT_CLOUD_SERVER_URL` | Core environment | `http://127.0.0.1:8791` |
| `NIBLIT_CORE_URL` | the Step D script | `http://127.0.0.1:8801` |
| `NIBLIT_MCS_BASE_URL` | Cloud environment | MCS base URL, default `http://127.0.0.1:8798` |
| `NIBLIT_MCS_MAX_VIEW_AGE_SECONDS` | Cloud environment | maximum view age, default `300` |
| `NIBLIT_MCS_SYMBOL_MAP` | Cloud environment | explicit order-symbol to analysis-symbol pairs, empty by default |
| `NIBLIT_MAX_ORDERS_PER_SYMBOL` | Cloud environment | accepted orders per broker symbol in the window, default `1`. Only a value of `1` or more is accepted; a lower value is refused as an invalid configuration |
| `NIBLIT_REPEAT_WINDOW_SECONDS` | Cloud environment | repeat window in seconds, default `900`. Only `900` or more is accepted; a lower value is refused as an invalid configuration. A larger value makes the guard tighter |
| `NIBLIT_LIVE_ACCOUNT_MT5_DATA_FOLDER` | Cloud environment | the live account's MT5 data folder name that the executor must refuse. No default; the executor refuses to start when it is missing |

Set them in the environment of each process, or in the untracked
`niblit-cloud-server/.env` file that the Cloud start script loads. Core reads
its own process environment. A variable set only in the shell that starts the
script is not visible to Cloud or Core.

## 2A. Repeat-order guard

Before the terminal attach, Cloud counts the orders this executor itself had
accepted for the same broker symbol inside the repeat window. At or above the
maximum, it refuses with `executor_repeat_refused` and names the symbol, the
window, the count and the earliest counted order ticket.

The count comes from the durable governed audit ledger. Only rows with action
`trading.demo.dispatch` and result `dispatched` count. A request, a refusal and
the close leg write no such row, so they never count. The ledger is reloaded
when Cloud starts, so the count survives a Cloud restart. If that ledger is not
writable, Cloud cannot start the governed engine and the dispatch path fails
closed.

The settings can only make the guard tighter, never looser. A value of
`NIBLIT_MAX_ORDERS_PER_SYMBOL` below `1`, or a value of
`NIBLIT_REPEAT_WINDOW_SECONDS` below `900`, is refused as an invalid
configuration with `executor_repeat_guard_misconfigured`: no order is sent and
the refusal names the variable. The window is counted from the row timestamp in
UTC.

## 2B. The MCS port (moved on 2026-12-09)

The MCS view service listens on `127.0.0.1:8798`. Port `8797` belongs to the
Local Model MCP, which refuses to start while another process holds it. The
Cloud default and the dev-server proxy both name `8798`.

Known facts about the `8798` instance:

- `GET /mcs/health` returns `200` with `order_path: false`.
- `GET /health` returns `503` with `{"status": "degraded", "api_ready": true,
  "inference_ready": false, "reason": "default_model_unavailable"}` when the
  configured default model does not resolve to a registered model. That was the
  answer on 2026-12-10. It returns `200` only when at least one model is
  registered and the configured default model is one of them. Its own memory
  runtime also reports `degraded` with `pgvector_not_configured`. None of this
  blocks an MCS read; `/mcs/health` returned `200` on the same check.
- llama.cpp on `61096` is healthy.
- The service keeps its state in process. A restart loses that state.

## 3. Start order

Cloud is the only broker executor. Core owns approval consumption and
execution leases; the MT5 adapter is the observer-side read-only bridge.

Use the validated runtime supervisor so service identity and dependency order
are recorded:

1. `scripts/niblit-runtime.ps1 start cloud` — Cloud on 8791.
2. `scripts/niblit-runtime.ps1 start lean` — analysis on 8792.
3. `scripts/niblit-runtime.ps1 start lean_trading_runtime` — paper trading on 8100.
4. `scripts/niblit-runtime.ps1 start core` — Core on 8801.
5. After Core is healthy, `scripts/Start-Niblit-MT5-Adapter.ps1` — observer-side
   read-only adapter on 8793.
6. Confirm each health endpoint returns HTTP 200. Confirm the Cloud-to-Core
   executor lease acquire/release contract over HTTP before any demo cycle.

Postgres/pgvector must also be reachable for full memory health. Cloud can report
API/inference ready while its memory runtime remains degraded; do not treat that
as full platform readiness.

Sign in to the demo account in the separate executor terminal and leave it
running. The stock installation is never the executor, whatever account it
shows.

The MCS view service must also be up on `NIBLIT_MCS_BASE_URL` before a cycle.
Cloud reads `POST /mcs/view` itself and will not send an order without a fresh
view of the order's own symbol and timeframe. A down MCS is a refusal
(`executor_view_unavailable`), not a warning.

## 1B. MCS symbol map

The executor broker and the observer terminal use different symbol names for
the same market. The map is explicit, in config, and empty by default:

```
NIBLIT_MCS_SYMBOL_MAP=EURUSDm:EURUSD,US500m:US500
```

Format: `ORDER:ANALYSIS` pairs, comma separated. The left name is the order
symbol on the executor terminal. The right name is the symbol Cloud asks MCS
for. The lookup is exact. There is no suffix rule, no case folding and no
guessing. An order symbol with no entry is refused with
`executor_view_symbol_unmapped` before the terminal is attached.

The two pairs above are the current known mapping on this machine. The map is
the operator's to extend when a new symbol is traded. The MCS read must use a
name the observer terminal has.

## 4. Commands

Identity only. This attaches to the configured separate normal-mode executor
terminal, reports its active login, server and `trade_mode`, and confirms the
executor and observer use different installations and data folders. It places
no order.

```
python scripts/step_d_demo_cycle.py identity
```

The demo cycle. This is the one run. It opens 0.01 lot on the demo account and
closes the same ticket. Both legs carry one trace each and go through the same
governed contract.

```
python scripts/step_d_demo_cycle.py cycle --symbol EURUSD --side buy --volume 0.01 --timeframe 1m
```

The script takes a Core approval, then asks Cloud to bind one fresh MCS view to
that approval (`POST /trading/governed/evidence`), then calls Cloud dispatch with
the returned `action_digest`. The digest joins Core's approval binding digest
with the ticket, `as_of_bar_close`, the invalidation price and the confidence
band. A second read at dispatch time must match all four. A changed bar close,
a changed invalidation price or a changed confidence band is refused as
`approval_digest_mismatch`. A missing invalidation price is bound as null, which
is stable across reads.

The open approval binds the exact price the operator ticket carries. Cloud
accepts that price only when it is inside the order's own deviation of the live
tick; the broker still applies that deviation. A price further away is refused
as `order_price_out_of_range`. This keeps the approved price and the built
request equal, so Core's digest check passes.
Use a short timeframe (`1m`) so the last closed bar is inside the 300 second
view age.

The cycle refuses a new open while any position is open, before it asks for an
approval (`open_position_exists`). The close tries twice, each with a fresh
approval, and retries only `approval_digest_mismatch`.

The close never refuses because a market view is missing, stale or unmapped.
Closing reduces risk, so a missing view must not block it. The close reads one
view, best effort, with a 5 second timeout, and writes what it saw on the
flatten row: the view id, the correlation id, the bar close and whether it was
fresh. If the read fails, the row says so with the reason.

Exit codes:

| Code | Meaning |
| --- | --- |
| `0` | The open and the close both landed. |
| `1` | A refusal named in the JSON output, for example `approval_digest_mismatch`. |
| `2` | `identity`: a terminal identity variable is not set. |
| `3` | The executor terminal refused the attach. |
| `5` | A position was already open, so no open was sent (`open_position_exists`). |
| `6` | The close failed and the position is STILL OPEN. The printed block names the ticket, symbol and volume. |

## 5. What is proven and what is not

Proven: the terminal guards refuse a funded `trade_mode`, an unexpected login,
the stock installation whatever account it shows, and the live account data
folder, with zero broker calls. A test also switches the account inside one
terminal and proves the next call is refused. The read-only `order_check`
preflight needs no grant. A gated `order_send` without a grant makes no broker
call.

Proven for the MCS view gate: the five refusal codes (`executor_view_unavailable`,
`executor_view_refused`, `executor_view_stale`, `executor_view_mismatch`,
`executor_view_symbol_unmapped`) are raised before the terminal is attached, a
changed view changes the digest and is refused, and a replayed approval returns
409. An unmapped order symbol is refused before the terminal.

Proven for the repeat guard: a first order passes, a second order on the same
symbol inside the window is refused before the terminal, after the window it
passes, a different symbol passes, the limit honours the configured maximum,
and `0` disables the limit.

Proven for the demo path: the demo cycle ran end to end twice on 2026-12-09. It
opened one 0.01 lot EURUSDm buy with an MCS view bound into the approval digest,
then closed the same position under a second Core approval. Both leases ended
with `clean_stop`, and the Cloud receipt and audit row carry the MCS trace id,
the Cloud trace id, the bar close, invalidation price, confidence band and MCS
base URL. The MCS trace id is the real `mcs-…` value that `/mcs/view`
returned; the Cloud trace id has its own key.

- Trace `stepd-cycle-58851402cd8a4a83a0fb597cd2575514`: order `652885293`, close
deal `581408891`, flat. The first close was refused `approval_digest_mismatch`
because the tick moved; the script exited `1` and the close needed a retry that
the script did not have yet.
- Trace `stepd-cycle-0931c726d370400b9ec386bd26334a4c`: order `652962481`, close
deal `581469954`, flat, net `-0.06`, close passed on the first attempt, exit `0`.

## 6. Known gap: Core dispatch proxy fields

Core's dispatch proxy drops `action_digest` and `timeframe`, so Core's own
dispatch audit row is missing when the Step D script calls Cloud dispatch
directly. The defect is in the Core worktree's `modules/trading_control_api.py`,
in the payload built by `governed_dispatch`. The next pass must add those two
fields to that payload and send the dispatch through Core again. Do not fix it
in the Cloud repository.

Proven: a cycle runs whenever the executor terminal is signed in to the demo
account and MCS answers at `NIBLIT_MCS_BASE_URL`. MCS must be up before the
order can be sent.
