from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import os
from temporalio import activity, workflow
from temporalio.client import Client
from temporalio.common import RetryPolicy
from temporalio.worker import Worker

DEFAULT_TEMPORAL_TARGET = "127.0.0.1:7233"
DEFAULT_TASK_QUEUE = "niblit-aios-tasks"


@dataclass(frozen=True)
class NiblitWorkflowInput:
    symbol: str
    query: str
    proposed_notional_usd: float = 100.0
    max_notional_usd: float = 1000.0
    trading_backend: str = "paper"


@dataclass(frozen=True)
class NiblitWorkflowOutput:
    symbol: str
    market_signal: str
    research_summary: str
    risk_approved: bool
    trading_backend: str


@activity.defn
async def analyse_market_activity(symbol: str) -> str:
    clean_sym = (symbol or "UNKNOWN").strip().upper()
    return f"paper_signal:neutral:{clean_sym}"


@activity.defn
async def governed_research_activity(query: str) -> str:
    clean_q = (query or "").strip()
    return f"governed_evidence_digest:len={len(clean_q)}"


@activity.defn
async def evaluate_risk_gate_activity(
    proposed_notional_usd: float, max_notional_usd: float, trading_backend: str
) -> bool:
    backend = (trading_backend or "paper").strip().lower()
    if backend != "paper":
        return False
    return 0.0 <= float(proposed_notional_usd) <= float(max_notional_usd)


@workflow.defn
class NiblitGovernedPipelineWorkflow:
    @workflow.run
    async def run(self, inp: NiblitWorkflowInput) -> NiblitWorkflowOutput:
        policy = RetryPolicy(maximum_attempts=3)
        timeout = timedelta(seconds=30)
        signal = await workflow.execute_activity(
            analyse_market_activity,
            inp.symbol,
            start_to_close_timeout=timeout,
            retry_policy=policy,
        )
        research = await workflow.execute_activity(
            governed_research_activity,
            inp.query,
            start_to_close_timeout=timeout,
            retry_policy=policy,
        )
        approved = await workflow.execute_activity(
            evaluate_risk_gate_activity,
            args=[inp.proposed_notional_usd, inp.max_notional_usd, inp.trading_backend],
            start_to_close_timeout=timeout,
            retry_policy=policy,
        )
        return NiblitWorkflowOutput(
            symbol=inp.symbol,
            market_signal=signal,
            research_summary=research,
            risk_approved=bool(approved),
            trading_backend=inp.trading_backend,
        )


async def connect_temporal_client(
    target: str | None = None, namespace: str = "default"
) -> Client:
    endpoint = (target or os.getenv("NIBLIT_TEMPORAL_TARGET") or DEFAULT_TEMPORAL_TARGET).strip()
    return await Client.connect(endpoint, namespace=namespace)


async def run_worker(
    target: str | None = None,
    namespace: str = "default",
    task_queue: str = DEFAULT_TASK_QUEUE,
) -> None:
    client = await connect_temporal_client(target=target, namespace=namespace)
    worker = Worker(
        client,
        task_queue=task_queue,
        workflows=[NiblitGovernedPipelineWorkflow],
        activities=[
            analyse_market_activity,
            governed_research_activity,
            evaluate_risk_gate_activity,
        ],
    )
    await worker.run()
