"""Challenge 15 CLI: Production API Server, One-Command Eval-Gated Deploy, Rollback & Metrics."""

import argparse
import json
import sys

import uvicorn

from challenges.ch15_production.gateway import MeridianAIGateway
from challenges.ch15_production.release import ReleaseManager
from challenges.ch15_production.server import BackgroundJobWorker, create_production_app
from challenges.ch15_production.shared_state import SharedStateBackend
from challenges.ch15_production.storage import ProductionStore
from challenges.ch15_production.tenant_isolation import TenantIsolatedStores


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Meridian Supply Co. - Challenge 15 Production Platform CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # serve
    p_srv = sub.add_parser("serve", help="Start Desk production API + background worker pool.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)

    # deploy (one command with eval gate)
    p_dep = sub.add_parser("deploy", help="One-command release deploy gated by Challenge 13 Eval CI.")
    p_dep.add_argument("--version", required=True)
    p_dep.add_argument("--variant", choices=["standard", "bad"], default="standard")
    p_dep.add_argument("--canary-pct", type=int, default=100)
    p_dep.add_argument("--shadow", action="store_true")
    p_dep.add_argument("--min-pass-rate", type=float, default=0.90)

    # rollback
    sub.add_parser("rollback", help="Instant one-step rollback to previous verified release.")

    # metrics / tenant cost report
    sub.add_parser("metrics", help="Print production observability dashboard & per-tenant cost report.")

    args = parser.parse_args()

    if args.command == "serve":
        store = ProductionStore()
        shared_state = SharedStateBackend(sql_store=store)
        store.shared_state = shared_state
        ts = TenantIsolatedStores(shared_store=store if store.is_shared_db else None)
        gw = MeridianAIGateway(store=store, shared_state=shared_state)
        rel = ReleaseManager(shared_store=store if store.is_shared_db else None)
        worker = BackgroundJobWorker("worker_1", store, gw, ts)
        worker.start_background_loop()
        app = create_production_app(
            store=store,
            gateway=gw,
            tenant_stores=ts,
            release_mgr=rel,
            shared_state=shared_state,
        )
        try:
            uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        finally:
            worker.stop()
        return 0

    if args.command == "deploy":
        store = ProductionStore()
        mgr = ReleaseManager(shared_store=store if store.is_shared_db else None)
        res = mgr.deploy(
            version=args.version,
            prompt_variant=args.variant,
            canary_pct=args.canary_pct,
            shadow_enabled=args.shadow,
            min_pass_rate=args.min_pass_rate,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["deployed"] else 1

    if args.command == "rollback":
        store = ProductionStore()
        mgr = ReleaseManager(shared_store=store if store.is_shared_db else None)
        print(json.dumps(mgr.rollback(), indent=2))
        return 0

    if args.command == "metrics":
        store = ProductionStore()
        print(json.dumps(store.build_observability_dashboard(), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
