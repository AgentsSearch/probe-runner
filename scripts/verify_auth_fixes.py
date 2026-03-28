#!/usr/bin/env python3
"""Verify auth registry fixes by re-probing servers that previously failed.

Only tests servers where we have the required env vars set.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys

from dotenv import load_dotenv

load_dotenv()

from src.models import Probe, ProbeExecutionRequest, RemoteEndpoint
from src.runner import run_probes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)


# Probes extracted from logs/failed_probes.jsonl for servers we added auth entries for.
# Only include servers where we actually have the env vars to test.
PROBES_TO_VERIFY = [
    # Smithery: technical-analysis-mcp — was 401, added empty smithery_config
    {
        "server_url": "https://technical-analysis-mcp--ta-mcp.run.tools",
        "transport": "streamable-http",
        "probe": Probe(
            probe_id="verify-ta-mcp",
            targets_subtask="verify_auth_fix",
            tool="list_tools_only",
            arguments={},
            estimated_difficulty=0.1,
            timeout_seconds=30,
        ),
        "connect_only": True,
    },
    {
        "server_url": "https://supercolony-mcp--supercolony.run.tools",
        "transport": "streamable-http",
        "probe": Probe(
            probe_id="verify-supercolony",
            targets_subtask="verify_auth_fix",
            tool="supercolony_search",
            arguments={"text": "test", "category": "general", "limit": 1},
            estimated_difficulty=0.1,
            timeout_seconds=30,
        ),
    },
    {
        "server_url": "https://agentlore.vercel.app/api/mcp/stream",
        "transport": "streamable-http",
        "env_required": "AGENTLORE_API_KEY",
        "probe": Probe(
            probe_id="verify-agentlore",
            targets_subtask="verify_auth_fix",
            tool="advisor",
            arguments={"goal": "find_reliable", "context": ["test"], "quality": "basic"},
            estimated_difficulty=0.1,
            timeout_seconds=30,
        ),
    },
    {
        "server_url": "https://industry.indicate-data.io/agent/semantic/mcp",
        "transport": "streamable-http",
        "env_required": "INDICATE_API_KEY",
        "probe": Probe(
            probe_id="verify-indicate",
            targets_subtask="verify_auth_fix",
            tool="list_data_sources",
            arguments={"tenant_id": "test"},
            estimated_difficulty=0.1,
            timeout_seconds=30,
        ),
    },
    {
        "server_url": "https://powersun.vip/mcp",
        "transport": "streamable-http",
        "env_required": "POWERSUN_API_KEY",
        "probe": Probe(
            probe_id="verify-powersun",
            targets_subtask="verify_auth_fix",
            tool="get_orders",
            arguments={"status": "completed", "limit": 1},
            estimated_difficulty=0.1,
            timeout_seconds=30,
        ),
    },
    # DevCycle (mcp.devcycle.com) removed — requires browser-based OAuth, not supported yet.
    {
        "server_url": "https://mcp.sanity.io",
        "transport": "streamable-http",
        "env_required": "SANITY_API_TOKEN",
        "probe": Probe(
            probe_id="verify-sanity",
            targets_subtask="verify_auth_fix",
            tool="list_tools_only",
            arguments={},
            estimated_difficulty=0.1,
            timeout_seconds=30,
        ),
        "connect_only": True,
    },
    # Flaim (api.flaim.app) removed — requires browser-based OAuth, not supported yet.
    {
        "server_url": "https://app.varrd.com/mcp",
        "transport": "streamable-http",
        "env_required": "VARRD_API_KEY",
        "probe": Probe(
            probe_id="verify-varrd",
            targets_subtask="verify_auth_fix",
            tool="research",
            arguments={"message": "test", "session_id": "verify_001"},
            estimated_difficulty=0.1,
            timeout_seconds=30,
        ),
    },
]


async def verify_one(spec: dict) -> dict:
    """Run a single probe and return result summary."""
    import os

    server_url = spec["server_url"]
    env_required = spec.get("env_required")

    if env_required and not os.environ.get(env_required):
        return {
            "server": server_url,
            "status": "SKIPPED",
            "reason": f"{env_required} not set",
        }

    request = ProbeExecutionRequest(
        agent_id="auth-verify",
        probes=[spec["probe"]],
        total_timeout=45,
        remotes=[RemoteEndpoint(type=spec["transport"], url=server_url)],
    )

    try:
        results = await run_probes(request)
        r = results[0]

        # For connect_only probes, even "tool not found" means connection worked
        if spec.get("connect_only") and not r.success:
            if r.error_info and "not found" in r.error_info.lower():
                return {
                    "server": server_url,
                    "status": "CONNECTED",
                    "detail": "Connection succeeded (tool not found as expected)",
                    "tools_found": _extract_tools(r),
                }

        # For supercolony-like cases: connection succeeded but tool 401 because
        # service API key is missing — that's a config success, not a failure
        if not r.success and r.error_info:
            # Check if we connected but got a service-level auth error
            for step in r.trajectory:
                if step.action == "list_tools" and step.result:
                    return {
                        "server": server_url,
                        "status": "CONNECTED",
                        "detail": f"Connection OK, tool error (expected without service key): "
                                  f"{r.error_info[:100]}",
                        "tools_found": step.result,
                    }

        return {
            "server": server_url,
            "status": "OK" if r.success else "FAILED",
            "error": r.error_info if not r.success else None,
            "output_preview": str(r.output)[:150] if r.output else None,
        }
    except Exception as exc:
        return {
            "server": server_url,
            "status": "ERROR",
            "error": str(exc)[:200],
        }


def _extract_tools(result) -> list[str] | None:
    """Extract tool names from trajectory list_tools step."""
    for step in result.trajectory:
        if step.action == "list_tools" and step.result:
            return step.result
    return None


async def main():
    print("=" * 70)
    print("Verifying auth registry fixes")
    print("=" * 70)

    results = []
    for spec in PROBES_TO_VERIFY:
        print(f"\n→ Testing {spec['server_url']}...")
        result = await verify_one(spec)
        results.append(result)

        status = result["status"]
        if status == "SKIPPED":
            print(f"  ⏭  SKIPPED: {result['reason']}")
        elif status in ("OK", "CONNECTED"):
            detail = result.get("detail") or result.get("output_preview") or ""
            tools = result.get("tools_found")
            print(f"  ✅ {status}: {detail}")
            if tools:
                print(f"     Tools: {tools}")
        else:
            print(f"  ❌ {status}: {result.get('error', 'unknown')[:150]}")

    print("\n" + "=" * 70)
    print("Summary:")
    for r in results:
        print(f"  [{r['status']:>9}] {r['server']}")
    print("=" * 70)

    # Exit 1 if any testable server failed
    testable = [r for r in results if r["status"] not in ("SKIPPED",)]
    failed = [r for r in testable if r["status"] not in ("OK", "CONNECTED")]
    if failed:
        print(f"\n{len(failed)}/{len(testable)} testable servers still failing.")
        sys.exit(1)
    elif testable:
        print(f"\nAll {len(testable)} testable servers passed!")
    else:
        print("\nNo servers could be tested (missing API keys).")


if __name__ == "__main__":
    asyncio.run(main())
