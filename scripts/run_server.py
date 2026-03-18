#!/usr/bin/env python3
"""Launch the probe-runner server."""

import os
import uvicorn


def main():
    host = os.environ.get("PROBE_RUNNER_HOST", "0.0.0.0")
    port = int(os.environ.get("PROBE_RUNNER_PORT", "8001"))

    uvicorn.run(
        "src.api:app",
        host=host,
        port=port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
