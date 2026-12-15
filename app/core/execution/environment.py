"""Environment for user-code child processes (notebook kernels, Python Lab runs)."""
import os

# In-process secrets of the integrated Industrial Suite (industrial/server/core/config.py). The
# Industrial product code reads them from os.environ, so they must not reach user-executed code.
CHILD_PROCESS_EXCLUDED_ENV = ("NXZENAI_GATEWAY_SIGNING_KEY", "NXZENAI_INTEGRATION_KEY")


def child_process_env() -> dict[str, str]:
    """A copy of this process's environment without the excluded secrets."""
    return {k: v for k, v in os.environ.items() if k not in CHILD_PROCESS_EXCLUDED_ENV}
