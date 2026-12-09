"""NxZenAI Industrial Suite, hosted inside the NxZenAI backend process.

See host.py: the suite gateway (portal.py) is mounted at /industrial-suite and
its six product applications run in-process; nothing binds another port.
"""
from .host import mount_industrial_suite

__all__ = ["mount_industrial_suite"]
