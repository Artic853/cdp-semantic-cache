"""Opt-in use of the OS certificate store.

Model downloads fail with CERTIFICATE_VERIFY_FAILED on machines behind a TLS
-inspecting proxy (corporate networks, some consumer antivirus). Those setups
install their root CA into the OS trust store, but Python's bundled certifi
list never sees it. `truststore` points Python at the OS store instead.

Best-effort and idempotent: if truststore is absent or injection fails, the
default SSL behaviour is left alone rather than raising.
"""

from __future__ import annotations

_INJECTED = False


def use_system_certs() -> bool:
    """Route Python's TLS verification through the OS trust store."""
    global _INJECTED
    if _INJECTED:
        return True
    try:
        import truststore

        truststore.inject_into_ssl()
        _INJECTED = True
        return True
    except Exception:
        return False
