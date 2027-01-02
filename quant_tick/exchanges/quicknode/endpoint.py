"""Authenticate QuickNode RPC calls only at a credential-free provider URL."""

import os
import re

from django.core.exceptions import ImproperlyConfigured


def rpc_endpoint(network, *, optional=False):
    prefix = f"QUICKNODE_{network}"
    url = os.environ.get(f"{prefix}_URL", "").strip()
    token = os.environ.get(f"{prefix}_TOKEN", "").strip()
    if optional and not (url or token):
        return None

    path = "/"
    if network == "HYPERCORE":
        # The Hyperliquid dashboard exposes several routes on one endpoint.
        url = re.sub(r"/(?:evm|info|nanoreth|hypercore)/?$", "", url)
        path = "/hypercore"
    if not re.fullmatch(r"https://(?:[a-zA-Z0-9-]+\.)+quiknode\.pro/?", url):
        raise ImproperlyConfigured(
            f"Set {prefix}_URL to the QuickNode HTTPS base URL without the token"
        )
    if not re.fullmatch(r"[!-~]+", token):
        raise ImproperlyConfigured(f"Set {prefix}_TOKEN to the QuickNode auth token")
    return url.rstrip("/") + path, {"x-token": token}
