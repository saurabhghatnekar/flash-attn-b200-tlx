"""Thin Modal CLI launcher that honors standard SSL_CERT_FILE when behind an HTTPS proxy.

grpclib and modal._utils.http_utils pass `cafile=certifi.where()`, ignoring the
standard `SSL_CERT_FILE` environment variable exported by HTTPS proxies. This
wrapper keeps full TLS verification and proxy routing active while pointing
`certifi.where()` at `SSL_CERT_FILE` when present.
"""

import os
import sys

ca = os.environ.get("SSL_CERT_FILE")
if ca and os.path.exists(ca):
    import certifi

    certifi.where = lambda: ca

from modal.__main__ import main

if __name__ == "__main__":
    sys.argv[0] = "modal"
    main()
