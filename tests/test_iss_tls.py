import ssl
import sys

import pytest
import requests

from moexutils.iss import make_session


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native trust")
def test_default_uses_verified_windows_context():
    with make_session() as session:
        adapter = session.get_adapter("https://")
        request = requests.Request("GET", "https://iss.moex.com/iss/engines.json").prepare()
        _, pool = adapter.build_connection_pool_key_attributes(request, True)
        context = pool["ssl_context"]
        assert context is adapter._system_context
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname
        assert session.verify is True


def test_explicit_ca_bundle_is_not_replaced(tmp_path):
    bundle = tmp_path / "ca.pem"
    bundle.write_text("test fixture")
    with make_session() as session:
        adapter = session.get_adapter("https://")
        request = requests.Request("GET", "https://iss.moex.com/iss/engines.json").prepare()
        _, pool = adapter.build_connection_pool_key_attributes(request, str(bundle))
        assert pool["ca_certs"] == str(bundle)
        assert "ssl_context" not in pool
        assert pool["cert_reqs"] == "CERT_REQUIRED"
