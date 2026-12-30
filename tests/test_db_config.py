"""
Guardas de ``DBConfig`` (sin base de datos): fuera de la máquina o de la red de Docker, la conexión
debe verificar el certificado del servidor.
"""

from __future__ import annotations

import pytest

from database.connection import DBConfig

RDS = "risk.abc123.eu-west-1.rds.amazonaws.com"


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "postgres", "/var/run/postgresql"])
def test_local_hosts_accept_any_sslmode(host):
    assert DBConfig(host=host, sslmode="disable").host == host


@pytest.mark.parametrize("sslmode", ["disable", "prefer", "require"])
def test_remote_host_requires_certificate_verification(sslmode):
    with pytest.raises(ValueError, match="verify-full"):
        DBConfig(host=RDS, sslmode=sslmode)


@pytest.mark.parametrize("sslmode", ["verify-full", "verify-ca"])
def test_remote_host_with_verification_is_accepted(sslmode):
    assert DBConfig(host=RDS, sslmode=sslmode).sslmode == sslmode
