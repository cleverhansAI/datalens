from __future__ import annotations

import socket

import pytest

from datalens.launcher import DEFAULT_PORT, HOST, _choose_port, _port_available


def test_default_port_is_preferred_when_free() -> None:
    if not _port_available(DEFAULT_PORT):
        pytest.skip("Port 8000 is already in use")
    assert _choose_port(None) == DEFAULT_PORT


def test_busy_default_port_falls_back_to_a_free_port() -> None:
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        holder.bind((HOST, DEFAULT_PORT))
        holder.listen(1)
    except OSError:
        holder.close()
        pytest.skip("Port 8000 is already in use")
    try:
        chosen = _choose_port(None)
        assert chosen != DEFAULT_PORT
        assert _port_available(chosen)
    finally:
        holder.close()


def test_explicit_busy_port_raises() -> None:
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.bind((HOST, 0))
    holder.listen(1)
    port = int(holder.getsockname()[1])
    try:
        with pytest.raises(SystemExit, match=f"Port {port} is already in use"):
            _choose_port(port)
    finally:
        holder.close()
