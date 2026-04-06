"""
rsu/rsu_broadcaster.py — Receives VehicleState from MEC WebSocket and re-broadcasts
via UDP multicast to all vehicles on the local network.
Compatible with websockets >= 11 and >= 16.
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import asyncio
import json
import socket
import struct
import threading
import time

import websockets

from shared.config import (
    MEC_WS_URL,
    RSU_MULTICAST_IP,
    RSU_MULTICAST_PORT,
)
from shared.logger import get_logger

log = get_logger("rsu_broadcaster")

# Shared timestamp of last received MEC message (read by health_monitor)
last_mec_message_time: float = 0.0
_lock = threading.Lock()


def _make_udp_socket() -> socket.socket:
    """Create and configure a UDP multicast sender socket."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    return sock


async def _broadcast_loop() -> None:
    """Connect to MEC WebSocket, receive VehicleState list, rebroadcast via UDP."""
    global last_mec_message_time
    udp_sock = _make_udp_socket()
    log.info(f"RSU UDP multicast → {RSU_MULTICAST_IP}:{RSU_MULTICAST_PORT}")

    while True:
        try:
            log.info(f"Connecting to MEC at {MEC_WS_URL} …")
            async with websockets.connect(
                MEC_WS_URL,
                ping_interval=5,
                ping_timeout=10,
                close_timeout=5,
            ) as ws:
                log.info("RSU connected to MEC WebSocket")
                async for raw_msg in ws:
                    try:
                        data = raw_msg if isinstance(raw_msg, bytes) else raw_msg.encode()
                        udp_sock.sendto(data, (RSU_MULTICAST_IP, RSU_MULTICAST_PORT))
                        with _lock:
                            last_mec_message_time = time.time()
                    except OSError as exc:
                        log.warning(f"UDP send error: {exc}")

        except (websockets.exceptions.ConnectionClosedError,
                websockets.exceptions.ConnectionClosedOK,
                ConnectionRefusedError,
                OSError) as exc:
            log.warning(f"MEC connection lost ({type(exc).__name__}: {exc}) — retrying in 2 s")
            await asyncio.sleep(2.0)
        except Exception as exc:
            log.error(f"Unexpected RSU error: {exc} — retrying in 3 s")
            await asyncio.sleep(3.0)


def run() -> None:
    """Entry point: run the RSU broadcast loop."""
    try:
        asyncio.run(_broadcast_loop())
    except KeyboardInterrupt:
        log.info("RSU broadcaster stopped")


if __name__ == "__main__":
    run()
