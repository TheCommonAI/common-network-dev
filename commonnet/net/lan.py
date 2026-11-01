"""LAN mode: find the other nodes on this network without a tunnel, a seed or the internet.

A node on a LAN multicasts its own signed record on a fixed group and port, once every few seconds. Every node on the
same network listens and hands each datagram to PeerTable.merge, the same check gossip uses: the signature must verify,
the record must belong to this network, and it must be recent and newer than what the table holds. Nothing else is
trusted on the wire, so a stranger on the LAN can add nothing but a record that verifies.

Multicast stays on the LAN: TTL 1, sent from the LAN address the node was given (or detected).
"""
from __future__ import annotations

import json
import socket
import struct
import threading

GROUP = "239.255.61.9"       # administratively scoped: used by nothing else in this project
PORT = 7490
ANNOUNCE_SECONDS = 5.0
MAX_DATAGRAM = 64 * 1024


def lan_address(override: str | None = None) -> str:
    """The IPv4 address this machine uses on its LAN: the one the default route leaves by. No packet is sent."""
    if override:
        return override
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("203.0.113.1", 9))   # TEST-NET-3: connect() on UDP only picks the interface, it sends nothing
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class LanBeacon:
    """Announces this node's record (when `self_record` is given) and merges every verified record it hears."""

    def __init__(self, table, address: str, *, self_record=None, group: str = GROUP, port: int = PORT,
                 interval: float = ANNOUNCE_SECONDS):
        self.table, self.address, self.group, self.port = table, address, group, port
        self.self_record, self.interval = self_record, interval
        self.heard = 0          # records that verified and were merged
        self._stop = threading.Event()
        self._sock = None
        self._threads: list[threading.Thread] = []

    def _socket(self) -> socket.socket:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        s.bind(("", self.port))
        join = struct.pack("4s4s", socket.inet_aton(self.group), socket.inet_aton(self.address))
        s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, join)
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(self.address))
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
        s.settimeout(1.0)
        return s

    def start(self) -> "LanBeacon":
        self._sock = self._socket()
        self._spawn(self._listen, "lan-listen")
        if self.self_record is not None:
            self._spawn(self._announce, "lan-announce")
        return self

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=3)
        if self._sock is not None:
            self._sock.close()

    def _spawn(self, target, name: str) -> None:
        t = threading.Thread(target=target, name=name, daemon=True)
        t.start()
        self._threads.append(t)

    def _listen(self) -> None:
        while not self._stop.is_set():
            try:
                data, _ = self._sock.recvfrom(MAX_DATAGRAM)
            except socket.timeout:
                continue
            except OSError:
                return
            try:
                record = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                continue
            if isinstance(record, dict) and self.table.merge(record):
                self.heard += 1

    def _announce(self) -> None:
        while not self._stop.is_set():
            try:
                record = self.self_record()
                if record:
                    payload = json.dumps(record, separators=(",", ":")).encode("utf-8")
                    if len(payload) <= MAX_DATAGRAM:
                        self._sock.sendto(payload, (self.group, self.port))
            except OSError:
                pass   # no route or interface down: try again next round
            self._stop.wait(self.interval)
