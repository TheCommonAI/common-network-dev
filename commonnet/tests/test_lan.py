"""LAN discovery: a beacon announces its record on the multicast group and merges what the group carries, and only that."""
import socket
import threading
import time
import unittest

from commonnet.net import lan


def free_udp_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class RecordingTable:
    """Stands in for PeerTable: merge() keeps whatever it is given and reports success."""

    def __init__(self):
        self.records = []
        self.seen = threading.Event()

    def merge(self, record) -> bool:
        self.records.append(record)
        self.seen.set()
        return True


class LanTests(unittest.TestCase):
    def setUp(self):
        self.port = free_udp_port()
        self.address = lan.lan_address()
        self.beacons = []

    def tearDown(self):
        for b in self.beacons:
            b.stop()

    def test_lan_address_is_an_ipv4_address(self):
        ip = lan.lan_address()
        socket.inet_aton(ip)   # raises if it is not dotted IPv4
        self.assertEqual(lan.lan_address("192.168.5.7"), "192.168.5.7")

    def test_a_listener_merges_the_record_an_announcer_sends(self):
        record = {"v": 1, "peer": "p1", "url": "https://192.168.0.9:7471", "seq": 1}
        listener_table = RecordingTable()
        listener = lan.LanBeacon(listener_table, self.address, port=self.port).start()
        self.beacons.append(listener)
        announcer = lan.LanBeacon(RecordingTable(), self.address, port=self.port, self_record=lambda: record,
                                  interval=0.1).start()
        self.beacons.append(announcer)
        self.assertTrue(listener_table.seen.wait(timeout=10), "no record reached the listener")
        self.assertEqual(listener_table.records[0], record)
        self.assertGreaterEqual(listener.heard, 1)

    def test_garbage_and_non_objects_are_never_merged(self):
        table = RecordingTable()
        listener = lan.LanBeacon(table, self.address, port=self.port).start()
        self.beacons.append(listener)
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(sender.close)
        sender.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(self.address))
        for payload in (b"\xff\xfe not utf8", b"not json", b"[1, 2, 3]", b"42"):
            sender.sendto(payload, (lan.GROUP, self.port))
        time.sleep(1.5)
        self.assertEqual(table.records, [])
        self.assertEqual(listener.heard, 0)

    def test_a_record_the_table_rejects_is_not_counted(self):
        class Rejecting(RecordingTable):
            def merge(self, record):
                self.records.append(record)
                self.seen.set()
                return False
        table = Rejecting()
        listener = lan.LanBeacon(table, self.address, port=self.port).start()
        self.beacons.append(listener)
        announcer = lan.LanBeacon(RecordingTable(), self.address, port=self.port,
                                  self_record=lambda: {"peer": "p2"}, interval=0.1).start()
        self.beacons.append(announcer)
        self.assertTrue(table.seen.wait(timeout=10))
        self.assertEqual(listener.heard, 0)


if __name__ == "__main__":
    unittest.main()
