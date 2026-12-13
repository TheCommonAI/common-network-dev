import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from commonnet.net import chain, protocol
from commonnet.net.transport import HttpTransport

class BenchmarkHops(unittest.TestCase):
    def test_negotiated_flag(self):
        hops=[{"url":"https://peer.example","token":None,"pin":None,"layers":[0,4],"caps":("chain_timing_v1",)}]
        state={"hops":hops,"wire_id":"s","timing":True}
        self.assertTrue(HttpTransport._chain_body(state,[1],0,"last")["timing"])
        hops[0]["caps"]=("chain_v1",)
        self.assertNotIn("timing",HttpTransport._chain_body(state,[1],0,"last"))

    def test_timing_reply_bounds(self):
        row={"layers":[0,4],"compute_ms":5.0,"network_ms":None}
        self.assertEqual(chain.check_reply({"ids":[3],"timing":[row]})["timing"],[row])
        with self.assertRaises(protocol.ProtocolError):
            chain.check_reply({"ids":[3],"timing":[{**row,"compute_ms":float("nan")}]})
        with self.assertRaises(protocol.ProtocolError):
            chain.check_reply({"ids":[3],"timing":[{**row,"token":"secret"}]})

    def test_chain_distinguishes_local_and_downstream_processing(self):
        tr=HttpTransport({"hop0":"https://peer.example","hop1":"https://other.example"})
        tr.begin_benchmark()
        client=Mock()
        client.timings=[{"path":"/chain","status":200,"total_ms":30.0,"server_ms":25.0}]
        client.chain.return_value={"ids":[2],"timing":[{"layers":[0,4],"compute_ms":10.0,"network_ms":None},{"layers":[4,8],"compute_ms":8.0,"network_ms":7.0}]}
        state={"hops":[{"name":"hop0","index":0,"layers":[0,4]},{"name":"hop1","index":0,"layers":[4,8]}],"caller_id":"s"}
        with patch.object(tr,"_target",return_value=(client,"https://peer.example")):
            self.assertEqual(tr._chain_send(state,{}),{"ids":[2]})
        rows=tr.benchmark_rows()
        self.assertEqual([(r["compute_ms"],r["network_ms"]) for r in rows],[(10,5),(8,7)])
        tr.begin_benchmark()
        self.assertEqual(tr.benchmark_rows(),[])

    def test_old_chain_does_not_mislabel_whole_chain_as_compute(self):
        tr=HttpTransport({"hop0":"https://peer.example"})
        tr.begin_benchmark()
        client=Mock(timings=[{"path":"/chain","status":200,"total_ms":30,"server_ms":25}])
        client.chain.return_value={"ids":[2]}
        with patch.object(tr,"_target",return_value=(client,"https://peer.example")):
            tr._chain_send({"hops":[{"name":"hop0","index":0,"layers":[0,4]}],"caller_id":"s"},{})
        row=tr.benchmark_rows()[0]
        self.assertEqual(row["compute_samples"],0)
        self.assertEqual(row["total_ms"],30)
        self.assertEqual(row["mode"],"chain opaque")

    def test_sequential_and_rtt(self):
        tr=HttpTransport({"hop0":"https://peer.example"})
        tr.begin_benchmark()
        client=Mock(timings=[{"path":"/forward","status":200,"total_ms":12,"server_ms":8}])
        tr._record_network("hop0","s",client,"/forward")
        row=tr.benchmark_rows()[0]
        self.assertEqual((row["compute_ms"],row["network_ms"]),(8,4))
        with patch.object(tr,"_target",return_value=(client,"https://peer.example")):
            self.assertIsNotNone(tr.benchmark_rtt(calls=2)[0]["rtt_ms"])
        self.assertEqual(client.health.call_count,3)

if __name__=="__main__": unittest.main()
