import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import quality_report as qr


def manifest(folder, split):
    path = folder/split
    path.mkdir(exist_ok=True)
    doc = dict(split=split,rows=[dict(id=f"{split}/{i}",answer="A",input_ids=[1,i]) for i in range(500)],
               revision="qwen", checkpoint_index_sha256="weights", config_sha256="config", label_ids=[32,33,34,35],
               dataset_sha256=f"{split}-sha", tokenized_inputs_sha256=f"{split}-tokens")
    qr.write_json(path/"manifest.json",doc)
    return doc


def receipt(folder, doc, case, correct, qps):
    p,g,groups,tau = case
    stock = p in qr.STOCK
    config = dict(dtype="bfloat16",tensor_parallel_size=4,data_parallel_size=1,enable_expert_parallel=True,
                  enforce_eager=True,enable_prefix_caching=False,max_num_seqs=64)
    ms = 500000/qps
    audit = [dict(rank=i,policy=p,gamma=g,groups=groups,min_weight=tau,first_expert=i*32,local_experts=32,
                  total_layers=48) for i in range(4)]
    r = dict(policy=p,gamma=g,groups=groups,min_weight=tau,provenance={k:v for k,v in doc.items() if k!="rows"},
             n=500,correct=correct, predictions=[dict(id=x["id"],answer=x["answer"],prediction="A" if i<correct else "B")
                                                  for i,x in enumerate(doc["rows"])],
             batch_size=64,warmup=5,repeats=5,effective_k=qr.STOCK.get(p,8),config=config,gpus=["A100"]*4,
             vllm="0.11.0",torch="2.8.0",cuda="12.9", timings_ms=[[ms/8]*5 for _ in range(8)],total_ms=ms,qps=qps,
             plugin_sha256="plugin",worker_audit=[] if stock else audit,replay=None if stock else
             dict(per_rank=[dict(rank=i) for i in range(4)],experts_per_observed_token=3.2,coverage=1),
             host="nidA",job="jobA",repeat_prediction_disagreements=5,repeat_correct=[correct]*5)
    qr.write_json(folder/doc["split"]/(qr.key(case)+".json"),r)
    return r


class QualitySelectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.doc = manifest(self.folder,"validation")
        qr.write_json(self.folder/"protocol.json",dict(plugin_sha256="plugin"))

    def select(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return qr.select(self.folder)

    def populate(self,correct=400):
        for i,c in enumerate(qr.CASES):
            receipt(self.folder,self.doc,c,correct,50+i)

    def test_native_can_win_and_exact_threshold_qualifies(self):
        self.assertEqual(len(qr.CASES),19)
        self.assertTrue(all((p,2.,1,1/16) in qr.CASES for p in qr.GED))
        self.populate()
        ged = ("final_ed",1.,1,1/16)
        native = ("native",1.,1,0.)
        receipt(self.folder,self.doc,ged,439,600)
        receipt(self.folder,self.doc,("rank_ed",1.,1,1/16),438,900)
        receipt(self.folder,self.doc,native,450,610)
        selection=self.select()
        self.assertEqual(selection["winner"],list(native))
        self.assertEqual(selection["best_eligible_ged"],list(ged))
        self.assertEqual(self.select(),selection)
        test_doc = manifest(self.folder,"test")
        receipt(self.folder,test_doc,native,426,585)
        with contextlib.redirect_stdout(io.StringIO()):
            qr.finish(self.folder)
        summary=qr.read(self.folder/"test_summary.json")
        self.assertEqual((summary["test"]["correct"],summary["validation"]["correct"]),(426,450))
        # Validation rows or worker audit mutations cannot be hidden behind a saved selection.
        receipt(self.folder,self.doc,ged,448,620)
        with self.assertRaisesRegex(ValueError,"locked"):
            self.select()

    def test_none_skip_and_missing_invalid_evidence(self):
        self.populate(438)
        self.assertIsNone(self.select()["winner"])
        self.assertEqual(qr.read(self.folder/"test_summary.json")["status"],"skipped")
        doc=self.folder/"validation"/"final_ed-g1.json"
        r=qr.read(doc)
        r["worker_audit"][2]["policy"]="rank_ed"
        qr.write_json(doc,r)
        with self.assertRaisesRegex(ValueError,"worker"):
            self.select()
        doc.unlink()
        with self.assertRaises(FileNotFoundError):
            self.select()

    def test_ged_can_win_and_mixed_hosts_rejected(self):
        self.populate(439)
        candidate=("top4_final_ed",1.5,1,1/16)
        r=receipt(self.folder,self.doc,candidate,440,600)
        self.assertEqual(self.select()["winner"],list(candidate))
        r["host"]="other"
        qr.write_json(self.folder/"validation"/(qr.key(candidate)+".json"),r)
        with self.assertRaisesRegex(ValueError,"single allocation"):
            self.select()


if __name__=="__main__":
    unittest.main()
