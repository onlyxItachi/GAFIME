"""Negative tests on fresh in-memory values below the outer file digest check."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direct
import installed
import paired
import replay


class Corruption(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files, cls.data = replay.records()
        replay.validate(cls.files,cls.data)

    def replace(self, name, old, new):
        self.assertIn(old,self.files[name])
        return {**self.files, name:self.files[name].replace(old,new,1)}

    def test_carry(self):
        def compare(files):
            paired.reconcile(files["host.csv"],files["carry-all.csv"],files["epochs.csv"],
                             json.loads(files["anchors.json"]))
        inputs = self.files["host.csv"].splitlines()
        for lines in (inputs[:-1], inputs[:2]+inputs[1:], inputs[:1]+inputs[2:3]+inputs[1:2]+inputs[3:]):
            with self.assertRaises(ValueError):
                compare({**self.files,"host.csv":"\n".join(lines)})
        for key,a,b in [("host.csv","tiny23,natural,128","tiny23,natural,256"),
                        ("host.csv","b1c7ac468ce0f966","b1c7ac468ce0f965"),
                        ("carry-all.csv","mode=8","mode=9"),
                        ("carry-all.csv","sites=5,lanes=30","sites=5,sites=30"),
                        ("carry-all.csv","sites=5,lanes=30","sites=5,lanes=31"),
                        ("carry-all.csv","trace_with_guards=c1aec3fc","trace_with_guards=d1aec3fc"),
                        ("carry-all.csv","max_abs=1.5449881e-16","max_abs=1.5449881e-08"),
                        ("carry-all.csv","warps=75504","warps=75503")]:
            with self.subTest(key=key, old=a), self.assertRaises(ValueError):
                compare(self.replace(key,a,b))
        # Tight cases have no external host rows and must fail on the local reconstruction.
        text = self.files["carry-all.csv"]
        marker = text.index("trace_with_guards=",text.index("events,tight,overlap,"))+len("trace_with_guards=")
        with self.assertRaisesRegex(ValueError,"tight trace"):
            compare({**self.files, "carry-all.csv":text[:marker]+f"{int(text[marker],16)^1:x}"+text[marker+1:]})

    def test_oracle(self):
        for suite,old,new in [("all","finite=9/9/9","finite=9/9/8"),
                              ("all","static=0/96","static=0/0"),
                              ("all","observed_cells=6334290","observed_cells=6334289"),
                              ("all","parent_bits=000000003f06514c","parent_bits=000000003f06514d"),
                              ("small","modes=02689","modes=02688"),
                              ("checkpoint","finite=830/830/830","finite=831/831/831")]:
            name = f"oracle-{suite}.csv"
            with self.subTest(old=old), self.assertRaises(ValueError):
                direct.oracle(self.replace(name,old,new)[name],suite)

    def test_costs(self):
        with self.assertRaises(ValueError):
            direct.epochs(self.replace("worst.csv","709032@original","709032@negative_first"))
        with self.assertRaises(ValueError):
            direct.epochs(self.replace("epochs.csv","2208,706836","2208,706835"))
        with self.assertRaisesRegex(ValueError,"slots"):
            direct.validate(self.replace("warp-all.csv","missing20=3","missing20=0"))

    def test_provenance(self):
        with self.assertRaises(ValueError):
            replay.acquisition(self.replace("san-zero.txt","0 errors","1 errors"))
        with self.assertRaises(ValueError):
            replay.acquisition(self.replace("acquisition.json",'"tool": "memcheck"','"tool": "initcheck"'))
        with self.assertRaises(ValueError):
            replay.static(self.replace("isa.csv","default78,mixed,96,1552","default78,mixed,96,1553"))
        with self.assertRaises(ValueError):
            replay.static(self.replace("isa-meta.txt","changed vs parent 33","changed vs parent 32"))
        libs,_ = replay.static(self.files)
        libs["carry"], libs["packed"] = libs["packed"],libs["carry"]
        with self.assertRaisesRegex(ValueError,"ISA join"):
            installed.validate(self.data,libs)

    def test_decisions(self):
        cases = self.data["profiles"]["mixed"]["cases"]
        for index,path,value,label in [
            (0,("actual","bytes"),"00","metric bytes"),
            (0,("actual","order",0),1,"tie break"),
            (38,("actual","tested",0,2,0),0.25,"inclusive"),
            (39,("draws",0,"maxima",1),-1.0,"draw family"),
            (51,("actual","stability",0,"metrics_std","mutual_info"),0.0,"stability"),
            (51,("actual","decision","signal_detected"),False,"joint significance"),
        ]:
            case = cases[index]
            proof = deepcopy(case["proof"][0])
            dest = proof
            for k in path[:-1]:
                dest = dest[k]
            self.assertNotEqual(dest[path[-1]],value)
            dest[path[-1]] = value
            with self.subTest(path=path), self.assertRaisesRegex(ValueError,label):
                installed.decision(case["case"],proof,case["repeats"],[],[],Counter())


if __name__ == "__main__":
    unittest.main()
