"""Read the frozen evidence with Python 3.11+ and no accelerator or project installation."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direct
import installed
from paired import as_int, require


HERE = Path(__file__).resolve().parent
MANIFEST = "bbde78fbc3ff07c373769d3c2a0cbedd55d5796ad0f1a6b61fb3e074dccd88b1"
EXPANDED = "a68552010d5e62bc4108bd572ebfa0167382ebe3af4b957e17dc23f5ff693889"


def digest(data):
    return sha256(data).hexdigest()


def read(path, expected):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size < 500_000, path.name)
    data = path.read_bytes()
    require(digest(data) == expected, path.name+" SHA-256")
    return data


def records():
    catalog = json.loads(read(HERE / "manifest.json", MANIFEST))
    folder = HERE / "records"
    require(not folder.is_symlink() and len(catalog) == 20
            and {p.name for p in folder.iterdir()} == catalog.keys(), "archive inventory")
    files = {k:read(folder/k,h) for k,h in catalog.items()}
    data = gzip.decompress(files.pop("installed.json.gz"))
    require(len(data) == 1_670_291 and digest(data) == EXPANDED, "installed data")
    return {k:v.decode("ascii") for k,v in files.items()}, json.loads(data)


def acquisition(text):
    obj = json.loads(text["acquisition.json"])
    tools = ("memcheck","synccheck","initcheck")
    device = text["device.txt"]
    require(device == "NVIDIA GeForce RTX 4060 Laptop GPU, 8.9, 620.70.10\n"
            and "2026.2.1.0" in text["san-version.txt"], "tools and device")
    clean = "========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 0 errors\n"
    leak = clean.replace("========= ERROR", "========= LEAK SUMMARY: 0 bytes leaked in 0 allocations\n========= ERROR")
    require(text["san-zero.txt"] == clean and text["san-leak.txt"] == leak, "sanitizer reports")
    source = obj["device"]
    revs = {"warp":["74"], "carry":["78"], "oracle":["74","78"]}
    require(set(source) == set(revs), "probe roster")
    plans = set()
    for label, versions in revs.items():
        item = source[label]
        require(item["identities"] == [list(installed.SOURCES[k]) for k in versions]
                and "--generate-code=arch=compute_89,code=sm_89" in item["flags"], label)
        expected = [("all","normal")]
        groups = ["small","checkpoint"] if label == "oracle" else ["small"]
        for group in groups:
            if label != "warp":
                expected.append((group,"normal"))
            expected.extend((group,t) for t in tools)
        for job, (group,tool) in zip(item["invocations"], expected, strict=True):
            require((job["selector"],job["tool"]) == (group,tool), (label,group,tool))
            plans.add(job["plan"])
            table = digest(text[label+"-"+group+".csv"].encode())
            saved = f"{table}  tables.csv\n{digest(device.encode())}  device\n"
            require(job["table"] == table and job["receipt"] == digest(saved.encode()), "run manifest")
            if tool != "normal":
                require(job["log"] == digest((leak if tool=="memcheck" else clean).encode())
                        and job["version"] == digest(text["san-version.txt"].encode()), "tool report")
    require(len(plans) == 18, "unique invocations")
    oracle = source["oracle"]["sources"]
    require(oracle["src/cuda/precision_kernels.parent.cu"] == source["warp"]["sources"]["src/cuda/precision_kernels.cu"]
            and oracle["src/cuda/precision_kernels.cu"] == source["carry"]["sources"]["src/cuda/precision_kernels.cu"]
            and source["carry"]["sources"]["carry78host.hpp"] == obj["host"]["sources"]["carry78host.hpp"],
            "probe source join")
    for label in ("host","epochs"):
        table = digest(text[label+".csv"].encode())
        for compiler in ("gcc","clang"):
            meta = obj["host"][label][compiler]
            saved = f"{table}  results.csv\n"
            if label == "epochs":
                saved += digest(text["worst.csv"].encode()) + "  worst.csv\n"
            saved += meta["executable"] + "  " + ("epoch77" if label=="epochs" else "carry78case") + "\n"
            require(meta["manifest"] == digest(saved.encode()), ("host manifest",compiler,label))
    return {"device_invocations":len(plans), "sanitizer_runs":len(tools)*4}


def static(text):
    """Check the retained instruction census. No disassembler is invoked."""
    require("V13.5.37" in text["isa-version.txt"], "cuobjdump")
    labels = ["parent",*(arm for names in direct.ARMS_BY_REV.values() for arm in names)]
    reader = csv.DictReader(text["isa.csv"].splitlines())
    require(reader.fieldnames == ("build profile static_bins entries NOP BRA BAR ATOMS REDS SHFL LDS STS "
                                  "MATCH VOTE POPC REG SHARED LOCAL STACK sass_sha256").split(), "ISA fields")
    libs, base, mixed = {}, {}, {}
    for label, line in zip(labels,text["isa-meta.txt"].splitlines(),strict=True):
        name, lib, rest = line.split(" ",2)
        require(name == label and installed.digest(lib) and lib not in libs.values(), "binary identity")
        libs[label] = lib
        ordinary = label == "parent" or label.startswith("default")
        elections = label in ("hot_direct","staged","carry","packed")
        helpers = []
        if elections:
            helpers = ["matchsync_any_b32","shflsync_idx_p","votesync_ballot"]
            if label in ("staged","carry"):
                helpers.append("votesync_any")
        additions = sorted("__cuda_sm70_"+v for v in helpers)
        changed = 0
        for p in sorted(direct.PROFILES):
            for b in (0,*direct.BINS):
                row = next(reader)
                require((row.pop("build"),row.pop("profile"),as_int(row.pop("static_bins"))) ==
                        (label,p,b), "ISA key")
                h = row.pop("sass_sha256")
                d = {k:as_int(v) for k,v in row.items()}
                require(installed.digest(h) and d["entries"] >= sum(d[k] for k in reader.fieldnames[4:15])
                        and d["REG"] > 0 and d["SHARED"] > 0 and d["LOCAL"] == d["STACK"] == 0
                        and all((d[k] > 0) == elections for k in ("VOTE","MATCH","POPC")), (label,p,b))
                original, resources = base.setdefault((p,b),(h,d))
                changed += h != original
                if ordinary:
                    require((h,d) == (original,resources), "ordinary instruction or resource drift")
                if p == "mixed" and b == 96 and label in ("default78","carry","packed"):
                    mixed[label] = {k:d[k] for k in ("entries","ATOMS","VOTE","REG","SHARED")}
        require(changed == (0 if ordinary else 33)
                and rest == f"entries {93+len(helpers)} changed vs parent {changed} other 0 new {additions}",
                "code inventory")
    require(next(reader,None) is None, "extra ISA rows")
    return libs, mixed


def validate(text, data):
    audit = acquisition(text)
    pairing = direct.validate(text)
    libs,mixed = static(text)
    cases = installed.validate(data,libs)
    return dict(status="PASS",acquisition=audit,carry=pairing,oracle_cases=102,
                extra_checkpoint_cases=6,warp_cases=8,isa_rows=33*len(libs),mixed96=mixed,
                installed_unique_profiles=cases)


if __name__ == "__main__":
    require(len(sys.argv) == 1, "usage: python3 -IBS replay.py")
    print(json.dumps(validate(*records()),indent=2,sort_keys=True))
