"""Build-only, one-file ablations of the CUDA Spearman fixture's shared addresses."""
import argparse
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEVICE = "5d7932e65daf2855f1acb6ba4efb1a0a35c2bfda78c2bbf0459b91a4dbcc1020"
FLAGS = ("digits", "search", "both", "lift", "sparse", "joint")


def apply(raw, mode):
    if sha256(raw).hexdigest() != DEVICE or mode not in FLAGS:
        raise ValueError("wrong baseline or experiment")
    if mode in ("sparse", "joint"):
        from runpy import run_path
        raw = run_path(str(HERE / "sparse.py"))["transform"](raw)
    text = raw.decode("ascii")

    def sub(a, b):
        nonlocal text
        if text.count(a) != 1:
            raise ValueError(a)
        text = text.replace(a, b)

    if mode in ("digits", "both"):
        # Independent of the key exchange. Preserve allocation and barriers.
        sub("// Pad every 32 counters so different digits rarely alias one shared bank.",
            "// Fold higher address bits into the five-bit bank index.")
        sub("return i + (i >> 5);", "return i ^ (((i >> 5) ^ (i >> 10)) & 31u);")
    if mode in ("search", "both", "lift", "joint"):
        sub("// Stable four-bit LSD sort", """// Permute within each aligned group of 32-bit or 64-bit keys.
// Only permute the final exchange. Earlier digit passes stay unchanged.
template<class K>
__device__ __forceinline__ U index_of(U i) {
    constexpr U bits = sizeof(K) == 4 ? 5u : 4u;
    return i ^ (((i >> bits) ^ (i >> (bits * 2))) & ((1u << bits) - 1u));
}

// Stable four-bit LSD sort""")
        sub("        for (U j = 0; j < Items; ++j) work.keys[where[j]] = keys[j];",
            """        for (U j = 0; j < Items; ++j) {
            const U dst = shift + 4 == bits ? index_of<K>(where[j]) : where[j];
            work.keys[dst] = keys[j];
        }""")
        if mode == "joint":
            sub("shift + 4 == bits ? index_of", "active == 0 ? index_of")
            sub("work.keys[j * threads + t] = keys[j];", "work.keys[index_of<K>(j * threads + t)] = keys[j];")
        if mode in ("lift", "joint"):
            sub("        if (sorted[first + step - 1] < key) first += step;",
                """        // The index map is linear under XOR and inverts itself.
        // Both logical bases still have zeros at and below this step.
        const U bit = index_of<K>(step);
        if (sorted[first ^ index_of<K>(step - 1)] < key) first ^= bit;""")
            sub("if (sorted[last + step] <= key) last += step;",
                "if (sorted[last ^ bit] <= key) last ^= bit;")
            sub("return first + last;", "return index_of<K>(first) + index_of<K>(last);")
        else:
            sub("sorted[first + step - 1]", "sorted[index_of<K>(first + step - 1)]")
            sub("sorted[last + step]", "sorted[index_of<K>(last + step)]")
    return text.encode("ascii")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=FLAGS)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    buf = apply((HERE / "device.cuh").read_bytes(), args.mode)
    with args.target.open("xb") as f:
        f.write(buf)
    print(sha256(buf).hexdigest())
