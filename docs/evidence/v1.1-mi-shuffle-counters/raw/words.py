"""Independent L34 word oracle. Generate once, before collecting workers."""

import json

REV = "d1d002acba3160bf5b366dfc3b8ef3b157fd7a23"
ROWS = (2049, 8197, 32771, 49157, 65536, 65537, 81923, 98317, 131072, 131083)
MASK = (1 << 64) - 1
OFFSET = 14695981039346656037
PREFIX = (
    0, 0x80000000, 1, 0x80000001, 0x7F800000, 0xFF800000,
    0x7FC01234, 0xFFC05678, 0x7F800001, 0x00800000,
)


def fnv(values, h=OFFSET):
    for x in values:
        h = (h ^ x) * 1099511628211 & MASK
    return h


def panel(n):
    # Shuffle raw 32-bit words, never evaluating a float or NaN. Each
    # 64-bit sample uses the absolute step and Python's exact remainder.
    source = list(PREFIX) + [0x3F800000 | i for i in range(len(PREFIX), n)]
    h = OFFSET
    for draw in range(4):
        start = 201 ^ (draw * 0xD1B54A32D192ED03) ^ 0xA5A5A5A59E3779B9
        data = source.copy()
        for i in range(n - 1, 0, -1):
            z = (start + (n - i) * 0x9E3779B97F4A7C15) & MASK
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & MASK
            z = (z ^ (z >> 27)) * 0x94D049BB133111EB & MASK
            j = (z ^ (z >> 31)) % (i + 1)
            data[i], data[j] = data[j], data[i]
        h = fnv(data, h)
    return [n, fnv(source), h]


if __name__ == "__main__":
    print(json.dumps({"source": REV, "words": [panel(n) for n in ROWS]}, separators=(",", ":")))
