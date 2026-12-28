#!/usr/bin/env python
"""Finds the constant tables that nvcc named alike and filled differently in two units of one program.

nvcc stores a temporary with a constant value in a global table named <enclosing function>$<number>, where the number
is a counter of the translation unit. With relocatable device code (-rdc) the device linker keeps one table per name,
without a message, so a unit whose table had other contents computes with the wrong constants.

    python -I tools/check_device_tables.py build-cuda/tests/CMakeFiles/laplace_tests.dir

takes the objects of each directory given as one program, and ends with status 1 if a name has two contents. It needs
cuobjdump (CUDA_PATH, or on the PATH) and only reads the objects.
"""
import collections
import concurrent.futures
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile

CUDA_BIN = os.path.join(os.environ["CUDA_PATH"], "bin") if "CUDA_PATH" in os.environ else None
CUOBJDUMP = shutil.which("cuobjdump", path=CUDA_BIN) or shutil.which("cuobjdump")


def tables(b):
    """Name -> contents of the numbered tables of a cubin (ELF64). A table without contents is filled with zeros."""
    shoff, = struct.unpack_from("<Q", b, 40)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 58)
    shnum = shnum or struct.unpack_from("<Q", b, shoff + 32)[0]
    # name, type, flags, address, offset, size, link, info, alignment, entry size
    sections = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize) for i in range(shnum)]
    if shstrndx == 0xFFFF:
        shstrndx = sections[0][6]

    def text(start):
        return b[start:b.index(b"\0", start)].decode()

    out = {}
    symbols = next(s for s in sections if s[1] == 2)
    for at in range(symbols[4], symbols[4] + symbols[5], 24):
        name, _, _, index, value, size = struct.unpack_from("<IBBHQQ", b, at)
        name = text(sections[symbols[6]][4] + name)
        if not re.search(r"\$\d+$", name) or not 0 < index < 0xFF00:
            continue
        section = text(sections[shstrndx][4] + sections[index][0])
        start = sections[index][4] + value
        if section.startswith(".nv.global"):
            out[name] = b[start:start + size] if section.startswith(".nv.global.init") else bytes(size)
    return out


def tables_of_object(path):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([CUOBJDUMP, "--extract-elf", "all", str(path)], cwd=d, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)  # an object without device code gives no file
        return [t for f in pathlib.Path(d).glob("*.cubin") for t in tables(f.read_bytes()).items()]


def main(directories):
    if CUOBJDUMP is None or not directories:
        sys.exit("usage: check_device_tables.py <directory of the objects of a program>...  (needs cuobjdump)")
    clashes = 0
    for directory in directories:
        objects = sorted(p.resolve() for e in ("*.obj", "*.o") for p in pathlib.Path(directory).rglob(e))
        if not objects:
            sys.exit(f"{directory}: no objects")
        found = collections.defaultdict(lambda: collections.defaultdict(list))
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            for path, contents in zip(objects, pool.map(tables_of_object, objects)):
                for name, data in contents:
                    found[name][data].append(path.name)
        bad = {n: c for n, c in found.items() if len(c) > 1}
        print(f"{directory}: {len(objects)} objects, {len(found)} tables, {len(bad)} names with two contents")
        for name, contents in bad.items():
            print(" ", name)
            for data, units in contents.items():
                print("   ", data[:16].hex(), len(data), "bytes in", ", ".join(units[:4]))
        clashes += len(bad)
    return 1 if clashes else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
