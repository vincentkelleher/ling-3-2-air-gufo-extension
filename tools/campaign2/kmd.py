#!/usr/bin/env python3
"""Print a kernel's VGPR/SGPR/scratch/LDS from a host binary's embedded AMDGPU code objects."""
import re
import struct
import subprocess
import sys


def decode_mp(buf, off):
    b = buf[off]; off += 1
    if b <= 0x7f: return b, off
    if b >= 0xe0: return b - 256, off
    if 0x80 <= b <= 0x8f:
        n = b & 0xf; d = {}
        for _ in range(n):
            k, off = decode_mp(buf, off); v, off = decode_mp(buf, off); d[k] = v
        return d, off
    if 0x90 <= b <= 0x9f:
        n = b & 0xf; a = []
        for _ in range(n):
            v, off = decode_mp(buf, off); a.append(v)
        return a, off
    if 0xa0 <= b <= 0xbf:
        n = b & 0x1f; return buf[off:off + n].decode('utf-8', 'replace'), off + n
    if b == 0xc0: return None, off
    if b == 0xc2: return False, off
    if b == 0xc3: return True, off
    if b == 0xcc: return buf[off], off + 1
    if b == 0xcd: return struct.unpack_from('>H', buf, off)[0], off + 2
    if b == 0xce: return struct.unpack_from('>I', buf, off)[0], off + 4
    if b == 0xcf: return struct.unpack_from('>Q', buf, off)[0], off + 8
    if b == 0xd0: return struct.unpack_from('>b', buf, off)[0], off + 1
    if b == 0xd1: return struct.unpack_from('>h', buf, off)[0], off + 2
    if b == 0xd2: return struct.unpack_from('>i', buf, off)[0], off + 4
    if b == 0xd3: return struct.unpack_from('>q', buf, off)[0], off + 8
    if b == 0xd9:
        n = buf[off]; off += 1; return buf[off:off + n].decode('utf-8', 'replace'), off + n
    if b == 0xda:
        n = struct.unpack_from('>H', buf, off)[0]; off += 2
        return buf[off:off + n].decode('utf-8', 'replace'), off + n
    if b == 0xdc:
        n = struct.unpack_from('>H', buf, off)[0]; off += 2; a = []
        for _ in range(n):
            v, off = decode_mp(buf, off); a.append(v)
        return a, off
    if b == 0xde:
        n = struct.unpack_from('>H', buf, off)[0]; off += 2; d = {}
        for _ in range(n):
            k, off = decode_mp(buf, off); v, off = decode_mp(buf, off); d[k] = v
        return d, off
    raise ValueError(f'mp tag 0x{b:02x}')


def kernels(path):
    data = open(path, 'rb').read()
    out = []
    pos = 0
    while True:
        idx = data.find(b'CCOB', pos)
        if idx < 0:
            break
        ver, method = struct.unpack_from('<HH', data, idx + 4)
        total, uncomp, _ = struct.unpack_from('<QQQ', data, idx + 8)
        raw = subprocess.run(['zstd', '-dc'], input=data[idx + 32:idx + total],
                             capture_output=True).stdout
        np = 0
        while True:
            ni = raw.find(b'AMDGPU\x00', np)
            if ni < 0:
                break
            if ni >= 12:
                namesz, descsz, ntype = struct.unpack_from('<III', raw, ni - 12)
                if namesz == 7 and ntype == 32:
                    try:
                        meta, _ = decode_mp(raw, ni + 8)
                        if isinstance(meta, dict) and 'amdhsa.kernels' in meta:
                            out.extend(meta['amdhsa.kernels'])
                    except Exception:
                        pass
            np = ni + 7
        pos = idx + 4
    return out


if __name__ == '__main__':
    pattern = re.compile(sys.argv[1] if len(sys.argv) > 1 else '.')
    for path in sys.argv[2:] or ['/work/campaign/bins/d1b.bin']:
        print(f'--- {path}')
        for k in kernels(path):
            name = k.get('.name', '')
            if not pattern.search(name):
                continue
            print(f"  {k.get('.vgpr_count',0):4d} {k.get('.sgpr_count',0):4d} "
                  f"{k.get('.private_segment_fixed_size',0):5d} "
                  f"{k.get('.group_segment_fixed_size',0):6d}  {name[:90]}")
