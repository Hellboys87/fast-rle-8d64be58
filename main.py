import os

# a[i] = 1 while a run continues, 0 at the last byte of each run.
# Built from the xor of neighbouring bytes: equal neighbours xor to 0.
A_TABLE = b'\x01' + b'\x00' * 255
LONG_PAT = b'\x01' * 9 + b'\x00'  # a run of length >= 10 ends like this


def plain(data):
    out = bytearray()
    ap = out.append
    prev = data[0]
    cnt = 0
    for c in data:
        if c == prev:
            cnt += 1
        else:
            ap(prev)
            if cnt < 10:
                ap(48 + cnt)
            else:
                out += b'%d' % cnt
            prev = c
            cnt = 1
    ap(prev)
    if cnt < 10:
        ap(48 + cnt)
    else:
        out += b'%d' % cnt
    return bytes(out)


def transitions(data):
    # x holds the input as one big integer, byte i at bits 8*i.
    # x ^ (x >> 8) has byte i = data[i] ^ data[i+1] (top byte = last
    # letter, nonzero), so translating zero/nonzero gives a[] above.
    x = int.from_bytes(data, 'little')
    a = (x ^ (x >> 8)).to_bytes(len(data), 'little').translate(A_TABLE)
    return a, x


def findloop(data, a):
    # One Python step per run; run ends are the zero bytes of a.
    out = bytearray()
    ap = out.append
    find = a.find
    start = 0
    while True:
        p = find(b'\x00', start)
        if p < 0:
            break
        cnt = p - start + 1
        ap(data[p])
        if cnt < 10:
            ap(48 + cnt)
        else:
            out += b'%d' % cnt
        start = p + 1
    return bytes(out)


def swar(data, a, x):
    # Whole-input byte-parallel path for dense runs.
    n = len(data)
    A = int.from_bytes(a, 'little')
    if A == 0:
        # Every run has length 1: just interleave letters and '1's.
        out = bytearray(2 * n)
        out[0::2] = data
        out[1::2] = b'1' * n
        return bytes(out)
    # p_k has byte i = 1 iff the k bytes before i are all inside a run.
    # S = p_1 + ... + p_9, so at a run end S = min(run_length - 1, 9).
    p = A << 8
    S = p
    for _ in range(8):
        p &= p << 8
        S += p
    ones = int.from_bytes(b'\x01' * n, 'little')
    mask = (ones ^ A) * 255      # 255 at run ends, 0 elsewhere
    dig = S + ones * 49          # '1'..'9' for lengths 1..9, ':' if >= 10
    if p == 0:
        # No run reaches length 10. Mask letters/digits down to run
        # ends, compact each plane by deleting zeros, interleave.
        letters = (x & mask).to_bytes(n, 'little').translate(None, delete=b'\x00')
        digits = (dig & mask).to_bytes(n, 'little').translate(None, delete=b'\x00')
        out = bytearray(2 * len(letters))
        out[0::2] = letters
        out[1::2] = digits
        return bytes(out)
    # Some runs are longer: build the interleaved array with every
    # non-run-end slot zeroed, patch the long runs in place (their
    # letter and digits fit in the run's last slots), delete zeros.
    out = bytearray(2 * n)
    out[0::2] = (x & mask).to_bytes(n, 'little')
    out[1::2] = (dig & mask).to_bytes(n, 'little')
    marker = (p & ~A).to_bytes(n, 'little')  # 1 at ends of long runs
    find = marker.find
    rfind = a.rfind
    start = 0
    while True:
        q = find(b'\x01', start)
        if q < 0:
            break
        cnt = q - rfind(b'\x00', 0, q)
        if cnt < 100:
            out[2 * q - 1] = data[q]
            out[2 * q] = 48 + cnt // 10
            out[2 * q + 1] = 48 + cnt % 10
        else:
            s = data[q:q + 1] + b'%d' % cnt
            out[2 * q + 2 - len(s):2 * q + 2] = s
        start = q + 1
    return out.translate(None, delete=b'\x00')


def solve(data):
    n = len(data)
    if n < 96:
        # Below ~96 bytes the big-int setup costs more than the loop
        # it replaces; from 96 up the dispatch below wins on dense
        # shapes by multiples (alt n=511: 41us plain vs 6us dispatch).
        return plain(data)
    if n >= 16384:
        # Estimate run density r and long-run density l from three
        # samples, then pick the cheapest path (rough ns per byte).
        runs_s = 0
        long_s = 0
        for off in (0, (n - 4096) // 2, n - 4096):
            ca, _ = transitions(data[off:off + 4096])
            runs_s += 4096 - int.from_bytes(ca, 'little').bit_count()
            long_s += ca.count(LONG_PAT)
        r = runs_s / 12288
        l = long_s / 12288
        est_plain = 32 + 42 * r
        est_find = 3 + 280 * r
        est_swar = 15 + 15 * r + 700 * l
        if est_plain <= est_find and est_plain <= est_swar:
            return plain(data)
        a, x = transitions(data)
        if est_find <= est_swar:
            return findloop(data, a)
        return swar(data, a, x)
    a, x = transitions(data)
    runs = n - int.from_bytes(a, 'little').bit_count()
    if runs <= n // 8:
        return findloop(data, a)
    if a.count(LONG_PAT) * 4 > runs:
        return plain(data)
    return swar(data, a, x)


def main():
    name = os.listdir('/input')[0]
    fd = os.open('/input/' + name, os.O_RDONLY)
    data = os.read(fd, 1000000)
    if data[-1:] == b'\n':
        data = data[:-1]
    if data[-1:] == b'\r':
        data = data[:-1]
    out = solve(data) if data else b''
    stem = name[:-3] if name.endswith('.in') else name
    fd = os.open('/output/' + stem + '.out', os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    written = os.write(fd, out)
    while written < len(out):
        written += os.write(fd, out[written:])


if __name__ == '__main__':
    main()
