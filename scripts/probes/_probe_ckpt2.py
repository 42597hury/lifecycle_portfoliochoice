import os, struct
p = 'saved_runs/checkpoints/jax_cholesky_grid12x12x12_nz30_partial_hdf42ba30/policy_arrays.npz'
size = os.path.getsize(p)
with open(p, 'rb') as f:
    head = f.read(64)
print('header first 64 bytes hex:', head.hex())
print('PK signature at offset 0? bytes[0:4]=', head[:4])
# zip local file header structure: PK\x03\x04 + 2 bytes version + 2 bytes flags + 2 bytes compression + ...
# walk through local file headers
with open(p, 'rb') as f:
    off = 0
    for i in range(10):
        f.seek(off)
        sig = f.read(4)
        if sig != b'PK\x03\x04':
            print(f'no local header at off {off}, sig={sig.hex()}')
            break
        ver, flags, comp, mtime, mdate, crc, csize, usize, fnlen, exlen = struct.unpack('<HHHHHIIIHH', f.read(26))
        fname = f.read(fnlen).decode('utf-8', errors='replace')
        extra = f.read(exlen)
        print(f'off={off} name={fname} ver={ver} flags={flags:#x} comp={comp} csize={csize} usize={usize} fnlen={fnlen} exlen={exlen}')
        # if zip64, csize/usize == 0xFFFFFFFF and extras contain actual sizes
        actual_csize = csize
        if csize == 0xFFFFFFFF:
            # parse extras for ZIP64
            j = 0
            while j < len(extra):
                eid, esz = struct.unpack('<HH', extra[j:j+4]); j += 4
                if eid == 0x0001:
                    actual_usize = struct.unpack('<Q', extra[j:j+8])[0]
                    actual_csize = struct.unpack('<Q', extra[j+8:j+16])[0]
                    print(f'  zip64 extras: usize={actual_usize} csize={actual_csize}')
                j += esz
        off = off + 4 + 26 + fnlen + exlen + actual_csize
        if off >= size:
            print(f'reached EOF at off={off}')
            break
