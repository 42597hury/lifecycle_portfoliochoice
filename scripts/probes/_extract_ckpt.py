"""Manually extract C_mat/S_mat from the truncated zip64 npz."""
import os, struct, zlib, io
import numpy as np

p = 'saved_runs/checkpoints/jax_cholesky_grid12x12x12_nz30_partial_hdf42ba30/policy_arrays.npz'
size = os.path.getsize(p)

def parse_local_header(f, off):
    f.seek(off)
    sig = f.read(4)
    assert sig == b'PK\x03\x04'
    ver, flags, comp, mtime, mdate, crc, csize, usize, fnlen, exlen = struct.unpack('<HHHHHIIIHH', f.read(26))
    fname = f.read(fnlen).decode('utf-8')
    extra = f.read(exlen)
    actual_csize, actual_usize = csize, usize
    if csize == 0xFFFFFFFF:
        j = 0
        while j < len(extra):
            eid, esz = struct.unpack('<HH', extra[j:j+4]); j += 4
            if eid == 0x0001:
                actual_usize = struct.unpack('<Q', extra[j:j+8])[0]
                actual_csize = struct.unpack('<Q', extra[j+8:j+16])[0]
            j += esz
    return fname, comp, actual_csize, actual_usize, f.tell()

def extract(f, fname, comp, csize, usize, data_off, available):
    n = min(csize, available)
    f.seek(data_off)
    raw = f.read(n)
    if comp == 8:
        # raw deflate
        d = zlib.decompressobj(-15)
        out = d.decompress(raw)
        # tail may be available
        out += d.flush()
        return out
    elif comp == 0:
        return raw
    else:
        raise RuntimeError(f'unknown comp {comp}')

def npy_from_bytes(b):
    return np.lib.format.read_array(io.BytesIO(b))

with open(p, 'rb') as f:
    # Entry 1: C_mat
    fname, comp, csize, usize, data_off = parse_local_header(f, 0)
    print(f'{fname}: comp={comp} csize={csize} usize={usize} data_off={data_off}')
    avail = csize  # this one is fully in the file
    raw_bytes = extract(f, fname, comp, csize, usize, data_off, avail)
    print(f'  decompressed {len(raw_bytes)} bytes (expected {usize})')
    C_arr = npy_from_bytes(raw_bytes)
    print(f'  C_mat shape={C_arr.shape}, dtype={C_arr.dtype}')

    # Entry 2: S_mat
    off2 = data_off + csize
    fname2, comp2, csize2, usize2, data_off2 = parse_local_header(f, off2)
    print(f'{fname2}: comp={comp2} csize={csize2} usize={usize2} data_off={data_off2}')
    avail2 = csize2
    raw2 = extract(f, fname2, comp2, csize2, usize2, data_off2, avail2)
    print(f'  decompressed {len(raw2)} bytes (expected {usize2})')
    S_arr = npy_from_bytes(raw2)
    print(f'  S_mat shape={S_arr.shape}, dtype={S_arr.dtype}')

    # Entry 3: B_mat (truncated; try anyway to get as much as possible)
    off3 = data_off2 + csize2
    fname3, comp3, csize3, usize3, data_off3 = parse_local_header(f, off3)
    print(f'{fname3}: comp={comp3} csize={csize3} usize={usize3} data_off={data_off3}')
    avail3 = size - data_off3
    print(f'  available bytes for B_mat: {avail3} of {csize3} expected')
    f.seek(data_off3)
    raw3 = f.read(avail3)
    # incremental decompress
    d = zlib.decompressobj(-15)
    chunk = b''
    try:
        chunk = d.decompress(raw3)
    except zlib.error as e:
        print(f'  zlib error: {e}')
    print(f'  decompressed B_mat partial: {len(chunk)} bytes (full would be {usize3})')
    # the npy header is ~128 bytes; even partial may give us the leading ages
    if len(chunk) > 128:
        # parse header manually
        try:
            B_arr = np.lib.format.read_array(io.BytesIO(chunk))
            print(f'  B_mat shape={B_arr.shape} (FULL)')
        except Exception as e:
            print(f'  partial read failed: {e}')
            # parse header and reshape what we have
            bio = io.BytesIO(chunk)
            version = np.lib.format.read_magic(bio)
            if version == (1, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(bio)
            elif version == (2, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(bio)
            else:
                raise RuntimeError(f'unknown npy version {version}')
            print(f'  npy header: shape={shape} dtype={dtype}')
            data_offset = bio.tell()
            n_total = int(np.prod(shape)) * dtype.itemsize
            data_bytes = chunk[data_offset:]
            n_have = len(data_bytes)
            n_elems_have = n_have // dtype.itemsize
            print(f'  have {n_have}/{n_total} bytes => {n_elems_have} elements of {np.prod(shape)}')
            flat = np.frombuffer(data_bytes[:n_elems_have*dtype.itemsize], dtype=dtype)
            # shape is (n_age=78, n_z=30, n_state=1728, n_w=100); reshape what we can
            # solved ages are 70..77 -> indices in the original file the last 8
            # but on-disk order: starts at age 0; the solved cells are at indices 70..77
            # n_per_age = 30*1728*100 = 5_184_000
            n_per_age = 30*1728*100
            print(f'  elems per age: {n_per_age}, have {n_elems_have/n_per_age:.2f} ages')
            n_ages_have = n_elems_have // n_per_age
            B_arr = flat[:n_ages_have*n_per_age].reshape((n_ages_have, 30, 1728, 100))
            print(f'  partial B_mat shape: {B_arr.shape}')
    np.save('/tmp/ckpt_C.npy', C_arr) if os.name != 'nt' else np.save(r'c:\Users\carlh\Projekt\thesisscripts_JAX\_ckpt_C.npy', C_arr)
    np.save(r'c:\Users\carlh\Projekt\thesisscripts_JAX\_ckpt_C.npy', C_arr)
    np.save(r'c:\Users\carlh\Projekt\thesisscripts_JAX\_ckpt_S.npy', S_arr)
    try:
        np.save(r'c:\Users\carlh\Projekt\thesisscripts_JAX\_ckpt_B.npy', B_arr)
    except Exception as e:
        print(f'B save: {e}')
print('done')
