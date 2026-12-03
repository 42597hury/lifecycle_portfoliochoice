import os
p = 'saved_runs/checkpoints/jax_cholesky_grid12x12x12_nz30_partial_hdf42ba30/policy_arrays.npz'
size = os.path.getsize(p)
print('size:', size)
with open(p, 'rb') as f:
    f.seek(-22, 2)
    eocd = f.read(22)
    print('eocd (last 22):', eocd.hex())
    # ZIP64 EOCD signature is 0x06064b50
    f.seek(max(0, size - 200), 0)
    tail = f.read(200)
    print('tail hex (last 200):', tail.hex())
