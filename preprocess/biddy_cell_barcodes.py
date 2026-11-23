"""
Build the CellTag counts file the pipeline reads, from the scLTdb release of Biddy et al. 2018.

Reads Biddy_2018_Nature_scLTdb.h5ad and writes Biddy_2018_Nature_scLTdb_counts.h5ad with
    - layers['counts']: the raw counts, recovered from the per-cell normalized values
    - obsm['X_clone'] and uns['clone_names']: the cells x clones matrix from the `barcodes` clone IDs
    - obs['cell_barcode']: the cell's 10x barcode, taken from the GEO cell (GSE99915) with identical counts,
      since the scLTdb release names cells by row number.
Run: conda run -n sctnt python preprocess/biddy_cell_barcodes.py [OUT_H5AD]; an existing file is never overwritten.

GEO files in GEO_DIR, from https://ftp.ncbi.nlm.nih.gov/geo/series/GSE99nnn/GSE99915/suppl/:
    GSE99915_reprogramming.timecourse.dge_matrix.mtx.gz     md5 dc8540ac5a230dfa76bbd7c24f1b3fa9
    GSE99915_reprogramming.timecourse.dge_barcodes.tsv.gz   md5 a3287273d7327616eee1153b95138f65
    GSE99915_reprogramming.timecourse.dge_genes.tsv.gz      md5 717c7b6b8f97902ce61d6a850fc0eb9f
"""
import gzip
import hashlib
import re
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.append(str(Path(__file__).resolve().parents[1]))

from sctnt_paths import DATA

RAW = DATA / 'biddy/Biddy_2018_Nature_scLTdb.h5ad'
COUNTS = DATA / 'biddy/Biddy_2018_Nature_scLTdb_counts.h5ad'
GEO_DIR = DATA / 'biddy/geo_GSE99915'
GEO_PREFIX = 'GSE99915_reprogramming.timecourse.dge_'
GEO_BARCODE = re.compile(r'_HF-[12]_[ACGT]{16}-([1-8])')
LIBRARY_DAY = {1: 0, 2: 3, 3: 6, 4: 9, 5: 12, 6: 15, 7: 21, 8: 28}
COLUMN = 'cell_barcode'


def recover_counts(X):
    """Raw integer counts from scLTdb's values, which are normalized to 10,000 per cell."""
    X = X.tocsr().astype(np.float64)
    # Each cell's smallest nonzero value is a raw count of 1
    mins = np.empty(X.shape[0])
    for i in range(X.shape[0]):
        s, e = X.indptr[i], X.indptr[i + 1]
        mins[i] = X.data[s:e].min() if e > s else 1.0
    counts = X.multiply((1.0 / mins)[:, None]).tocsr()
    max_dev = float(np.abs(counts.data - np.round(counts.data)).max())
    counts.data = np.round(counts.data).astype(np.float32)
    return counts, max_dev


def clone_matrix(clone_ids):
    """Cells x clones matrix of 0s and 1s from one clone ID per cell. Clones in order of first appearance."""
    clones = clone_ids.astype(str).values
    names = pd.unique(clones)
    column = {c: i for i, c in enumerate(names)}
    cols = np.array([column[c] for c in clones])
    M = sp.csr_matrix((np.ones(len(clones), np.int8), (np.arange(len(clones)), cols)),
                      shape=(len(clones), len(names)))
    return M, names.astype(str)


def load_geo(geo_dir=GEO_DIR):
    """Read the GEO count matrix as cells x genes, with its cell barcodes and gene symbols."""
    geo_dir = Path(geo_dir)
    symbols = pd.read_csv(geo_dir / f'{GEO_PREFIX}genes.tsv.gz', sep='\t', header=None)[1].to_numpy(str)
    barcodes = pd.read_csv(geo_dir / f'{GEO_PREFIX}barcodes.tsv.gz', sep='\t', header=None)[0].to_numpy(str)
    with gzip.open(geo_dir / f'{GEO_PREFIX}matrix.mtx.gz', 'rt') as f:
        assert f.readline().startswith('%%MatrixMarket matrix coordinate integer general')
        line = f.readline()
        while line.startswith('%'):
            line = f.readline()
        n_genes, n_cells, nnz = map(int, line.split())
        t = pd.read_csv(f, sep=' ', header=None, names=['g', 'c', 'v'], engine='c',
                        dtype={'g': np.int32, 'c': np.int32, 'v': np.int64})
    assert (n_genes, n_cells, len(t)) == (len(symbols), len(barcodes), nnz)
    M = sp.csr_matrix((t['v'].to_numpy(), (t['c'].to_numpy() - 1, t['g'].to_numpy() - 1)),
                      shape=(n_cells, n_genes))
    return M, barcodes, symbols


def _row_keys(M):
    """A fingerprint of each cell's nonzero genes and their counts, so cells can be matched by identical counts."""
    M = sp.csr_matrix(M, copy=True)
    M.eliminate_zeros()
    M.sort_indices()
    vals = np.rint(M.data).astype(np.int64)
    assert np.array_equal(vals, M.data), 'counts are not integers'
    cols = M.indices.astype(np.int32)
    return [hashlib.blake2b(cols[s:e].tobytes() + vals[s:e].tobytes(), digest_size=16).digest()
            for s, e in zip(M.indptr[:-1], M.indptr[1:])]


def cell_barcodes(counts, var_names, time_info, geo_dir=GEO_DIR):
    """Each scLTdb cell's GEO barcode, found by matching its counts exactly; returned in cell order."""
    geo, barcodes, symbols = load_geo(geo_dir)

    # Same genes in GEO's order; anndata suffixes repeated gene names with -1, -2
    names = np.asarray(var_names).astype(str)
    dup = pd.Series(symbols).duplicated(keep=False).to_numpy()
    differ = np.flatnonzero(names != symbols)
    assert len(names) == len(symbols) and all(dup[i] and names[i].rsplit('-', 1)[0] == symbols[i]
                                              for i in differ), 'gene order differs from GEO'

    lookup = {}
    for j, key in enumerate(_row_keys(geo)):
        lookup.setdefault(key, []).append(j)
    hits = [lookup.get(key, []) for key in _row_keys(counts)]

    n_hits = np.array([len(h) for h in hits])
    assert (n_hits == 1).all(), f'cells without exactly one identical GEO cell: {int((n_hits != 1).sum())}'
    j = np.array([h[0] for h in hits])
    assert len(np.unique(j)) == len(j), 'a GEO cell matches two curated cells'

    out = barcodes[j].astype(object)
    library = [GEO_BARCODE.fullmatch(b) for b in out]
    assert all(library), 'unexpected GEO barcode format'
    day = np.array([LIBRARY_DAY[int(m.group(1))] for m in library])
    cur_day = pd.Series(np.asarray(time_info).astype(str)).str.removeprefix('Day').astype(int).to_numpy()
    assert (day == cur_day).all(), 'GEO library day differs from time_info'
    print(f'{COLUMN}: {len(out)} cells matched one-to-one among {geo.shape[0]} GEO cells')
    return out


def build(raw=RAW, geo_dir=GEO_DIR):
    """The scLTdb data with the raw counts, the clone matrix and the cell barcodes added."""
    adata = ad.read_h5ad(raw)
    counts, max_dev = recover_counts(adata.X)
    lib = np.asarray(counts.sum(1)).ravel()
    print(f'raw counts: largest deviation from an integer {max_dev:.2e}; median per-cell total {np.median(lib):.0f}')
    adata.layers['counts'] = counts
    adata.obsm['X_clone'], adata.uns['clone_names'] = clone_matrix(adata.obs['barcodes'])
    adata.obs[COLUMN] = cell_barcodes(adata.layers['counts'], adata.var_names, adata.obs['time_info'], geo_dir)
    return adata


def main():
    """Write the counts file to COUNTS or to the path given."""
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else COUNTS
    if out.exists():
        sys.exit(f'{out} exists; give another path to build a copy.')
    build().write_h5ad(out)
    print('saved', out)


if __name__ == '__main__':
    main()
