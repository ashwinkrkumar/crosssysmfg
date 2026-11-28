"""SHA-256 checksums of the data files, as stored and uncompressed.

  python checksums.py --data ../data --write ../checksums.csv      write the list
  python checksums.py --data ../data --verify ../checksums.csv     compare the files with the list

The uncompressed checksum does not depend on the gzip library. Use it to compare a regenerated
dataset with the release when the compressed bytes differ.
"""
import os, sys, gzip, hashlib, argparse, csv


def digest(path, unpack):
    h = hashlib.sha256(); rows = -1                     # the header line is not a data row
    f = gzip.open(path, 'rb') if unpack and path.endswith('.gz') else open(path, 'rb')
    with f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk); rows += chunk.count(b'\n')
    return h.hexdigest(), rows


def scan(data):
    out = []
    for root, _, files in os.walk(data):
        for name in files:
            if name.endswith('.csv') or name.endswith('.csv.gz'):
                p = os.path.join(root, name)
                raw, _ = digest(p, False); unp, rows = digest(p, True)
                out.append(dict(file=os.path.relpath(p, data).replace(os.sep, '/'), bytes=os.path.getsize(p), rows=rows,
                                sha256=raw, sha256_uncompressed=unp))
    return sorted(out, key=lambda r: r['file'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../data'); ap.add_argument('--write'); ap.add_argument('--verify')
    a = ap.parse_args()
    now = scan(a.data)
    if a.write:
        with open(a.write, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(now[0])); w.writeheader(); w.writerows(now)
        print('wrote', len(now), 'entries')
    if a.verify:
        ref = {r['file']: r for r in csv.DictReader(open(a.verify))}
        cur = {r['file']: r for r in now}
        same = [k for k in ref if k in cur and cur[k]['sha256'] == ref[k]['sha256']]
        content = [k for k in ref if k in cur and k not in same and cur[k]['sha256_uncompressed'] == ref[k]['sha256_uncompressed']]
        bad = [k for k in ref if k not in same and k not in content]
        print(f'{len(same)} files identical, {len(content)} with identical content but different compression, {len(bad)} different or missing')
        for k in bad:
            print('  ', k)
        sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
