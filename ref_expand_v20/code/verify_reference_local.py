"""Independent source, byte, identity and perceptual overlap check of 24k real set."""
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

R=Path(__file__).resolve().parent
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

audit=json.loads((R/'acquisition_verification.json').read_text())
old_and_new=json.loads((R/'combined_real_manifest.json').read_text())
new=json.loads((R/'new_real_manifest.json').read_text())
test=json.loads((R/'test_manifest.json').read_text())
assert sha(R/'combined_real_manifest.json')==audit['real_manifest_sha256']
assert sha(R/'test_manifest.json')==audit['test_manifest_sha256']
assert len(old_and_new)==24000 and len(new)==16000 and len(test)==100000
assert old_and_new[8000:]==new
assert all(r['label']==0 for r in old_and_new)
source_counts=collections.Counter(r['source'] for r in old_and_new)
assert sorted(source_counts.values())==[4000,4000,4000,4000,8000]
ids=[r['source_id'] for r in old_and_new]
names=[Path(s).name.lower() for s in ids]
hashes=[r['sha256'] for r in old_and_new]
assert len(ids)==len(set(ids))
assert len(names)==len(set(names))
assert len(hashes)==len(set(hashes))
testnames={Path(r['source_id']).name.lower() for r in test}
testhashes={r['sha256'] for r in test}
assert not testnames.intersection(names)
assert not testhashes.intersection(hashes)
testcounts=collections.Counter((r['subset'],r['label']) for r in test)
assert len(testcounts)==16 and all(testcounts[(g,0)]==testcounts[(g,1)] for g,_ in testcounts)
with np.load(R/'existing_dhash_cache.npz',allow_pickle=False) as data:
    old_manifest_sha=hashlib.sha256(json.dumps(old_and_new[:8000],indent=2).encode()).hexdigest()
    assert tuple(data['manifest_sha256'])==(sha(R/'test_manifest.json'),old_manifest_sha)
    test_dh={int(v) for v in data['test_dhash64']}
    known_dh={int(v) for v in data['real_dhash64']}
assert len(test_dh)>90000 and len(known_dh)>7000
masks=[0]+[1<<i for i in range(64)]+[(1<<i)^(1<<j) for i in range(64) for j in range(i)]
for row in new:
    h=int(row['dhash64'],16)
    if any((h^mask) in test_dh for mask in masks):
        raise ValueError('Perceptual test overlap: '+row['source_id'])
    if any((h^mask) in known_dh for mask in masks):
        raise ValueError('Perceptual reference overlap: '+row['source_id'])
    known_dh.add(h)
result=dict(status='passed',test_images=len(test),reference_images=len(old_and_new),
            added_images=len(new),source_counts=source_counts,
            source_id_overlap=0,basename_overlap=0,sha256_overlap=0,
            dhash_hamming_le_2_overlap=0,
            test_real_fake_balance_by_generator=True,
            reference_manifest_sha256=sha(R/'combined_real_manifest.json'),
            test_manifest_sha256=sha(R/'test_manifest.json'))
(R/'independent_reference_verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
