"""Inventory GenImage TRAIN/nature members via verified ZIP central-directory ranges.

Run only after the paired-format audit. This reads source metadata and a bounded
index; it does not download image contents or start GPU work.
"""
import hashlib
import json
import struct
import sys
import time
import zipfile
from pathlib import Path

B = Path('/root/saysee_pe_v7')
R = B / 'ref_expand_v20'
sys.path.insert(0, str(B / 'code'))
from acquire_real import getrange
FAMILIES = {
    'ADM': 'ADM/imagenet_ai_0508_adm',
    'BigGAN': 'BigGAN/imagenet_ai_0419_biggan',
    'SDv1.5': 'stable_diffusion_v_1_5/imagenet_ai_0424_sdv5',
    'Wukong': 'wukong/imagenet_ai_0424_wukong',
}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def inventory(label, prefix, siblings, commit, testnames):
    matches = [x for x in siblings if x['rfilename'].startswith(prefix + '.')]
    parts = sorted((x for x in matches if x['rfilename'].rsplit('.', 1)[-1].startswith('z')
                    and x['rfilename'].rsplit('.', 1)[-1][1:].isdigit()),
                   key=lambda x: int(x['rfilename'].rsplit('.z', 1)[1]))
    final = next(x for x in matches if x['rfilename'] == prefix + '.zip')
    parts.append(final)
    def url(i):
        return ('https://huggingface.co/datasets/jzousz/GenImage/resolve/'
                + commit + '/' + parts[i]['rfilename'])

    tail = getrange(url(len(parts)-1), final['size']-65557, final['size']-1)
    pos = tail.rfind(b'PK\x05\x06')
    if pos < 0:
        raise ValueError('Missing ZIP EOCD: ' + label)
    end = struct.unpack(zipfile.structEndArchive, tail[pos:pos+22])
    size, offset = end[zipfile._ECD_SIZE], end[zipfile._ECD_OFFSET]
    if size == 0xffffffff or offset == 0xffffffff or offset + size > final['size']:
        raise ValueError('ZIP64 or cross-volume directory: ' + label)
    data = getrange(url(len(parts)-1), offset, offset+size-1)
    entries = []
    p = 0
    while p < len(data):
        if p+46 > len(data):
            raise ValueError('Truncated central directory: ' + label)
        a = struct.unpack(zipfile.structCentralDir, data[p:p+46])
        if a[0] != b'PK\x01\x02':
            raise ValueError('Unexpected central signature: ' + label)
        nl, el, cl = a[12:15]
        name = data[p+46:p+46+nl].decode('utf-8' if a[5] & 2048 else 'cp437')
        if '/train/nature/' in '/' + name and a[11] > 0 and not name.endswith('/'):
            if Path(name).name.lower() not in testnames:
                entries.append(dict(name=name, disk=a[15], offset=a[18],
                                    compressed=a[10], size=a[11], method=a[6], crc=a[9]))
        p += 46+nl+el+cl
    entries.sort(key=lambda x: hashlib.sha256(('ref-expand-v20/' + label + '/' + x['name']).encode()).hexdigest())
    out = dict(label=label, source_prefix=prefix, source_commit=commit,
               parts=parts, central_directory_sha256=hashlib.sha256(data).hexdigest(),
               eligible_train_nature_members=len(entries), candidates=entries[:5500],
               selection='fixed source hash after test basename exclusion; no image labels or scores')
    write(R / 'indices' / (label + '.json'), out)
    print('SOURCE_INDEX', label, len(parts), len(entries), len(out['candidates']),
          out['candidates'][0]['name'] if out['candidates'] else '', flush=True)


def main():
    status = json.loads((B/'format_audit_v19/runs/status.json').read_text())
    if status.get('stage') != 'complete' or not status.get('complete'):
        raise RuntimeError('Paired format audit must complete first')
    metadata = json.loads((B/'runs/dataset_source.json').read_text())
    test = json.loads((B/'runs/test_manifest.json').read_text())
    testnames = {Path(row['source_id']).name.lower() for row in test}
    for label, prefix in FAMILIES.items():
        target = R / 'indices' / (label + '.json')
        if target.exists():
            old = json.loads(target.read_text())
            if old['source_commit'] != metadata['sha'] or old['source_prefix'] != prefix:
                raise ValueError('Source index provenance changed')
            print('SOURCE_INDEX_CACHED', label, old['eligible_train_nature_members'], flush=True)
        else:
            inventory(label, prefix, metadata['siblings'], metadata['sha'], testnames)
    write(R/'runs/inventory_status.json', dict(complete=True, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                               families=list(FAMILIES)))


if __name__ == '__main__':
    main()
