"""Acquire disjoint genuine GenImage TRAIN photographs from four source families."""
import concurrent.futures as cf
import hashlib
import io
import json
import os
import struct
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import requests
from PIL import Image

import sys
B = Path('/root/saysee_pe_v7')
R = B / 'ref_expand_v20'
sys.path.insert(0, str(B / 'code'))
from acquire import sha

FAMILIES = ['ADM', 'BigGAN', 'SDv1.5', 'Wukong']
TARGET_PER_FAMILY = 4000
FLIPS = [1 << i for i in range(64)]
SESSIONS = threading.local()


def getrange(url,start,end):
    """Exact range with bounded timeouts; log failure instead of blocking a batch."""
    errors=[]
    for attempt in range(3):
        for host in ['https://hf-mirror.com','https://huggingface.co']:
            try:
                if not hasattr(SESSIONS,'by_host'):
                    SESSIONS.by_host={}
                if host not in SESSIONS.by_host:
                    SESSIONS.by_host[host]=requests.Session()
                target=url.replace('https://huggingface.co',host)
                target+=f'?ref_expand_range={start}_{end}&attempt={attempt}'
                r=SESSIONS.by_host[host].get(target,headers={'Range':f'bytes={start}-{end}'},timeout=(8,25))
                if r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/') or len(r.content)!=end-start+1:
                    raise ValueError('Exact Range 206 response required')
                return r.content
            except Exception as error:
                errors.append(host+': '+repr(error))
        time.sleep(1+attempt)
    raise RuntimeError('Source range unavailable: '+str(errors[-2:]))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def state(stage, **more):
    write(R/'runs/acquisition_status.json', dict(stage=stage,
          utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), pid=os.getpid(), **more))


def image_info(content):
    with Image.open(io.BytesIO(content)) as im:
        w, h = im.size
        fmt = im.format
        a = np.asarray(im.convert('L').resize((9, 8), Image.Resampling.BILINEAR))
    dh = int.from_bytes(np.packbits(a[:, 1:] > a[:, :-1]).tobytes(), 'big')
    return w, h, fmt, dh


def old_image_info(row):
    content = Path(row['path']).read_bytes()
    if hashlib.sha256(content).hexdigest() != row['sha256']:
        raise ValueError('Existing image hash changed: ' + row['source_id'])
    return image_info(content)[-1]


def near(h, hashes):
    if h in hashes:
        return True
    for bit in FLIPS:
        if (h ^ bit) in hashes:
            return True
    for i in range(64):
        for j in range(i):
            if (h ^ FLIPS[i] ^ FLIPS[j]) in hashes:
                return True
    return False


def read_member(entry, index):
    parts = index['parts']
    commit = index['source_commit']
    def url(disk):
        return ('https://huggingface.co/datasets/jzousz/GenImage/resolve/'
                + commit + '/' + parts[disk]['rfilename'])
    def read(disk, start, length):
        output = []
        while length:
            available = parts[disk]['size'] - start
            if available <= 0:
                start -= parts[disk]['size']
                disk += 1
                continue
            count = min(length, available)
            output.append(getrange(url(disk), start, start + count - 1))
            length -= count
            disk += 1
            start = 0
        return b''.join(output)
    filename_bytes = entry['name'].encode('utf-8')
    block = read(entry['disk'], entry['offset'], 30 + len(filename_bytes) + 4096 + entry['compressed'])
    header = struct.unpack('<4s5H3I2H', block[:30])
    if header[0] != b'PK\x03\x04':
        raise ValueError('Local header signature differs: ' + entry['name'])
    begin = 30 + header[-2] + header[-1]
    packed = block[begin:begin + entry['compressed']]
    if len(packed) != entry['compressed']:
        packed = read(entry['disk'], entry['offset']+begin, entry['compressed'])
    if entry['method'] == 8:
        content = zlib.decompress(packed, -15)
    elif entry['method'] == 0:
        content = packed
    else:
        raise ValueError('Unsupported ZIP compression: ' + str(entry['method']))
    if len(content) != entry['size'] or zlib.crc32(content) & 0xffffffff != entry['crc']:
        raise ValueError('Member length or CRC differs: ' + entry['name'])
    return content


def main():
    os.nice(19)
    audit = json.loads((B/'format_audit_v19/runs/status.json').read_text())
    if audit.get('stage') != 'complete' or not audit.get('complete'):
        raise RuntimeError('Paired format audit must complete first')
    if not json.loads((R/'runs/inventory_status.json').read_text())['complete']:
        raise RuntimeError('Source inventory incomplete')
    old = json.loads((B/'runs/real_manifest.json').read_text())
    test = json.loads((B/'runs/test_manifest.json').read_text())
    if len(old) != 8000 or len(test) != 100000:
        raise ValueError('Existing real/test population changed')
    testnames = {Path(x['source_id']).name.lower() for x in test}
    testsha = {x['sha256'] for x in test}
    cache = R/'runs/existing_dhash_cache.npz'
    cache_key = (sha(B/'runs/test_manifest.json'),sha(B/'runs/real_manifest.json'))
    if cache.exists():
        with np.load(cache,allow_pickle=False) as data:
            if tuple(data['manifest_sha256']) != cache_key:
                raise ValueError('Existing dHash cache provenance changed')
            testhash = set(int(v) for v in data['test_dhash64'])
            oldhash = set(int(v) for v in data['real_dhash64'])
    else:
        state('hashing_existing_images', completed=0, total=len(old)+len(test))
        with cf.ThreadPoolExecutor(2) as pool:
            testhash = set(pool.map(old_image_info, test))
            oldhash = set(pool.map(old_image_info, old))
        tmp = cache.with_suffix('.partial')
        with tmp.open('wb') as f:
            np.savez_compressed(f,manifest_sha256=np.array(cache_key),
                                test_dhash64=np.fromiter(testhash,dtype=np.uint64),
                                real_dhash64=np.fromiter(oldhash,dtype=np.uint64))
        tmp.replace(cache)
    # Old references already passed the frozen test-overlap audit.
    known_hash = oldhash.copy()
    known_sha = {x['sha256'] for x in old}
    known_names = {Path(x['source_id']).name.lower() for x in old}
    state('downloading_diverse_real', completed=0, target=TARGET_PER_FAMILY*len(FAMILIES))
    allrows = []
    for family in FAMILIES:
        index = json.loads((R/'indices'/(family+'.json')).read_text())
        accepted = []
        family_dir = R/'data'/family
        family_dir.mkdir(parents=True, exist_ok=True)
        def one(entry):
            suffix = Path(entry['name']).suffix.lower()
            target = family_dir/(hashlib.sha256(entry['name'].encode()).hexdigest()+suffix)
            content = target.read_bytes() if target.exists() else b''
            cached_valid = len(content) == entry['size'] and zlib.crc32(content) & 0xffffffff == entry['crc']
            if not cached_valid:
                content = read_member(entry, index)
            w, h, fmt, dh = image_info(content)
            return entry, target, content, w, h, fmt, dh, hashlib.sha256(content).hexdigest(), not cached_valid
        entries=index['candidates']
        with cf.ThreadPoolExecutor(6) as pool:
            window=min(128,len(entries))
            pending={i:pool.submit(one,entries[i]) for i in range(window)}
            next_submit=window
            for i,entry in enumerate(entries):
                future=pending.pop(i)
                if next_submit<len(entries):
                    pending[next_submit]=pool.submit(one,entries[next_submit])
                    next_submit+=1
                try:
                    _,target,content,w,h,fmt,dh,digest,needs_write=future.result()
                except Exception as error:
                    write(R/'runs/range_rejections'/
                          (hashlib.sha256(entry['name'].encode()).hexdigest()+'.json'),
                          dict(source_id=entry['name'],candidate_index=i,error=repr(error)))
                    continue
                name=Path(entry['name']).name.lower()
                if name not in testnames and name not in known_names and digest not in testsha and digest not in known_sha:
                    if not near(dh,testhash) and not near(dh,known_hash):
                        if needs_write:
                            tmp=target.with_suffix(target.suffix+'.partial')
                            tmp.write_bytes(content)
                            tmp.replace(target)
                        row=dict(path=str(target),source='GenImage_'+family+'_train_real',
                                 source_id=entry['name'],group_id=name,sha256=digest,
                                 width=w,height=h,format=fmt,label=0,
                                 pixel_storage='original_image',dhash64=f'{dh:016x}')
                        accepted.append(row)
                        known_names.add(name)
                        known_sha.add(digest)
                        known_hash.add(dh)
                if (i+1)%64==0 or len(accepted)==TARGET_PER_FAMILY:
                    write(R/'runs'/(family+'_accepted.json'),accepted)
                    state('downloading_diverse_real',family=family,completed=len(allrows)+len(accepted),
                          target=TARGET_PER_FAMILY*len(FAMILIES),candidates_examined=i+1)
                if len(accepted)==TARGET_PER_FAMILY:
                    break
            for future in pending.values():
                future.cancel()
        if len(accepted) < TARGET_PER_FAMILY:
            raise ValueError('Insufficient disjoint real images for '+family+': '+str(len(accepted)))
        allrows.extend(accepted)
    write(R/'runs/new_real_manifest.json', allrows)
    write(R/'runs/combined_real_manifest.json', old+allrows)
    report = dict(complete=True, old_real=len(old), added_real=len(allrows),
                  total_real=len(old)+len(allrows), test_images=len(test),
                  families={family:TARGET_PER_FAMILY for family in FAMILIES},
                  excluded_by='source basename, SHA256 and 64-bit dHash Hamming <=2',
                  reference_overlap_checked=True, labels_or_scores_used_for_selection=False,
                  test_manifest_sha256=sha(B/'runs/test_manifest.json'),
                  real_manifest_sha256=sha(R/'runs/combined_real_manifest.json'))
    write(R/'runs/acquisition_verification.json', report)
    state('complete', complete=True, completed=len(allrows), target=len(allrows))
    print('DIVERSE_REAL_READY', len(allrows), 'combined', len(old)+len(allrows), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        state('needs_attention', complete=False, error=repr(error))
        raise
