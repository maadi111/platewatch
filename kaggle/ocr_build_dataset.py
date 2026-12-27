# Builds the plate-OCR training set on Kaggle from two sources:
#   mine: 629 hand-labelled crops (labels_raw.txt, crops/ made by scripts/label_prep_kaggle.py)
#   cam:  uzairahmad1434/pakistani-number-plate (Karachi traffic-camera crops with text labels, Apache 2.0)
# The split is by plate, and the hand-labelled test plates stay the same as in earlier rounds.
# fast-plate-ocr joins the CSV folder and image_path as strings, so every path must be relative.
import os, re, csv, glob, random, collections, cv2, numpy as np
IN = '/kaggle/input'
PAT = re.compile('^[A-Z]{1,4}[0-9]{1,6}$')
os.makedirs('ds/img', exist_ok=True)
samples = []
stats = collections.Counter()
ocr = None
for r, d, f in os.walk(IN):
    if os.path.basename(r) == 'ocr_data1':
        ocr = r
if not os.path.exists('ds/cam'):
    os.symlink(ocr + '/crops', 'ds/cam')
for l in open(ocr + '/labels.txt'):
    parts = l.rstrip(chr(10)).split(chr(9))
    if len(parts) < 2:
        continue
    text = re.sub('[^A-Z0-9]', '', parts[1].upper())
    stats['cam_rows'] += 1
    p = ocr + '/crops/' + parts[0]
    if not PAT.match(text) or len(text) > 9 or not os.path.exists(p):
        stats['cam_skipped'] += 1
        continue
    samples.append(dict(src='cam', path=p, text=text, key=text, yr=0, orig=parts[0]))
    stats['cam_ok'] += 1
mine = collections.defaultdict(list)
for p in open('labels_raw.txt').read().split():
    n, t = p.split(':')
    parts = t.split('-')
    key = parts[0] + parts[-1]
    mine[key].append(dict(src='mine', path='crops/%04d.png' % int(n), text=''.join(parts), key=key, yr=int(len(parts) == 3), orig=n, n=int(n)))
old = sorted(q for q in mine if min(s['n'] for s in mine[q]) < 480)
new = sorted(q for q in mine if q not in old)
random.Random(1).shuffle(old)
random.Random(2).shuffle(new)
def cut(keys, a, b):
    i = int(len(keys) * a)
    j = int(len(keys) * b)
    return keys[:i], keys[i:j], keys[j:]
o = cut(old, 0.65, 0.8)
w = cut(new, 0.65, 0.8)
where = {}
for name, ks in [('train', o[0] + w[0]), ('val', o[1] + w[1]), ('test', o[2] + w[2])]:
    for q in ks:
        where[q] = name
test_texts = set()
for q, ss in mine.items():
    if where[q] == 'test':
        test_texts.add(q)
        for s in ss:
            test_texts.add(s['text'])
other = sorted(set(s['key'] for s in samples if s['key'] not in where))
random.Random(3).shuffle(other)
c = cut(other, 0.8, 0.9)
for name, ks in [('train', c[0]), ('val', c[1]), ('test', c[2])]:
    for q in ks:
        where[q] = name
allr = [s for ss in mine.values() for s in ss] + samples
split = collections.defaultdict(list)
for s in allr:
    sp = where[s['key']]
    if s['src'] != 'mine' and sp != 'test' and (s['text'] in test_texts or s['key'] in test_texts):
        sp = 'test'
        stats['moved_to_test'] += 1
    split[sp].append(s)
os.makedirs('ft3', exist_ok=True)
for name in ['train', 'val', 'test']:
    f = open('ft3/' + name + '.csv', 'w', newline='')
    wr = csv.writer(f)
    wr.writerow(['image_path', 'plate_text'])
    m = open('ft3/' + name + '_meta.txt', 'w')
    for s in split[name]:
        wr.writerow(['../ds/cam/' + s['orig'] if s['src'] == 'cam' else '../' + s['path'], s['text']])
        m.write('%s %s %d %s %s' % (s['path'], s['text'], s['yr'], s['key'], s['src']) + chr(10))
    f.close()
    m.close()
    cnt = collections.Counter(s['src'] for s in split[name])
    print(name, 'crops', len(split[name]), 'plates', len(set(s['key'] for s in split[name])), dict(cnt), 'with_year', sum(s['yr'] for s in split[name]))
print(dict(stats))
print('unique plates', dict((src, len(set(s['key'] for s in allr if s['src'] == src))) for src in ['mine', 'cam']))
random.Random(0).shuffle(samples)
for tag in ['cam']:
    tiles = []
    for s in [x for x in samples if x['src'] == tag][:24]:
        t = cv2.resize(cv2.imread(s['path']), (300, 150))
        t = cv2.copyMakeBorder(t, 0, 34, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(t, s['text'], (5, 176), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        tiles.append(t)
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite('sheet_' + tag + '.jpg', np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
