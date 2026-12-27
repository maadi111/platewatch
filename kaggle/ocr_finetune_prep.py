import csv, os, random, collections
pairs = [p.split(':') for p in open('labels_raw.txt').read().split()]
groups = collections.defaultdict(list)
for n, t in pairs:
    parts = t.split('-')
    groups[parts[0] + parts[-1]].append((int(n), ''.join(parts), len(parts) == 3))
# plates first labelled in round 1 (crops 0-479) keep their round-1 split, so results stay comparable
old = sorted(k for k in groups if min(g[0] for g in groups[k]) < 480)
new = sorted(k for k in groups if k not in old)
random.Random(1).shuffle(old)
random.Random(2).shuffle(new)
def cut(keys):
    a = int(len(keys) * 0.65)
    b = int(len(keys) * 0.8)
    return keys[:a], keys[a:b], keys[b:]
o = cut(old)
w2 = cut(new)
split = dict(train=o[0] + w2[0], val=o[1] + w2[1], test=o[2] + w2[2])
os.makedirs('ft', exist_ok=True)
for name, ks in split.items():
    f = open('ft/' + name + '.csv', 'w', newline='')
    w = csv.writer(f)
    w.writerow(['image_path', 'plate_text'])
    m = open('ft/' + name + '_meta.txt', 'w')
    c = 0
    y = 0
    for k in ks:
        for n, text, yr in groups[k]:
            w.writerow(['../crops/%04d.png' % n, text])
            m.write('%d %s %d %s' % (n, text, int(yr), k) + chr(10))
            c += 1
            y += int(yr)
    f.close()
    m.close()
    print(name, 'plates', len(ks), 'crops', c, 'with_year', y)
