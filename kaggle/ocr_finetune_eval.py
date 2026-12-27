import sys, collections
from fast_plate_ocr import LicensePlateRecognizer
base = LicensePlateRecognizer('cct-s-v2-global-model')
tuned = LicensePlateRecognizer(onnx_model_path=sys.argv[1], plate_config_path='cfg/cct_s_v2_global_plate_config.yaml')
def read(m, p):
    r = m.run(p)[0]
    return str(getattr(r, 'plate', r)).replace('_', '')
def ls_ok(pred, key):
    L = key.rstrip('0123456789')
    S = key[len(L):]
    return pred == key or (pred.startswith(L) and pred.endswith(S) and len(pred) == len(key) + 2 and pred[len(L):].isdigit())
c = collections.defaultdict(collections.Counter)
plates = collections.defaultdict(list)
for l in open('ft3/' + sys.argv[2] + '_meta.txt'):
    path, text, yr, key, src = l.split()
    b = read(base, path)
    t = read(tuned, path)
    for g in [src, src + ('_year' if yr == '1' else '_noyear')]:
        c[g]['n'] += 1
        c[g]['base_full'] += b == text
        c[g]['tuned_full'] += t == text
        c[g]['base_ls'] += ls_ok(b, key)
        c[g]['tuned_ls'] += ls_ok(t, key)
    plates[src + ' ' + key].append(t == text)
    if t != text:
        print('MISS', src, path.split('/')[-1], 'truth', text, 'tuned', t, 'base', b)
for g in sorted(c):
    print(g, dict(c[g]))
for src in ['mine', 'cam']:
    v = [x for k, x in plates.items() if k.startswith(src + ' ')]
    print(src, 'plates', len(v), 'all_crops_right', sum(all(x) for x in v), 'any_crop_right', sum(any(x) for x in v))
