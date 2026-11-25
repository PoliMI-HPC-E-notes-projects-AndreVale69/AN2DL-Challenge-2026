"""Deliberately broken adapter used once to show the suite detects subtle regressions. Not a package."""
from impl_research import *  # noqa
import impl_research as _r, numpy as _np, torch as _t, math as _m
def d4_view(x, v):                      # flip on the wrong axis (vertical instead of horizontal)
    if v >= 4: x = _t.flip(x, (-2,))
    return _t.rot90(x, v % 4, (-2, -1))
def dell_lr_factor(ep):                 # cosine over 12 instead of 11 intervals
    return min(1, ep / 2) * (.1 + .9 * (1 + _m.cos(_m.pi * (ep - 1) / 12)) / 2)
def preprocess_efficientnet(ids):       # bilinear instead of bicubic would be typical; here: ImageNet mean
    x = _r.preprocess_efficientnet(ids); return ((x * .5 + .5) - .485) / .229
def score(y, p):                        # macro F1 without labels=arange(10)
    from sklearn.metrics import f1_score
    q = _np.asarray(p).argmax(1); s = _r.score(y, p); s['macro_f1'] = f1_score(y, q, average='macro'); return s
