from common import *
r = Ref(); print("n", len(r.ids), "groups", len(np.unique(r.grp)), "folds", sorted(set(r.fold)))
print("10c replay wF1 %.7f (expected 0.8498566)" % wf1(r.y, r.R)); print("HP6 standalone %.4f" % wf1(r.y, r.h), "LP s42 %.4f" % wf1(r.y, r.lps[42]))
