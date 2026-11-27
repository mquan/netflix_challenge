"""Estimate a viewer's changing preference for a release era from their observed ratings."""
from pathlib import Path

import numpy as np

from own_epoch23_factor_regularization import RESULT as PARENT
from own_integrated_anchor import freeze, joint, ne, ret, save, screen, stable

RESULT = Path('experiments/OWN-viewer-era-drift-20261127.json')
ROOT = Path('artifacts/own-viewer-era-drift-20261127')


def direction(train, query, popularity=False):
    ratings = ne.history(train, 'ratings')
    movie = ne.history(train, 'item_idxs')
    day = ne.history(train, 'dates')
    counts = ne.history(train, 'item_cnts')
    era = np.searchsorted([1970,1985,1995,2000],ne.history(train,'item_years'))
    total = np.zeros(len(counts))
    for i in range(0,len(ratings),1_000_000):
        sl = slice(i,i+1_000_000)
        total += np.bincount(movie[sl],weights=ratings[sl],minlength=len(counts))
    mean = (total+15*ratings.mean())/(counts+15.)
    if popularity:
        # Fixed log-spaced support groups, calculated on the training partition.
        era = np.searchsorted([200,1000,5000,25000],counts)
    user = ne.history(query,'user_idxs')
    order = np.argsort(user,kind='stable')
    qu = user[order]
    qi = ne.history(query,'item_idxs')[order]
    qd = ne.history(query,'dates')[order]
    uc = ne.history(train,'user_cnts')
    offsets = np.r_[0,np.cumsum(uc,dtype=np.int64)]
    sorted_train = ne.history(train,'user_idxs')
    assert offsets[-1] == len(ratings)
    periods = int(max(day.max(),qd.max()))//180+1
    dist = np.abs(np.arange(periods)[:,None]-np.arange(periods))
    kernel = np.exp(-dist/1.2)
    output = np.empty(len(user))
    for lo in range(0,len(uc),2048):
        hi = min(len(uc),lo+2048)
        rows = slice(offsets[lo],offsets[hi])
        u = sorted_train[rows].astype(np.int64)-lo
        assert u.min()>=0 and u.max()<hi-lo
        key = (u*5 + era[movie[rows]])*periods + day[rows]//180
        dims = (hi-lo,5,periods)
        n = np.bincount(key,minlength=np.prod(dims)).reshape(dims)
        s = np.bincount(key,weights=ratings[rows]-mean[movie[rows]],minlength=np.prod(dims)).reshape(dims)
        a,b = np.searchsorted(qu,[lo,hi])
        uu,ee,pp = qu[a:b]-lo,era[qi[a:b]],qd[a:b]//180
        def affinities(sums, mass):
            bias = sums.sum(axis=1)/(mass.sum(axis=1)+12.)
            return sums[uu,ee]/(mass[uu,ee]+12.) - bias[uu]
        full = affinities(s.sum(axis=2),n.sum(axis=2))
        near_s,near_n = s@kernel,n@kernel
        local = near_s[uu,ee,pp]/(near_n[uu,ee,pp]+12.)
        local -= near_s.sum(axis=1)[uu,pp]/(near_n.sum(axis=1)[uu,pp]+12.)
        output[order[a:b]] = local-full
    return output


def main(popularity=False):
    parent = stable.read(PARENT)
    assert ne.sha(parent['known_vector']) == parent['known_sha256']
    delta = direction('trainx','probex',popularity)
    held,ctrl,score,w,ok = screen(parent,np.load(parent['known_vector']),delta)
    rec = dict(model=__doc__,parent_sha256=parent['selected_sha256'],control=ctrl,development=score,
               weights=w.tolist(),accepted=bool(ok))
    root = ROOT
    result = RESULT
    if popularity:
        root = Path(str(ROOT).replace('era-drift','popularity-drift'))
        result = Path(str(RESULT).replace('era-drift','popularity-drift'))
        rec['model'] = 'Viewer preference drift across movie rating-count groups'
    if ok:
        q = joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        freeze(root,rec,held,q,direction('fulltrain','qual',popularity),w)
    save(result,rec)
    print(score,ok,rec.get('qualifying'))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--popularity', action='store_true')
    main(parser.parse_args().popularity)
