"""Estimate which model deviations are supported by a user's other visible ratings."""
from pathlib import Path
import numpy as np
import own_relative_rank_moments as ranks
import own_peer_moments as peer

OUT = Path('artifacts/own-peer-model-skill-20261127')
PARENT = Path('experiments/OWN-ordinal-peer-affinity-20261127.json')
DESCRIPTION = ('Measure the squared-error advantage of our J3, K1 and local Gaussian process '
               'forecasts over the common anchor on the user’s visible original Probe peers. '
               'Interact the shrunken relative advantage with each model’s target deviation. '
               'Estimate uniform and date-weighted advantages; remove the target and use '
               'matched visibility and the usual held-user admission rule.')


class Design(ranks.Design):
    def block(self,rows):
        c = self.c
        tab = c.anchors[c.u[rows]]
        ids = tab.clip(min=0)
        mask = (tab>=0)&(tab!=rows[:,None])
        if self.mode==1:
            mask &= c.seen[ids]
        else:
            assert self.mode==2
        a = self.anchor[rows]
        residual = c.rows['rating'][ids].astype(float)-self.anchor[ids]
        lag = np.abs(c.day[rows,None].astype(int)-c.day[ids].astype(int))
        features = [np.ones(len(rows)),a-3.5]
        for w in (mask,mask*(30/(30+lag))):
            mass = 2+w.sum(1)
            advantages, shifts = [], []
            for v in self.views[1:]:
                diff = v[ids]-self.anchor[ids]
                benefit = (w*diff*(2*residual-diff)).sum(1)/mass
                advantages.append(benefit)
                shifts.append(v[rows]-a)
            skill = np.column_stack(advantages)
            shift = np.column_stack(shifts)
            centered = skill-skill.mean(1,keepdims=True)
            features.extend((skill,skill*shift,centered*shift,skill*(a-3.5)[:,None],
                             (skill*shift).sum(1),1-2/mass))
        return np.column_stack(features),a


if __name__=='__main__':
    peer.run(Design,OUT,PARENT,DESCRIPTION)
