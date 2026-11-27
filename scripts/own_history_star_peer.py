"""Use our original-rating history network to estimate which peer star outcomes were surprising."""
from pathlib import Path
import numpy as np
import torch
import history_model as history
import own_ordinal_peer_affinity as ordinal

OUT = Path('artifacts/own-history-star-peer-20261127')
PARENT = Path('experiments/OWN-ordinal-peer-affinity-20261127.json')
DESCRIPTION = ('Replay the HN1 history network on its original training context with no peer ratings '
               'added. Check every original Probe expectation against the archived forecast. Tilt its '
               'five-star probabilities to the common own-model anchor. Apply the previous ordinal '
               'peer features and role-specific target exclusion. Require lower pooled RMSE and four better folds.')


class Design(ordinal.geometry.Design):
    block = ordinal.Design.block

    def __init__(self):
        super().__init__()
        c = self.c
        ne, stable = ordinal.geometry.ne, ordinal.geometry.stable
        manifest = stable.read(ne.ROOT/'own-peer-replay-20261126/manifest.json')
        assert not manifest['qualifying_ratings_read'] and manifest['query_self_excluded']
        info = manifest['models']['HN1-history']
        assert ne.sha(info['receipt'])==info['receipt_sha256']
        receipt = stable.read(Path(info['receipt']))
        cmd = receipt['command']
        assert cmd[1]=='scripts/history_model.py' and cmd[cmd.index('--data')+1]=='data/processed/netflix.bin'
        assert '--init-model' not in cmd
        for tag in ('model','original_predictions'):
            assert ne.sha(info[tag]['path'])==info[tag]['sha256']
        assert info['model']==receipt['model_artifact'] and info['original_predictions']==receipt['predictions_artifact']
        reference = np.memmap(info['original_predictions']['path'],'<f4','r')
        assert len(reference)==c.n
        saved = torch.load(info['model']['path'],weights_only=False,map_location='cpu')
        cfg = saved['config']
        assert cfg['arm']=='history'
        net = history.HistoryNet(c.d['items'],cfg['rank'],cfg['hidden'])
        net.load_state_dict(saved['state']);net.eval()
        self.surprise = np.empty((c.n,4),'f')
        users = np.flatnonzero(c.anchors[:,0]>=0)
        stars = np.arange(1,6,dtype='f')
        max_error = 0.
        torch.set_num_threads(1)
        with torch.inference_mode():
            for start in range(0,len(users),384):
                u = users[start:start+384]
                grid = c.anchors[u]
                valid = grid>=0
                ix = grid.clip(min=0)
                batch = history.batch(c.d,u,None,cfg['context'],1,training=False)
                logits = net(torch.from_numpy(batch['token']),torch.from_numpy(batch['days']),
                             torch.from_numpy(c.m[ix].astype('int64')),torch.from_numpy(c.day[ix].astype('f')))
                prob = logits.softmax(-1).numpy()[valid]
                rows = ix[valid]
                max_error = max(max_error,float(abs(prob@stars-reference[rows]).max()))
                p = ordinal.messages.tilt(prob,self.anchor[rows].clip(1.05,4.95))
                observed = c.rows['rating'][rows,None]>stars[:4]
                self.surprise[rows] = observed-(1-np.cumsum(p[:,:4],axis=1))
        assert max_error<.0004, max_error
        print('HN1 maximum original Probe replay difference',max_error,flush=True)


if __name__=='__main__':
    ordinal.geometry.peer.run(Design,OUT,PARENT,DESCRIPTION)
