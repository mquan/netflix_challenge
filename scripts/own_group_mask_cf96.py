"""Paired CF96 projection fine-tunes on a user-disjoint, exposure-matched ProbeX panel."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from torch import nn

import own_anchor_context as anchor
import own_cf_context as cf
import own_full_context as full
import own_neighbor_experiment as ne
import own_retained_history as retained

OUT = Path("artifacts/own-group-mask-cf96-20261127")
RECEIPT = Path("experiments/OWN-group-mask-cf96-20261127.json")
SEED = 271196
PROTOCOL = dict(seed=SEED, train_users=48000, development_users=40000, reserved_users=80000,
                epochs=3, batch_rows=512, learning_rate=0.00010,
                common_start="Locally trained trainx CF96 epoch 95. Update encoder projection, hidden bias and decoder projection only.",
                arms="Identical user order, held ProbeX targets, optimizer and loss. Control uses a uniform random context length from the remaining history. Challenger sees trainx plus the designated visible ProbeX peers.",
                training_context="One fixed mask per training user. Both arms use the same target group throughout.",
                weighting="Match qualifying row mass by original-Probe peer counts 0,1,2,3,4,5+ and nearest peer gap 0,1-7,8-30,31+ days. Normalize over supported cells.",
                baseline="Convex blend of native CF96 with visible peers, random-prefix arm, J2 and five original-Probe masked-history predictions. Fit only on development users.",
                decision="Advance to a frozen current-ensemble qualifying comparison only for lower weighted RMSE both overall and on 2+ peers in the reserved users.",
                uncertainty="1000 paired whole-user bootstrap replicates with frozen development coefficients.")


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def grid(users, n):
    order = users.argsort(kind="stable")
    counts = np.bincount(users, minlength=n)
    starts = counts.cumsum() - counts
    table = np.full((n, counts.max()), -1, dtype="i")
    table[users[order], np.arange(len(order)) - starts[users[order]]] = order
    return table


def cells(count, gap):
    return np.minimum(count, 5) * 4 + np.searchsorted([0, 7, 30], gap)


class Panel:
    def __init__(self):
        self.s = cf.checkpoint("trainx")
        self.encoding = self.s["a"].cumsum(axis=0, dtype=float).astype("f")
        self.items, self.days, self.ratings, counts = [
            ne.history("trainx", k) for k in ("item_idxs", "dates", "ratings", "user_cnts")]
        self.offset = np.r_[0, counts.cumsum()]
        self.mean = self.days.mean(dtype=float)
        self.std = np.sqrt(sum(((self.days[j:j+1000000].astype(float)-self.mean)**2).sum()
                               for j in range(0, len(self.days), 1000000))/len(self.days))
        self.u, self.m, self.d, self.y = [ne.history("probex", k) for k in
                                          ("user_idxs", "item_idxs", "dates", "ratings")]
        self.rows = grid(self.u, len(counts))
        ou, _, od, self.joint = anchor.old_probe()
        self.original = retained.map_rows()
        self.old_rows = grid(ou, len(counts))
        self.old_day = od
        self.already_seen = np.ones(len(ou), bool)
        self.already_seen[self.original] = False
        qu, qd = [ne.history("qual", k) for k in ("user_idxs", "dates")]
        self.mass = np.zeros(24)
        for j in range(0, len(qu), 32768):
            p = self.old_rows[qu[j:j+32768]]
            gap = np.where(p >= 0, abs(od[p] - qd[j:j+32768,None]), 9999).min(1)
            self.mass += np.bincount(cells((p >= 0).sum(1), gap), minlength=24)
        self.mass /= len(qu)

    def sample(self, users, train):
        rng = np.random.default_rng(SEED + (1 if train else 2))
        rows, normal, prefix, native, drift, bins = [], [], [], [], [], []
        for u in users:
            candidates = self.rows[u]
            candidates = rng.permutation(candidates[candidates >= 0])
            cut = rng.integers(len(candidates))
            visible, hidden = candidates[:cut], candidates[cut:]
            lo, hi = self.offset[u:u+2]
            m, r = self.items[lo:hi], self.ratings[lo:hi]
            assert not np.isin(self.m[candidates], m, assume_unique=True).any()
            original = self.encoding[r-1, m]
            count = len(original)
            total = original.sum(axis=0, dtype=float).astype("f")
            extra = self.encoding[self.y[visible]-1, self.m[visible]]
            normal.append((total + extra.sum(0)) / np.sqrt(max(1, count+cut)))
            native.append(total / np.sqrt(max(1, count)))
            if train:
                combined = np.concatenate((original, extra))
                size = rng.integers(len(combined)+1)
                idx = rng.choice(len(combined), size=size, replace=False)
                prefix.append(combined[idx].sum(0) / np.sqrt(max(1, size)))
            mean = self.days[lo:hi].mean() if count else self.mean
            diff = (self.d[hidden] - mean) / self.std
            drift.extend(np.sign(diff)*abs(diff)**0.4)
            old = self.old_rows[u]
            old = old[(old >= 0) & self.already_seen[old]]
            dates = np.r_[self.old_day[old], self.d[visible]]
            gaps = abs(self.d[hidden,None] - dates).min(1) if len(dates) else np.full(len(hidden),9999)
            bins.extend(cells(len(dates), gaps))
            rows.append(hidden)
        lengths = list(map(len, rows))
        return dict(rows=np.concatenate(rows), slot=np.repeat(np.arange(len(rows)), lengths),
                    normal=np.asarray(normal,"f"), native=np.asarray(native,"f"),
                    prefix=np.asarray(prefix,"f"), drift=np.asarray(drift,"f"), cell=np.asarray(bins))


class Projection(nn.Module):
    def __init__(self, s):
        super().__init__()
        for k in ("enc_proj","enc_bias","dec_proj"):
            setattr(self, k, nn.Parameter(torch.tensor(s[k])))

    def forward(self, x, output, bias):
        h = (x @ self.enc_proj.T + self.enc_bias).tanh()
        z = h @ self.dec_proj.T
        return ((z[:,None,:] * output).sum(2) + bias).cumsum(1)


def logits(panel, data, model, ids, key):
    rows = data["rows"][ids]
    m, u, s = panel.m[rows], panel.u[rows], panel.s
    bias = (s["b"][:,m]+s["user_bias"][:,u]+s["user_drift"][:,u]*data["drift"][ids]).T
    return model(torch.from_numpy(data[key][data["slot"][ids]]),
                 torch.from_numpy(s["p"][:,m].transpose(1,0,2)),torch.from_numpy(bias))


def mean_score(scores):
    return scores.softmax(1) @ torch.arange(1,6,dtype=torch.float32)


def train_arm(panel, data, key):
    rng = np.random.default_rng(SEED)
    model = Projection(panel.s)
    opt = torch.optim.AdamW(model.parameters(), lr=PROTOCOL["learning_rate"], weight_decay=.008)
    for _ in range(PROTOCOL["epochs"]):
        order = rng.permutation(len(data["rows"]))
        for j in range(0,len(order),PROTOCOL["batch_rows"]):
            ids = order[j:j+PROTOCOL["batch_rows"]]
            scores = logits(panel,data,model,ids,key)
            y = torch.tensor(panel.y[data["rows"][ids]].astype(int))
            levels = torch.arange(1,6)
            low = scores.logcumsumexp(1)-scores
            high = scores.flip([1]).logcumsumexp(1).flip([1])-scores
            ordinal = (low*(levels<=y[:,None]) + high*(levels>=y[:,None])).sum(1)
            loss = (.9*ordinal+.05*(mean_score(scores)-y).square()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def predict(panel, data, model, key="normal"):
    output = []
    for j in range(0,len(data["rows"]),1024):
        ids = np.arange(j,min(j+1024,len(data["rows"])))
        output.append(mean_score(logits(panel,data,model,ids,key)).numpy())
    return np.concatenate(output)


def row_weights(data, mass):
    n = np.bincount(data["cell"], minlength=24)
    return (mass/n.clip(1))[data["cell"]]


def compare(y, base, candidate, weights, users):
    group = np.unique(users,return_inverse=True)[1]
    sums = np.column_stack([np.bincount(group,weights=z) for z in
                            (weights, weights*(base-y)**2, weights*(candidate-y)**2)])
    def score(s):
        return np.sqrt(s[1:]/s[0])
    a,b = score(sums.sum(0))
    rng = np.random.default_rng(SEED)
    deltas = []
    for _ in range(1000):
        p,q = score(sums[rng.integers(len(sums),size=len(sums))].sum(0))
        deltas.append(q-p)
    return dict(rows=len(y), users=len(sums), control=a, challenger=b, change=b-a,
                interval95=np.quantile(deltas,[.025,.975]).tolist())


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/"protocol.json",PROTOCOL)
    torch.set_num_threads(3)
    panel = Panel()
    users = np.random.default_rng(SEED).permutation(np.flatnonzero(panel.rows[:,0]>=0))
    a,b,c = (PROTOCOL[k] for k in ("train_users","development_users","reserved_users"))
    training = panel.sample(users[:a],True)
    print("training targets",len(training["rows"]),flush=True)
    models = [Projection(panel.s).eval()]
    for key in ("prefix","normal"):
        models.append(train_arm(panel,training,key))
        torch.save(models[-1].state_dict(),OUT/(key+".pt"))
    del training
    known = full.cf96("probex")
    history,_,_ = retained.read_pairs()
    result = dict(protocol=PROTOCOL, qualifying_exposure_mass=panel.mass.tolist(),
                  training_users=a, baseline_inputs=["peer-visible CF96","random-prefix CF96","J2",*retained.MODELS])
    for role, selected in (("development",users[a:a+b]),("reserved",users[a+b:a+b+c])):
        data = panel.sample(selected,False)
        rows = data["rows"]
        exact = predict(panel,data,models[0],"native")
        error = float(np.max(abs(exact-known[rows])))
        assert error < .0003,error
        native, control, challenger = [predict(panel,data,m) for m in models]
        x = np.column_stack([native,control,panel.joint[panel.original[rows]],history[rows,:5]]).astype(float)
        y = panel.y[rows].astype(float)
        w = row_weights(data,panel.mass)
        direction = challenger.astype(float)-control
        if role=="development":
            n = x.shape[1]
            fit = minimize(lambda v: np.average((x@v-y)**2,weights=w),np.ones(n)/n,
                           bounds=[(0,1)]*n,constraints=[dict(type="eq",fun=lambda v:v.sum()-1)],
                           method="SLSQP", options=dict(ftol=1e-13))
            assert fit.success,fit.message
            mix = fit.x
            dose = float(np.clip(np.dot(w*direction,y-x@mix)/np.dot(w*direction,direction),0,1))
            save(OUT/"frozen-weights.json",dict(baseline=mix.tolist(),coefficient=dose))
        base = x@mix
        proposal = (base+dose*direction).clip(1,5)
        cells_seen = np.bincount(data["cell"], minlength=24)
        rec = dict(replay_error=error, rows=len(y), users=len(selected), exposure_cells=cells_seen.tolist(),
                   qualifying_mass_covered=panel.mass[cells_seen>0].sum(),groups={},
                   raw_control_rmse=np.sqrt(np.average((control-y)**2,weights=w)),
                   raw_challenger_rmse=np.sqrt(np.average((challenger-y)**2,weights=w)))
        u = panel.u[rows]
        for name,mask in (("overall",w>0),("zero",data["cell"]//4==0),
                          ("one",data["cell"]//4==1),("two_plus",data["cell"]//4>=2)):
            rec["groups"][name]=compare(y[mask],base[mask],proposal[mask],w[mask],u[mask])
        result[role]=rec
        np.savez_compressed(OUT/(role+".npz"),rows=rows,users=u,cell=data["cell"],weights=w,y=y,
                            baseline=base,control=control,challenger=challenger,proposal=proposal)
        print(role,rec["groups"]["overall"],flush=True)
    result.update(coefficient=dose,baseline_weights=mix.tolist(),
                  advance=all(rec["groups"][k]["change"]<0 for k in ("overall","two_plus")),
                  checkpoint_manifest_sha256=ne.sha(cf.MAN),script_sha256=ne.sha(Path(__file__)))
    save(RECEIPT,result)


if __name__=="__main__":
    main()
