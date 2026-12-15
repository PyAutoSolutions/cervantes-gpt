"""GPT de caracteres escrito desde cero: solo NumPy, forward y backward a mano."""
import numpy as np

def gelu(a):
    c = np.sqrt(2/np.pi)
    u = c*(a + 0.044715*a**3)
    th = np.tanh(u)
    return 0.5*a*(1+th), th

def gelu_back(a, th, dg):
    c = np.sqrt(2/np.pi)
    du = c*(1 + 3*0.044715*a**2)
    return dg*(0.5*(1+th) + 0.5*a*(1-th**2)*du)

def ln_fwd(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    var = (xc**2).mean(-1, keepdims=True)
    rstd = 1/np.sqrt(var+eps)
    xh = xc*rstd
    return xh*g + b, (xh, rstd)

def ln_back(dout, g, cache):
    xh, rstd = cache
    dg = (dout*xh).reshape(-1, xh.shape[-1]).sum(0)
    db = dout.reshape(-1, xh.shape[-1]).sum(0)
    dxh = dout*g
    dx = rstd*(dxh - dxh.mean(-1, keepdims=True) - xh*(dxh*xh).mean(-1, keepdims=True))
    return dx, dg, db

def init_params(V, C, L, T, seed=0, dtype=np.float32):
    r = np.random.default_rng(seed)
    p = {'wte': r.normal(0, 0.02, (V, C)), 'wpe': r.normal(0, 0.01, (T, C)),
         'lnf_g': np.ones(C), 'lnf_b': np.zeros(C), 'wout': r.normal(0, 0.02, (C, V))}
    for l in range(L):
        p[f'{l}.ln1_g'] = np.ones(C); p[f'{l}.ln1_b'] = np.zeros(C)
        p[f'{l}.wqkv'] = r.normal(0, 0.02, (C, 3*C))
        p[f'{l}.wo'] = r.normal(0, 0.02/np.sqrt(2*L), (C, C))
        p[f'{l}.ln2_g'] = np.ones(C); p[f'{l}.ln2_b'] = np.zeros(C)
        p[f'{l}.w1'] = r.normal(0, 0.02, (C, 4*C))
        p[f'{l}.w2'] = r.normal(0, 0.02/np.sqrt(2*L), (4*C, C))
    return {k: v.astype(dtype) for k, v in p.items()}

def forward(p, idx, H, L, targets=None, keep_att=False):
    B, T = idx.shape
    C = p['wte'].shape[1]; D = C//H
    x = p['wte'][idx] + p['wpe'][:T]
    mask = np.triu(np.full((T, T), -1e9, dtype=x.dtype), 1)
    caches = []; atts = []
    for l in range(L):
        h, c1 = ln_fwd(x, p[f'{l}.ln1_g'], p[f'{l}.ln1_b'])
        qkv = h @ p[f'{l}.wqkv']
        q, k, v = [z.reshape(B, T, H, D).transpose(0, 2, 1, 3) for z in np.split(qkv, 3, -1)]
        att = (q @ k.transpose(0, 1, 3, 2))/np.sqrt(D) + mask
        att = att - att.max(-1, keepdims=True)
        P = np.exp(att); P /= P.sum(-1, keepdims=True)
        y = (P @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
        x2 = x + y @ p[f'{l}.wo']
        h2, c2 = ln_fwd(x2, p[f'{l}.ln2_g'], p[f'{l}.ln2_b'])
        a = h2 @ p[f'{l}.w1']
        g, th = gelu(a)
        x3 = x2 + g @ p[f'{l}.w2']
        caches.append((h, c1, q, k, v, P, y, h2, c2, a, g, th))
        if keep_att: atts.append(P)
        x = x3
    hf, cf = ln_fwd(x, p['lnf_g'], p['lnf_b'])
    logits = hf @ p['wout']
    if targets is None:
        return logits, atts
    m = logits.max(-1, keepdims=True)
    lse = np.log(np.exp(logits - m).sum(-1, keepdims=True)) + m
    logp = logits - lse
    loss = -np.take_along_axis(logp, targets[..., None], -1).mean()
    return loss, (idx, caches, hf, cf, logp)

def backward(p, cache, targets, H, L):
    idx, caches, hf, cf, logp = cache
    B, T = idx.shape
    C = p['wte'].shape[1]; D = C//H
    gr = {}
    dlog = np.exp(logp)
    np.put_along_axis(dlog, targets[..., None], np.take_along_axis(dlog, targets[..., None], -1) - 1, -1)
    dlog /= (B*T)
    gr['wout'] = hf.reshape(-1, C).T @ dlog.reshape(-1, dlog.shape[-1])
    dx, gr['lnf_g'], gr['lnf_b'] = ln_back(dlog @ p['wout'].T, p['lnf_g'], cf)
    for l in reversed(range(L)):
        h, c1, q, k, v, P, y, h2, c2, a, g, th = caches[l]
        # MLP
        gr[f'{l}.w2'] = g.reshape(-1, 4*C).T @ dx.reshape(-1, C)
        da = gelu_back(a, th, dx @ p[f'{l}.w2'].T)
        gr[f'{l}.w1'] = h2.reshape(-1, C).T @ da.reshape(-1, 4*C)
        dh2 = da @ p[f'{l}.w1'].T
        d, gr[f'{l}.ln2_g'], gr[f'{l}.ln2_b'] = ln_back(dh2, p[f'{l}.ln2_g'], c2)
        dx = dx + d
        # Atención
        gr[f'{l}.wo'] = y.reshape(-1, C).T @ dx.reshape(-1, C)
        dy = (dx @ p[f'{l}.wo'].T).reshape(B, T, H, D).transpose(0, 2, 1, 3)
        dP = dy @ v.transpose(0, 1, 3, 2)
        dv = P.transpose(0, 1, 3, 2) @ dy
        datt = P*(dP - (dP*P).sum(-1, keepdims=True))/np.sqrt(D)
        dq = datt @ k
        dk = datt.transpose(0, 1, 3, 2) @ q
        dqkv = np.concatenate([z.transpose(0, 2, 1, 3).reshape(B, T, C) for z in (dq, dk, dv)], -1)
        gr[f'{l}.wqkv'] = h.reshape(-1, C).T @ dqkv.reshape(-1, 3*C)
        d, gr[f'{l}.ln1_g'], gr[f'{l}.ln1_b'] = ln_back(dqkv @ p[f'{l}.wqkv'].T, p[f'{l}.ln1_g'], c1)
        dx = dx + d
    gr['wpe'] = np.zeros_like(p['wpe']); gr['wpe'][:T] = dx.sum(0)
    gr['wte'] = np.zeros_like(p['wte']); np.add.at(gr['wte'], idx, dx)
    return gr
