"""Лёгкий запуск модели на numpy (без torch): помещается в 512 МБ памяти."""
import numpy as np


def _erf(x):
    # приближение Абрамовица-Стегана, ошибка около 1.5e-7
    s = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    return s * (1.0 - poly * np.exp(-x * x))


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x * 0.7071067811865476))


def _ln(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


class Engine:
    def __init__(self, d):
        f = lambda k: np.asarray(d[k]).astype(np.float32)
        self.V, self.B, self.L, self.H, self.E = [int(v) for v in d["cfg"]]
        self.wte, self.wpe = f("wte.weight"), f("wpe.weight")
        self.lnf_w, self.lnf_b = f("ln_f.weight"), f("ln_f.bias")
        self.layers = []
        for i in range(self.L):
            p = "blocks.%d." % i
            self.layers.append(dict(
                ln1w=f(p + "ln1.weight"), ln1b=f(p + "ln1.bias"),
                attn=np.ascontiguousarray(f(p + "attn.weight").T),
                proj=np.ascontiguousarray(f(p + "proj.weight").T),
                ln2w=f(p + "ln2.weight"), ln2b=f(p + "ln2.bias"),
                fc=np.ascontiguousarray(f(p + "fc.weight").T),
                out=np.ascontiguousarray(f(p + "out.weight").T),
            ))

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls({k: z[k] for k in z.files})

    def new_cache(self):
        hd = self.E // self.H
        return [[np.zeros((self.H, self.B, hd), np.float32), np.zeros((self.H, self.B, hd), np.float32)]
                for _ in range(self.L)]

    def step(self, ids, pos, cache):
        """Подаёт токены ids, начиная с позиции pos. Возвращает логиты следующего токена."""
        T = len(ids)
        H, E = self.H, self.E
        hd = E // H
        assert pos + T <= self.B, "контекст переполнен"
        x = self.wte[np.asarray(ids)] + self.wpe[pos:pos + T]
        for i, l in enumerate(self.layers):
            qkv = _ln(x, l["ln1w"], l["ln1b"]) @ l["attn"]
            q, k, v = [t.reshape(T, H, hd).transpose(1, 0, 2) for t in np.split(qkv, 3, axis=1)]
            ck, cv = cache[i]
            ck[:, pos:pos + T] = k
            cv[:, pos:pos + T] = v
            K, V = ck[:, :pos + T], cv[:, :pos + T]
            s = (q @ K.transpose(0, 2, 1)) / np.float32(np.sqrt(hd))
            if T > 1:
                qi = np.arange(T)[:, None] + pos
                kj = np.arange(pos + T)[None, :]
                s = np.where(kj > qi, np.float32(-1e30), s).astype(np.float32)
            s = s - s.max(-1, keepdims=True)
            s = np.exp(s)
            s = s / s.sum(-1, keepdims=True)
            a = (s @ V).transpose(1, 0, 2).reshape(T, E)
            x = x + a @ l["proj"]
            x = x + _gelu(_ln(x, l["ln2w"], l["ln2b"]) @ l["fc"]) @ l["out"]
        return self.wte @ _ln(x[-1], self.lnf_w, self.lnf_b)
