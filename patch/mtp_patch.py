"""Correcao experimental do conversor (litert-torch) para MTP + composto SDPA na GPU.

Sintoma: na assinatura "verify" (MTP), o composto de atencao otimizado recebe param_tensor=None
e a conversao quebra ("input must be a torch tensor. Got NoneType"). Os testes do proprio
litert-torch contornam isso copiando o param_tensor das entradas de "decode" para as de "verify".
Aqui fazemos o mesmo na exportacao: get_sample_inputs() passa a devolver o param_tensor tambem no verify.
"""
import importlib, sys

_MODS = [
    "litert_torch.generative.export_hf.core.exportable_module",
    "litert_torch.generative.export_hf.model_ext.gemma4.exportable_module",
]


def _fix(res):
    try:
        if not isinstance(res, dict) or "decode" not in res:
            return res
        din, ddyn = res["decode"]
        if "param_tensor" not in din:
            return res
        for k in list(res.keys()):
            if not str(k).startswith("verify"):
                continue
            vin, vdyn = res[k]
            if "param_tensor" in vin and vin["param_tensor"] is not None:
                continue
            vin = dict(vin)
            vin["param_tensor"] = din["param_tensor"]
            if isinstance(vdyn, dict) and vdyn and isinstance(ddyn, dict) and "param_tensor" in ddyn:
                vdyn = dict(vdyn)
                vdyn["param_tensor"] = ddyn["param_tensor"]
            res[k] = (vin, vdyn)
            print(f"[MTP_PATCH] param_tensor copiado de decode para {k}", file=sys.stderr, flush=True)
    except Exception as e:  # nunca derruba a conversao
        print(f"[MTP_PATCH] nao aplicado: {e!r}", file=sys.stderr, flush=True)
    return res


def _wrap(cls):
    orig = cls.__dict__.get("get_sample_inputs")
    if orig is None or getattr(orig, "_mtp_patched", False):
        return False

    def get_sample_inputs(self, *a, **kw):
        return _fix(orig(self, *a, **kw))

    get_sample_inputs._mtp_patched = True
    setattr(cls, "get_sample_inputs", get_sample_inputs)
    return True


def apply():
    n = 0
    for name in _MODS:
        try:
            m = importlib.import_module(name)
        except Exception as e:
            print(f"[MTP_PATCH] sem modulo {name}: {e!r}", file=sys.stderr)
            continue
        for obj in list(vars(m).values()):
            if isinstance(obj, type) and "get_sample_inputs" in obj.__dict__:
                if _wrap(obj):
                    n += 1
    print(f"[MTP_PATCH] classes ajustadas: {n}", file=sys.stderr, flush=True)
