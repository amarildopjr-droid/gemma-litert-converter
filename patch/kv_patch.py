"""Cache KV em int8 com escalas fixas (iguais as do arquivo oficial do litert-community).

O rascunhador MTP oficial le o cache KV do modelo principal e so aceita int8 [1,1,32003,256].
O conversor ja sabe montar cache int8 com escalas fixas (kv_cache_quant_config), mas a
exportacao HF nao repassa essa opcao. Aqui injetamos as escalas (JSON da variavel KV_SCALES_JSON,
formato {"scales": {"0": [k, v], ...}}) na criacao do cache.
"""
import json, os, sys


def apply():
    path = os.environ.get("KV_SCALES_JSON")
    if not path:
        print("[KV_PATCH] KV_SCALES_JSON nao definido; cache continua float", file=sys.stderr)
        return
    scales = {int(k): (float(v[0]), float(v[1])) for k, v in json.load(open(path))["scales"].items()}
    from litert_torch.generative.export_hf.core import cache as C
    orig = C.LiteRTLMCache.__dict__["create_from_config"].__func__

    def create_from_config(cls, model_config, export_config, **kwargs):
        kwargs.setdefault("kv_cache_quant_config", scales)
        return orig(cls, model_config, export_config, **kwargs)

    C.LiteRTLMCache.create_from_config = classmethod(create_from_config)
    print(f"[KV_PATCH] cache int8 com {len(scales)} escalas fixas: {sorted(scales)}", file=sys.stderr, flush=True)
