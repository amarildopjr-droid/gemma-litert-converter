"""Le as escalas int8 do cache KV do arquivo oficial (parte prefill_decode, assinatura decode).
Uso: python escalas_kv.py OFICIAL.litertlm GEN_DIR SAIDA.json"""
import glob, importlib.util, json, re, struct, sys
import tflite
ARQ, GEN, OUT = sys.argv[1:4]
p = [x for x in glob.glob(GEN + "/**/*.py", recursive=True) if "header_schema" in x][0]
sp = importlib.util.spec_from_file_location("schema", p); S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)
f = open(ARQ, "rb"); f.seek(24); fim = struct.unpack("<Q", f.read(8))[0]; f.seek(32)
sm = S.LiteRTLMMetaData.GetRootAs(f.read(fim - 32), 0).SectionMetadata()
for i in range(sm.ObjectsLength()):
    o = sm.Objects(i)
    mt = ""
    for j in range(o.ItemsLength()):
        it = o.Items(j)
        if it.Key() == b"model_type":
            v = S.StringValue(); t = it.Value(); v.Init(t.Bytes, t.Pos); mt = v.Value().decode()
    if o.DataType() == S.AnySectionDataType.TFLiteModel and mt == "tf_lite_prefill_decode":
        f.seek(o.BeginOffset()); buf = f.read(o.EndOffset() - o.BeginOffset()); break
m = tflite.Model.GetRootAsModel(buf, 0)
sc = {}
for s in range(m.SignatureDefsLength()):
    sd = m.SignatureDefs(s)
    if sd.SignatureKey().decode() != "decode":
        continue
    sg = m.Subgraphs(sd.SubgraphIndex())
    for k in range(sd.InputsLength()):
        tm = sd.Inputs(k); nome = tm.Name().decode()
        r = re.match(r"kv_cache_([kv])_(\d+)$", nome)
        if not r:
            continue
        q = sg.Tensors(tm.TensorIndex()).Quantization()
        val = float(q.ScaleAsNumpy()[0]) if q is not None and q.ScaleLength() else None
        print(nome, "escala", val, "pontos-zero", list(q.ZeroPointAsNumpy()) if q is not None and q.ZeroPointLength() else None)
        sc.setdefault(int(r.group(2)), {})[r.group(1)] = val
out = {"scales": {str(l): [d["k"], d["v"]] for l, d in sorted(sc.items()) if d.get("k") and d.get("v")}}
assert out["scales"], "nenhuma escala achada"
json.dump(out, open(OUT, "w"), indent=1)
print("camadas com escala:", len(out["scales"]))
