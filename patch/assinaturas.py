"""Mostra as assinaturas (entradas/saidas e formatos) das partes TFLite de um .litertlm.
Uso: python assinaturas.py ARQ.litertlm GEN_DIR [filtro_model_type...]"""
import glob, importlib.util, os, struct, sys
import tflite  # pip install tflite
ARQ, GEN, filtros = sys.argv[1], sys.argv[2], sys.argv[3:]
p = [x for x in glob.glob(GEN + "/**/*.py", recursive=True) if "header_schema" in x][0]
sp = importlib.util.spec_from_file_location("schema", p); S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)
f = open(ARQ, "rb"); f.seek(24); fim = struct.unpack("<Q", f.read(8))[0]; f.seek(32)
meta = S.LiteRTLMMetaData.GetRootAs(f.read(fim - 32), 0)
sm = meta.SectionMetadata()
for i in range(sm.ObjectsLength()):
    o = sm.Objects(i)
    if o.DataType() != S.AnySectionDataType.TFLiteModel:
        continue
    mt = ""
    for j in range(o.ItemsLength()):
        it = o.Items(j)
        if it.Key() == b"model_type":
            v = S.StringValue(); t = it.Value(); v.Init(t.Bytes, t.Pos); mt = v.Value().decode()
    if filtros and not any(x in mt for x in filtros):
        continue
    f.seek(o.BeginOffset()); buf = f.read(o.EndOffset() - o.BeginOffset())
    m = tflite.Model.GetRootAsModel(buf, 0)
    print(f"\n######## [{i}] {mt}")
    for s in range(m.SignatureDefsLength()):
        sd = m.SignatureDefs(s); sg = m.Subgraphs(sd.SubgraphIndex())
        print(f"  --- assinatura: {sd.SignatureKey().decode()}")
        for nome, n, get in (("IN ", sd.InputsLength(), sd.Inputs), ("OUT", sd.OutputsLength(), sd.Outputs)):
            for k in range(n):
                tm = get(k); t = sg.Tensors(tm.TensorIndex())
                shp = list(t.ShapeAsNumpy()) if t.ShapeLength() else []
                sig = list(t.ShapeSignatureAsNumpy()) if t.ShapeSignatureLength() else None
                print(f"    {nome} {tm.Name().decode():34} shape={shp} sig={sig} tipo={t.Type()}")
