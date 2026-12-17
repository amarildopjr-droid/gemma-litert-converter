"""Compila (AOT) para a NPU de um SoC as partes TFLite de um .litertlm "NPU_Uncompiled" do Google.

Uso: python npu_aot.py ENTRADA.litertlm SAIDA.litertlm GEN_DIR SOC (ex.: SM8475)
Cada parte TFLiteModel e gravada em arquivo, compilada com ai_edge_litert.aot (Qualcomm) e,
se a compilacao gerar um modelo novo, substitui a parte original no pacote.
"""
import glob, hashlib, importlib.util, os, shutil, struct, sys, tempfile, traceback

import flatbuffers

ENT, SAI, GEN, SOC = sys.argv[1:5]
BLOCK, HDR_BEGIN, HDR_END_LOC, MAGIC = 16 * 1024, 32, 24, b"LITERTLM"
p = [x for x in glob.glob(GEN + "/*.py") if "litertlm_header" in os.path.basename(x)][0]
sp = importlib.util.spec_from_file_location("h", p); H = importlib.util.module_from_spec(sp); sp.loader.exec_module(H)
for n in list(vars(H)):
    if n.endswith("Creator"):
        for alt in (n.replace("Vdata", "VData"), n.replace("VData", "Vdata")):
            if not hasattr(H, alt):
                setattr(H, alt, getattr(H, n))

from ai_edge_litert.aot import aot_compile as aot_lib
from ai_edge_litert.aot.vendors.qualcomm import target as qnn_target

alvo = qnn_target.Target(getattr(qnn_target.SocModel, SOC))
arred = lambda x: (x + BLOCK - 1) // BLOCK * BLOCK


def chave(kv):
    return kv.key.decode() if isinstance(kv.key, bytes) else kv.key


def mtype(s):
    for kv in s.items or []:
        if chave(kv) == "model_type":
            v = kv.value.value
            return v.decode() if isinstance(v, bytes) else v
    return ""


f = open(ENT, "rb")
assert f.read(8) == MAGIC
versao = struct.unpack("<III", f.read(12))
f.seek(HDR_END_LOC); fim = struct.unpack("<Q", f.read(8))[0]; f.seek(HDR_BEGIN)
meta = H.LiteRTLMMetaDataT.InitFromObj(H.LiteRTLMMetaData.GetRootAs(f.read(fim - HDR_BEGIN), 0))
objs = meta.sectionMetadata.objects
print("Partes:")
for i, s in enumerate(objs):
    it = {chave(k): str(getattr(k.value, "value", k.value))[:40] for k in (s.items or []) if chave(k) != "sha256"}
    print(f"  [{i:2}] tipo={s.dataType} {(s.endOffset - s.beginOffset) / 1e6:9.1f} MB {it}")

tmp = tempfile.mkdtemp(prefix="aot_")
novos = {}
for i, s in enumerate(objs):
    if s.dataType != H.AnySectionDataType.TFLiteModel:
        continue
    mt = mtype(s)
    src = os.path.join(tmp, f"p{i}_{mt}.tflite")
    f.seek(s.beginOffset); open(src, "wb").write(f.read(s.endOffset - s.beginOffset))
    out = os.path.join(tmp, f"out{i}"); os.makedirs(out, exist_ok=True)
    print(f"\n===== compilando [{i}] {mt} para {SOC} =====", flush=True)
    try:
        res = aot_lib.aot_compile(src, output_dir=out, target=[alvo], keep_going=True)
        print("  resultado:", str(res)[:400])
    except Exception:
        traceback.print_exc()
    gerados = [g for g in glob.glob(out + "/**/*.tflite", recursive=True) if os.path.getsize(g) > 0]
    print("  gerados:", [(os.path.basename(g), os.path.getsize(g)) for g in gerados])
    if gerados:
        g = max(gerados, key=os.path.getsize)
        novos[i] = open(g, "rb").read()
        print(f"  -> parte [{i}] substituida ({len(novos[i]) / 1e6:.1f} MB)")
    else:
        print(f"  -> parte [{i}] NAO compilou (fica como estava; roda fora da NPU)")

if not novos:
    sys.exit("Nenhuma parte compilou para a NPU.")
fontes = [(s.beginOffset, s.endOffset) for s in objs]
for s in objs:
    for kv in s.items or []:
        if chave(kv) == "sha256":
            kv.value.value = "0" * 64
    s.beginOffset = s.endOffset = 1


def emp():
    b = flatbuffers.Builder(BLOCK); b.Finish(meta.Pack(b)); return bytes(b.Output())


res = arred(HDR_BEGIN + len(emp()) + 4096)
with open(SAI, "wb") as o:
    pos = res
    for i, (s, (a, z)) in enumerate(zip(objs, fontes)):
        o.seek(pos); h = hashlib.sha256()
        if i in novos:
            h.update(novos[i]); o.write(novos[i]); n = len(novos[i])
        else:
            f.seek(a); falta = z - a; n = falta
            while falta:
                bl = f.read(min(falta, 64 << 20)); h.update(bl); o.write(bl); falta -= len(bl)
        s.beginOffset, s.endOffset = pos, pos + n
        for kv in s.items or []:
            if chave(kv) == "sha256":
                kv.value.value = h.hexdigest()
        pos = arred(s.endOffset)
    cab = emp(); assert HDR_BEGIN + len(cab) <= res
    o.seek(0); o.write(MAGIC + struct.pack("<III", *versao))
    o.seek(HDR_END_LOC); o.write(struct.pack("<Q", HDR_BEGIN + len(cab)))
    o.seek(HDR_BEGIN); o.write(cab)
shutil.rmtree(tmp, ignore_errors=True)
print(f"\nOK: {SAI} ({os.path.getsize(SAI) / 1e9:.2f} GB); partes compiladas: {sorted(novos)}")
