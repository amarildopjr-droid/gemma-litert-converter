"""Enxerta o rascunhador MTP de um .litertlm oficial em outro .litertlm.

Uso: python enxertar.py NOSSO.litertlm OFICIAL.litertlm SAIDA.litertlm GEN_DIR
  GEN_DIR: pasta com o codigo Python gerado pelo flatc (--python --gen-object-api)
           a partir de litertlm_header_schema.fbs.

Copia todas as partes do NOSSO, sem mudar nada, e acrescenta no fim as partes do
OFICIAL cujo model_type contem "mtp" (tf_lite_mtp_drafter / tf_lite_mtp_aux) e as
partes de pesos (TFLiteWeights) ligadas a elas. Recalcula offsets e sha256.
"""
import glob, hashlib, importlib.util, os, struct, sys

import flatbuffers

NOSSO, OFICIAL, SAIDA, GEN = sys.argv[1:5]
MAGIC = b"LITERTLM"
BLOCK = 16 * 1024
HDR_BEGIN = 32
HDR_END_LOC = 24

arqs = [p for p in glob.glob(os.path.join(GEN, "**", "*.py"), recursive=True)
        if "header_schema" in os.path.basename(p)]
if not arqs:
    sys.exit(f"codigo gerado nao encontrado em {GEN}: {glob.glob(GEN + '/**', recursive=True)}")
spec = importlib.util.spec_from_file_location("schema", arqs[0])
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
# algumas versoes do flatc geram VdataCreator mas chamam VDataCreator (e vice-versa)
for _n in list(vars(S)):
    if _n.endswith("Creator"):
        for _alt in (_n.replace("Vdata", "VData"), _n.replace("VData", "Vdata")):
            if not hasattr(S, _alt):
                setattr(S, _alt, getattr(S, _n))

TIPOS = {v: k for k, v in vars(S.AnySectionDataType).items() if not k.startswith("_")}


def ler(path):
    with open(path, "rb") as f:
        assert f.read(8) == MAGIC, f"{path}: nao e .litertlm"
        versao = struct.unpack("<III", f.read(12))
        f.seek(HDR_END_LOC)
        fim = struct.unpack("<Q", f.read(8))[0]
        f.seek(HDR_BEGIN)
        dados = f.read(fim - HDR_BEGIN)
    meta = S.LiteRTLMMetaDataT.InitFromObj(S.LiteRTLMMetaData.GetRootAs(dados, 0))
    return versao, meta


def valor(kv):
    v = kv.value
    v = getattr(v, "value", v)
    return v.decode() if isinstance(v, bytes) else v


def itens(sec):
    return {(k.key.decode() if isinstance(k.key, bytes) else k.key): valor(k) for k in (sec.items or [])}


def mostrar(nome, versao, meta):
    print(f"\n===== {nome}  (versao do formato {versao}) =====")
    for kv in (meta.systemMetadata.entries if meta.systemMetadata else []) or []:
        print(f"  sistema: {kv.key.decode() if isinstance(kv.key, bytes) else kv.key} = {str(valor(kv))[:80]}")
    for i, s in enumerate(meta.sectionMetadata.objects):
        it = {k: v for k, v in itens(s).items() if k != "sha256"}
        print(f"  [{i:2}] {TIPOS.get(s.dataType, s.dataType):24} {(s.endOffset - s.beginOffset) / 1e6:10.1f} MB  {it}")


v_n, m_n = ler(NOSSO)
v_o, m_o = ler(OFICIAL)
mostrar("NOSSO", v_n, m_n)
mostrar("OFICIAL", v_o, m_o)

tem = [s for s in m_n.sectionMetadata.objects if "mtp_drafter" in str(itens(s).get("model_type", ""))]
if tem:
    sys.exit("O NOSSO arquivo ja tem rascunhador; nada a fazer.")

escolhidas = []
for s in m_o.sectionMetadata.objects:
    it = itens(s)
    texto = " ".join(str(v) for k, v in it.items() if k != "sha256").lower()
    if "mtp" in texto:
        escolhidas.append(s)
if not any("mtp_drafter" in str(itens(s).get("model_type", "")) for s in escolhidas):
    sys.exit("O arquivo OFICIAL nao tem tf_lite_mtp_drafter.")
print("\nPartes do OFICIAL que vao ser enxertadas:")
for s in escolhidas:
    print(f"  {TIPOS.get(s.dataType, s.dataType)} {itens(s).get('model_type')} {(s.endOffset - s.beginOffset) / 1e6:.1f} MB")

pesos_o = [s for s in m_o.sectionMetadata.objects if s.dataType == S.AnySectionDataType.TFLiteWeights]
if pesos_o:
    print(f"\nAVISO: o OFICIAL tem {len(pesos_o)} parte(s) TFLiteWeights (pesos fora do grafo). "
          "Se o rascunhador depender delas e elas nao estiverem entre as escolhidas, ele nao vai carregar.")

# monta a lista final: (origem, inicio, fim, objeto da parte) — guarda os offsets antes de zerar
partes = [(NOSSO, x.beginOffset, x.endOffset, x) for x in m_n.sectionMetadata.objects] + \
         [(OFICIAL, x.beginOffset, x.endOffset, x) for x in escolhidas]
for *_, x in partes:
    for kv in x.items or []:
        k = kv.key.decode() if isinstance(kv.key, bytes) else kv.key
        if k == "sha256":
            kv.value.value = "0" * 64
    x.beginOffset = 1
    x.endOffset = 1
m_n.sectionMetadata.objects = [x for *_, x in partes]


def empacotar(meta):
    b = flatbuffers.Builder(BLOCK)
    b.Finish(meta.Pack(b))
    return bytes(b.Output())


def arredonda(x):
    return (x + BLOCK - 1) // BLOCK * BLOCK


reservado = arredonda(HDR_BEGIN + len(empacotar(m_n)) + 4096)

with open(SAIDA, "wb") as out:
    srcs = {p: open(p, "rb") for p in (NOSSO, OFICIAL)}
    pos = reservado
    for path, ini, fim, x in partes:
        out.seek(pos)
        f = srcs[path]
        f.seek(ini)
        h = hashlib.sha256()
        falta = fim - ini
        while falta:
            bloco = f.read(min(falta, 64 << 20))
            h.update(bloco)
            out.write(bloco)
            falta -= len(bloco)
        x.beginOffset, x.endOffset = pos, pos + (fim - ini)
        for kv in x.items or []:
            k = kv.key.decode() if isinstance(kv.key, bytes) else kv.key
            if k == "sha256":
                kv.value.value = h.hexdigest()
        pos = arredonda(x.endOffset)
    cab = empacotar(m_n)
    assert HDR_BEGIN + len(cab) <= reservado, "cabecalho maior que o espaco reservado"
    out.seek(0)
    out.write(MAGIC + struct.pack("<III", *v_n))
    out.seek(HDR_END_LOC)
    out.write(struct.pack("<Q", HDR_BEGIN + len(cab)))
    out.seek(HDR_BEGIN)
    out.write(cab)
    for f in srcs.values():
        f.close()

v_s, m_s = ler(SAIDA)
mostrar("SAIDA (enxertado)", v_s, m_s)
print(f"\nOK: {SAIDA} ({os.path.getsize(SAIDA) / 1e9:.2f} GB)")
