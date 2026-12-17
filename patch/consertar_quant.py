"""Troca quant.quantize / quant.dequantize (STABLEHLO_CUSTOM_CALL) por QUANTIZE / DEQUANTIZE padrao.

O conversor nightly escreve o cache KV int8 com custom calls que o motor LiteRT-LM nao conhece
("Didn't find op for builtin opcode STABLEHLO_CUSTOM_CALL") e sem as escalas nos tensores.
Aqui: (1) trocamos o opcode pelos builtins QUANTIZE/DEQUANTIZE, (2) colocamos a escala int8 de
cada camada (a mesma do arquivo oficial) em todos os tensores int8 ligados ao cache daquela camada.

Uso: python consertar_quant.py ENTRADA.litertlm SAIDA.litertlm GEN_DIR escalas-kv.json
  GEN_DIR: codigo gerado pelo flatc (--python --gen-object-api --gen-onefile) de
           litertlm_header_schema.fbs e do schema.fbs do TFLite (arquivo *schema*tfl*/tflite*).
"""
import glob, hashlib, importlib.util, json, os, re, struct, sys

import flatbuffers
import numpy as np

ENT, SAI, GEN, ESC = sys.argv[1:5]
BLOCK, HDR_BEGIN, HDR_END_LOC, MAGIC = 16 * 1024, 32, 24, b"LITERTLM"


def carregar(trecho):
    arqs = [p for p in glob.glob(os.path.join(GEN, "*.py")) if trecho in os.path.basename(p)]
    assert arqs, f"codigo gerado '{trecho}' nao achado em {GEN}: {os.listdir(GEN)}"
    sp = importlib.util.spec_from_file_location(trecho, arqs[0])
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    for n in list(vars(m)):
        if n.endswith("Creator"):
            for alt in (n.replace("Vdata", "VData"), n.replace("VData", "Vdata")):
                if not hasattr(m, alt):
                    setattr(m, alt, getattr(m, n))
    return m


H = carregar("litertlm_header")
T = carregar("tflite_schema")
OP = T.BuiltinOperator
escalas = {int(k): (float(v[0]), float(v[1])) for k, v in json.load(open(ESC))["scales"].items()}
INT8 = T.TensorType.INT8
NOME_KV = re.compile(r"kv_cache_([kv])_(\d+)")


def nome(t):
    n = t.name
    return n.decode() if isinstance(n, bytes) else (n or "")


def lst(x):
    return [] if x is None else list(x)


def consertar_tflite(buf):
    m = T.ModelT.InitFromObj(T.Model.GetRootAs(buf, 0))
    codigos = m.operatorCodes

    def code_de(oc):
        return max(oc.builtinCode or 0, oc.deprecatedBuiltinCode or 0)

    def idx_code(builtin):
        for i, oc in enumerate(codigos):
            if code_de(oc) == builtin:
                return i
        oc = T.OperatorCodeT()
        oc.builtinCode = builtin
        oc.deprecatedBuiltinCode = min(builtin, 127)
        oc.version = 1
        codigos.append(oc)
        return len(codigos) - 1

    i_q, i_dq = idx_code(OP.QUANTIZE), idx_code(OP.DEQUANTIZE)
    trocas = {"quant.quantize": 0, "quant.dequantize": 0}
    # A) troca os opcodes
    for sg in m.subgraphs:
        for op in sg.operators:
            if code_de(codigos[op.opcodeIndex]) != OP.STABLEHLO_CUSTOM_CALL:
                continue
            alvo = getattr(op.builtinOptions2, "callTargetName", None)
            alvo = alvo.decode() if isinstance(alvo, bytes) else alvo
            if alvo not in trocas:
                continue
            op.opcodeIndex = i_q if alvo == "quant.quantize" else i_dq
            op.builtinOptions2Type = 0; op.builtinOptions2 = None
            op.builtinOptionsType = 0; op.builtinOptions = None
            trocas[alvo] += 1

    def tem_escala(t):
        q = t.quantization
        return q is not None and q.scale is not None and len(q.scale) > 0

    def por_escala(t, s):
        q = T.QuantizationParametersT()
        q.scale = np.array([s], dtype=np.float32)
        q.zeroPoint = np.array([0], dtype=np.int64)
        q.quantizedDimension = 0
        t.quantization = q

    def escala(t):
        return float(t.quantization.scale[0]) if tem_escala(t) else None

    # B) escalas pelos nomes das assinaturas (kv_cache_k_N / kv_cache_v_N)
    for sd in lst(m.signatureDefs):
        sg = m.subgraphs[sd.subgraphIndex]
        for tm in lst(sd.inputs) + lst(sd.outputs):
            nm = tm.name.decode() if isinstance(tm.name, bytes) else (tm.name or "")
            r = NOME_KV.search(nm)
            t = sg.tensors[tm.tensorIndex]
            if r and t.type == INT8 and int(r.group(2)) in escalas and not tem_escala(t):
                sk, sv = escalas[int(r.group(2))]
                por_escala(t, sk if r.group(1) == "k" else sv)
    for t_sg in m.subgraphs:
        for t in t_sg.tensors:
            if t.type == INT8 and not tem_escala(t):
                r = NOME_KV.search(nome(t))
                if r and int(r.group(2)) in escalas:
                    sk, sv = escalas[int(r.group(2))]
                    por_escala(t, sk if r.group(1) == "k" else sv)

    # C/D) propaga: (1) por caminhos entre tensores int8 (qualquer op, nos dois sentidos),
    #      (2) Q->DQ (mesma escala), (3) do chamador para o subgrafo de decomposicao (e volta)
    for rodada in range(12):
        mudou = 0
        for gi, sg in enumerate(m.subgraphs):
            tens = sg.tensors
            for op in sg.operators:
                c = code_de(codigos[op.opcodeIndex])
                ins = [i for i in (op.inputs if op.inputs is not None else []) if i >= 0]
                outs = [o for o in (op.outputs if op.outputs is not None else []) if o >= 0]
                if c == OP.STABLEHLO_COMPOSITE:
                    sub = getattr(op.builtinOptions2, "decompositionSubgraphIndex", None)
                    if sub is not None and 0 <= sub < len(m.subgraphs):
                        ssg = m.subgraphs[sub]
                        for lado_c, lado_s in ((ins, lst(ssg.inputs)), (outs, lst(ssg.outputs))):
                            for a, bidx in zip(lado_c, lado_s):
                                ta, tb = tens[a], ssg.tensors[bidx]
                                if ta.type == INT8 and tb.type == INT8:
                                    if tem_escala(ta) and not tem_escala(tb):
                                        por_escala(tb, escala(ta)); mudou += 1
                                    elif tem_escala(tb) and not tem_escala(ta):
                                        por_escala(ta, escala(tb)); mudou += 1
                    continue
                if c in (OP.QUANTIZE, OP.DEQUANTIZE):
                    continue
                i8 = [x for x in ins + outs if tens[x].type == INT8]
                conhecida = next((escala(tens[x]) for x in i8 if tem_escala(tens[x])), None)
                if conhecida is not None:
                    for x in i8:
                        if not tem_escala(tens[x]):
                            por_escala(tens[x], conhecida); mudou += 1
            # QUANTIZE sem escala: segue adiante (por qualquer op) ate um int8 com escala
            cons = {}
            for op in sg.operators:
                for x in (op.inputs if op.inputs is not None else []):
                    cons.setdefault(x, []).append(op)
            for op in sg.operators:
                c = code_de(codigos[op.opcodeIndex])
                if c == OP.QUANTIZE and not tem_escala(tens[op.outputs[0]]):
                    fila, vistos = [op.outputs[0]], set()
                    while fila and len(vistos) < 60:
                        ti = fila.pop(0)
                        if ti in vistos:
                            continue
                        vistos.add(ti)
                        if ti != op.outputs[0] and tens[ti].type == INT8 and tem_escala(tens[ti]):
                            por_escala(tens[op.outputs[0]], escala(tens[ti])); mudou += 1
                            break
                        for c2 in cons.get(ti, []):
                            fila.extend(o for o in (c2.outputs if c2.outputs is not None else []) if o >= 0)
                if c == OP.DEQUANTIZE and not tem_escala(tens[op.inputs[0]]):
                    pass
        if not mudou:
            break

    sem_escala = sum(1 for sg in m.subgraphs for op in sg.operators
                     if code_de(codigos[op.opcodeIndex]) in (OP.QUANTIZE, OP.DEQUANTIZE)
                     and not tem_escala(sg.tensors[(op.outputs if code_de(codigos[op.opcodeIndex]) == OP.QUANTIZE else op.inputs)[0]]))
    # tira os opcodes que nao sao mais usados (o motor tenta registrar todos)
    usados = sorted({op.opcodeIndex for sg in m.subgraphs for op in sg.operators})
    novo = {v: i for i, v in enumerate(usados)}
    m.operatorCodes = [codigos[i] for i in usados]
    for sg in m.subgraphs:
        for op in sg.operators:
            op.opcodeIndex = novo[op.opcodeIndex]
    print(f"  rodadas de propagacao: {rodada + 1}; opcodes {len(codigos)} -> {len(usados)}")
    b = flatbuffers.Builder(len(buf) + (1 << 20))
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output()), trocas, sem_escala


def ler_cab(f):
    f.seek(0)
    assert f.read(8) == MAGIC
    versao = struct.unpack("<III", f.read(12))
    f.seek(HDR_END_LOC)
    fim = struct.unpack("<Q", f.read(8))[0]
    f.seek(HDR_BEGIN)
    return versao, H.LiteRTLMMetaDataT.InitFromObj(H.LiteRTLMMetaData.GetRootAs(f.read(fim - HDR_BEGIN), 0))


def chave(kv):
    return kv.key.decode() if isinstance(kv.key, bytes) else kv.key


def model_type(sec):
    for kv in sec.items or []:
        if chave(kv) == "model_type":
            v = kv.value.value
            return v.decode() if isinstance(v, bytes) else v
    return ""


arred = lambda x: (x + BLOCK - 1) // BLOCK * BLOCK

with open(ENT, "rb") as f:
    versao, meta = ler_cab(f)
    novos = {}
    for i, s in enumerate(meta.sectionMetadata.objects):
        if s.dataType == H.AnySectionDataType.TFLiteModel and model_type(s) == "tf_lite_prefill_decode":
            f.seek(s.beginOffset)
            dados, trocas, sem = consertar_tflite(f.read(s.endOffset - s.beginOffset))
            print(f"parte [{i}] prefill_decode: trocas={trocas} tensores sem escala={sem}")
            novos[i] = dados
    assert novos, "nenhuma parte prefill_decode"
    fontes = [(s.beginOffset, s.endOffset) for s in meta.sectionMetadata.objects]
    for s in meta.sectionMetadata.objects:
        for kv in s.items or []:
            if chave(kv) == "sha256":
                kv.value.value = "0" * 64
        s.beginOffset = s.endOffset = 1

    def empacotar():
        b = flatbuffers.Builder(BLOCK)
        b.Finish(meta.Pack(b))
        return bytes(b.Output())

    reservado = arred(HDR_BEGIN + len(empacotar()) + 4096)
    with open(SAI, "wb") as out:
        pos = reservado
        for i, (s, (ini, fim)) in enumerate(zip(meta.sectionMetadata.objects, fontes)):
            out.seek(pos)
            h = hashlib.sha256()
            if i in novos:
                h.update(novos[i]); out.write(novos[i]); tam = len(novos[i])
            else:
                f.seek(ini); falta = fim - ini; tam = falta
                while falta:
                    bl = f.read(min(falta, 64 << 20)); h.update(bl); out.write(bl); falta -= len(bl)
            s.beginOffset, s.endOffset = pos, pos + tam
            for kv in s.items or []:
                if chave(kv) == "sha256":
                    kv.value.value = h.hexdigest()
            pos = arred(s.endOffset)
        cab = empacotar()
        assert HDR_BEGIN + len(cab) <= reservado
        out.seek(0); out.write(MAGIC + struct.pack("<III", *versao))
        out.seek(HDR_END_LOC); out.write(struct.pack("<Q", HDR_BEGIN + len(cab)))
        out.seek(HDR_BEGIN); out.write(cab)
print(f"OK: {SAI} ({os.path.getsize(SAI) / 1e9:.2f} GB)")
