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
    sem_escala = 0
    for sg in m.subgraphs:
        # 1) troca os opcodes
        for op in sg.operators:
            oc = codigos[op.opcodeIndex]
            if code_de(oc) != OP.STABLEHLO_CUSTOM_CALL:
                continue
            opts = op.builtinOptions2
            alvo = getattr(opts, "callTargetName", None)
            alvo = alvo.decode() if isinstance(alvo, bytes) else alvo
            if alvo not in trocas:
                continue
            op.opcodeIndex = i_q if alvo == "quant.quantize" else i_dq
            op.builtinOptions2Type = 0
            op.builtinOptions2 = None
            op.builtinOptionsType = 0
            op.builtinOptions = None
            trocas[alvo] += 1
        # 2) grupos de tensores int8 ligados entre si (o cache de cada camada passa por
        #    DUS/reshape/slice/transpose... sempre em int8) recebem a escala da camada
        pai = {}

        def raiz(x):
            while pai.get(x, x) != x:
                pai[x] = pai.get(pai[x], pai[x])
                x = pai[x]
            return x

        def junta(a, b):
            ra, rb = raiz(a), raiz(b)
            if ra != rb:
                pai[ra] = rb

        tens = sg.tensors
        for op in sg.operators:
            c = code_de(codigos[op.opcodeIndex])
            if c in (OP.QUANTIZE, OP.DEQUANTIZE):
                continue
            ins = [i for i in (op.inputs if op.inputs is not None else []) if i >= 0 and tens[i].type == INT8]
            outs = [o for o in (op.outputs if op.outputs is not None else []) if o >= 0 and tens[o].type == INT8]
            todos = ins + outs
            for a in todos[1:]:
                junta(todos[0], a)
        grupo_escala = {}
        # nomes das assinaturas (kv_cache_k_13 etc.) apontam para os tensores de entrada/saida
        gi = m.subgraphs.index(sg)
        for sd in (m.signatureDefs or []):
            if sd.subgraphIndex != gi:
                continue
            for tm in list(sd.inputs or []) + list(sd.outputs or []):
                nm = tm.name.decode() if isinstance(tm.name, bytes) else tm.name
                r = NOME_KV.search(nm or "")
                if r and tens[tm.tensorIndex].type == INT8 and int(r.group(2)) in escalas:
                    sk, sv = escalas[int(r.group(2))]
                    grupo_escala.setdefault(raiz(tm.tensorIndex), sk if r.group(1) == "k" else sv)
        for i, t in enumerate(tens):
            if t.type != INT8:
                continue
            r = NOME_KV.search(nome(t))
            if r:
                s = escalas.get(int(r.group(2)))
                if s:
                    grupo_escala.setdefault(raiz(i), s[0] if r.group(1) == "k" else s[1])
        # QUANTIZE sem escala: volta pelo caminho float ate achar o DEQUANTIZE da mesma camada
        produtor = {}
        for op in sg.operators:
            for o in (op.outputs if op.outputs is not None else []):
                produtor[o] = op
        def escala_de(ti):
            t = tens[ti]
            if t.quantization is not None and t.quantization.scale is not None and len(t.quantization.scale):
                return float(t.quantization.scale[0])
            return grupo_escala.get(raiz(ti))
        consumidores = {}
        for op in sg.operators:
            for x in (op.inputs if op.inputs is not None else []):
                consumidores.setdefault(x, []).append(op)
        for op in sg.operators:
            if code_de(codigos[op.opcodeIndex]) != OP.QUANTIZE:
                continue
            out = op.outputs[0]
            # primeiro: algum tensor int8 adiante (no mesmo caminho int8) ja tem escala?
            if escala_de(out) is None:
                fila, vistos = [out], set()
                while fila and len(vistos) < 200:
                    ti = fila.pop(0)
                    if ti in vistos:
                        continue
                    vistos.add(ti)
                    e = escala_de(ti)
                    if e is not None and ti != out:
                        grupo_escala[raiz(out)] = e
                        break
                    for c2 in consumidores.get(ti, []):
                        if code_de(codigos[c2.opcodeIndex]) in (OP.QUANTIZE, OP.DEQUANTIZE):
                            continue
                        fila.extend(o for o in (c2.outputs if c2.outputs is not None else []) if tens[o].type == INT8)
            if escala_de(out) is not None:
                continue
            fila, vistos, achou = [op.inputs[0]], set(), None
            while fila and achou is None and len(vistos) < 400:
                ti = fila.pop(0)
                if ti in vistos or ti < 0:
                    continue
                vistos.add(ti)
                p = produtor.get(ti)
                if p is None:
                    continue
                if code_de(codigos[p.opcodeIndex]) == OP.DEQUANTIZE:
                    e = escala_de(p.inputs[0])
                    if e is not None:
                        achou = e
                        break
                fila.extend(x for x in (p.inputs if p.inputs is not None else []) if x >= 0)
            if achou is not None:
                grupo_escala[raiz(out)] = achou
        for op in sg.operators:
            c = code_de(codigos[op.opcodeIndex])
            if c not in (OP.QUANTIZE, OP.DEQUANTIZE):
                continue
            alvos = list(op.outputs) if c == OP.QUANTIZE else list(op.inputs)
            for ti in alvos:
                t = tens[ti]
                if t.type != INT8:
                    continue
                if t.quantization is not None and t.quantization.scale is not None and len(t.quantization.scale):
                    continue
                s = grupo_escala.get(raiz(ti))
                if s is None:
                    sem_escala += 1
                    if sem_escala <= 6:
                        viz = [nome(tens[x])[:60] for o2 in sg.operators for x in (list(o2.inputs) + list(o2.outputs))
                               if ti in list(o2.inputs) + list(o2.outputs)][:8]
                        print(f"    sem escala: {nome(t)[:70]} shape={list(t.shape)} vizinhos={viz}")
                    continue
        # aplica a escala em todo o grupo
        for i, t in enumerate(tens):
            if t.type != INT8:
                continue
            s = grupo_escala.get(raiz(i))
            if s is None:
                continue
            if t.quantization is not None and t.quantization.scale is not None and len(t.quantization.scale):
                continue
            q = T.QuantizationParametersT()
            q.scale = np.array([s], dtype=np.float32)
            q.zeroPoint = np.array([0], dtype=np.int64)
            q.quantizedDimension = 0
            t.quantization = q
    # diagnostico: QUANTIZE que ficaram sem escala (vizinhanca)
    nomes_op = {v: k for k, v in vars(OP).items() if not k.startswith("_")}
    mostrados = 0
    for gi, sg in enumerate(m.subgraphs):
        tens = sg.tensors
        prod, cons = {}, {}
        for k, op in enumerate(sg.operators):
            for o in (op.outputs if op.outputs is not None else []):
                prod[o] = (k, op)
            for x in (op.inputs if op.inputs is not None else []):
                cons.setdefault(x, []).append((k, op))
        def tdesc(ti):
            t = tens[ti]; q = t.quantization
            sc = float(q.scale[0]) if q is not None and q.scale is not None and len(q.scale) else None
            return f"t{ti}:{['F32','F16','I32','U8','I64','STR','BOOL','I16','C64','I8'][t.type] if t.type < 10 else t.type}{list(t.shape)} esc={sc}"
        for k, op in enumerate(sg.operators):
            if code_de(codigos[op.opcodeIndex]) != OP.QUANTIZE or mostrados >= 3:
                continue
            out = op.outputs[0]; t = tens[out]
            if t.quantization is not None and t.quantization.scale is not None and len(t.quantization.scale):
                continue
            mostrados += 1
            print(f"  [sg{gi} op{k}] QUANTIZE in={tdesc(op.inputs[0])} out={tdesc(out)}")
            pk = prod.get(op.inputs[0])
            if pk:
                print(f"     produtor da entrada: op{pk[0]} {nomes_op.get(code_de(codigos[pk[1].opcodeIndex]))} ins={[tdesc(x) for x in pk[1].inputs if x >= 0][:4]}")
            for ck, c in cons.get(out, [])[:4]:
                print(f"     consumidor: op{ck} {nomes_op.get(code_de(codigos[c.opcodeIndex]))} ins={[tdesc(x) for x in c.inputs if x >= 0][:4]} outs={[tdesc(x) for x in c.outputs][:3]}")
            if not cons.get(out):
                saidas = [x for x in (sg.outputs if sg.outputs is not None else [])]
                print(f"     sem consumidor; e saida do subgrafo? {out in list(saidas)}")
    # tira os opcodes que nao sao mais usados (o motor tenta registrar todos, ate os sem uso)
    usados = sorted({op.opcodeIndex for sg in m.subgraphs for op in sg.operators})
    novo = {v: i for i, v in enumerate(usados)}
    m.operatorCodes = [codigos[i] for i in usados]
    for sg in m.subgraphs:
        for op in sg.operators:
            op.opcodeIndex = novo[op.opcodeIndex]
    restam = [code_de(oc) for oc in m.operatorCodes if code_de(oc) == OP.STABLEHLO_CUSTOM_CALL]
    print(f"  opcodes: {len(codigos)} -> {len(usados)}; custom call restantes: {len(restam)}")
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
