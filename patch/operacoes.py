"""Lista as operacoes (opcodes) de uma parte TFLite de um .litertlm e os alvos de STABLEHLO_CUSTOM_CALL.
Uso: python operacoes.py ARQ.litertlm GEN_DIR model_type"""
import collections, glob, importlib.util, struct, sys
import tflite
ARQ, GEN, ALVO = sys.argv[1:4]
p = [x for x in glob.glob(GEN + "/**/*.py", recursive=True) if "header_schema" in x][0]
sp = importlib.util.spec_from_file_location("schema", p); S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)
f = open(ARQ, "rb"); f.seek(24); fim = struct.unpack("<Q", f.read(8))[0]; f.seek(32)
sm = S.LiteRTLMMetaData.GetRootAs(f.read(fim - 32), 0).SectionMetadata()
for i in range(sm.ObjectsLength()):
    o = sm.Objects(i); mt = ""
    for j in range(o.ItemsLength()):
        it = o.Items(j)
        if it.Key() == b"model_type":
            v = S.StringValue(); t = it.Value(); v.Init(t.Bytes, t.Pos); mt = v.Value().decode()
    if o.DataType() == S.AnySectionDataType.TFLiteModel and (mt == ALVO or ALVO == "todas"):
        f.seek(o.BeginOffset()); buf = f.read(o.EndOffset() - o.BeginOffset())
        if ALVO == "todas":
            mm = tflite.Model.GetRootAsModel(buf, 0)
            cc = 0
            for g in range(mm.SubgraphsLength()):
                sg = mm.Subgraphs(g)
                for k in range(sg.OperatorsLength()):
                    oc = mm.OperatorCodes(sg.Operators(k).OpcodeIndex())
                    if max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode()) == tflite.BuiltinOperator.STABLEHLO_CUSTOM_CALL:
                        cc += 1
            print(f"  parte [{i}] {mt}: STABLEHLO_CUSTOM_CALL={cc}")
            continue
        break
if ALVO == "todas":
    sys.exit(0)
m = tflite.Model.GetRootAsModel(buf, 0)
nomes = {v: k for k, v in vars(tflite.BuiltinOperator).items() if not k.startswith("_")}
cont = collections.Counter(); alvos = collections.Counter()
for g in range(m.SubgraphsLength()):
    sg = m.Subgraphs(g)
    for k in range(sg.OperatorsLength()):
        op = sg.Operators(k); oc = m.OperatorCodes(op.OpcodeIndex())
        code = max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())
        nome = nomes.get(code, str(code)) if code != 32 else "CUSTOM:" + (oc.CustomCode() or b"").decode()
        cont[nome] += 1
        if nome == "STABLEHLO_CUSTOM_CALL":
            try:
                bo = op.BuiltinOptions2()
                o2 = tflite.StablehloCustomCallOptions(); o2.Init(bo.Bytes, bo.Pos)
                alvo = o2.CallTargetName().decode() if o2.CallTargetName() else '?'
                alvos[alvo] += 1
                if alvos[alvo] <= 2:
                    def desc(ti):
                        t = sg.Tensors(ti); q = t.Quantization()
                        sc = list(q.ScaleAsNumpy()) if q is not None and q.ScaleLength() else None
                        zp = list(q.ZeroPointAsNumpy()) if q is not None and q.ZeroPointLength() else None
                        return f"{t.Name().decode()[:50]} tipo={t.Type()} shape={list(t.ShapeAsNumpy()) if t.ShapeLength() else []} escala={sc} zp={zp}"
                    ins = [desc(op.Inputs(x)) for x in range(op.InputsLength()) if op.Inputs(x) >= 0]
                    outs = [desc(op.Outputs(x)) for x in range(op.OutputsLength())]
                    def tenta(nome):
                        try:
                            n = getattr(o2, nome + "Length")()
                            return bytes(getattr(o2, nome)(k) for k in range(n))[:300]
                        except Exception as e:
                            return f"({nome}: {e.__class__.__name__})"
                    cfg = tenta("BackendConfig"); attrs = tenta("CustomAttributes")
                    print("      metodos:", [x for x in dir(o2) if not x.startswith("_")][:30])
                    print(f"  [{alvo}] entradas={ins}\n      saidas={outs}\n      backend_config={cfg[:300]!r} attrs={attrs[:300]!r} ")
            except Exception as e:
                alvos[f"? {e!r}"[:60]] += 1
print(f"== {ARQ} [{ALVO}]")
for n, c in sorted(cont.items()):
    print(f"  {n:40} {c}")
print("  alvos STABLEHLO_CUSTOM_CALL:", dict(alvos))
