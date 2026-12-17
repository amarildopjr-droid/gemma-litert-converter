"""Compara a qualidade: Gemma 4 E2B QAT em GGUF (llama.cpp, CPU) x .litertlm (LiteRT-LM, CPU).
Mesmas perguntas da auditoria. Uso: python comparar_gguf.py PORTA_LLAMA_SERVER MODELO.litertlm"""
import json, sys, time, urllib.request
PORTA, LITERT = sys.argv[1], sys.argv[2]
sys.path.insert(0, "auditoria")
sys.argv = ["auditar.py", LITERT, "cmp"]
import auditar
AMOSTRA = dict(temperature=0.7, top_k=40, top_p=0.9)


def gguf(p):
    req = urllib.request.Request(f"http://127.0.0.1:{PORTA}/v1/chat/completions", method="POST",
        headers={"Content-Type": "application/json"},
        data=json.dumps({"messages": [{"role": "user", "content": p}], "max_tokens": 1200, **AMOSTRA}).encode())
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    return r["choices"][0]["message"]["content"], round(time.time() - t, 1), r.get("timings", {})


def litert(conv, p):
    t = time.time()
    return auditar.texto_de(conv.send_message(p)), round(time.time() - t, 1)


import litert_lm
litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
eng = litert_lm.Engine(LITERT, backend=litert_lm.Backend.CPU())
out = ["# GGUF QAT Q4_0 (llama.cpp) x .litertlm QAT (LiteRT-LM), ambos na CPU\n",
       f"Amostragem do GGUF: {AMOSTRA} (a do app). LiteRT-LM: padrao do motor.\n"]
for i, p in enumerate([auditar.HISTORIA] + list(auditar.PERGUNTAS)):
    a, ta, tim = gguf(p)
    with eng.create_conversation(max_output_tokens=1500) as conv:
        b, tb = litert(conv, p)
    ok_a = auditar.coerente(a, 120 if i == 0 else 8)
    ok_b = auditar.coerente(b, 120 if i == 0 else 8)
    out.append(f"\n## {'Historia' if i == 0 else 'Pergunta ' + str(i)}: {p}\n")
    out.append(f"\n### GGUF ({ta} s · {tim.get('predicted_per_second', 0):.1f} tok/s · {ok_a[1]})\n\n{a}\n")
    out.append(f"\n### .litertlm ({tb} s · {ok_b[1]})\n\n{b}\n")
    print(f"[{i}] gguf {ta}s {ok_a[1]} | litertlm {tb}s {ok_b[1]}", flush=True)
open("comparacao-gguf.md", "w").write("".join(out))
print("".join(out)[:6000])
