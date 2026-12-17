"""Auditoria automatica de um modelo .litertlm (CPU da maquina virtual).

Uso: python auditar.py MODELO.litertlm NOME [--mtp]
Gera auditoria-NOME.md e escreve APROVADO/REPROVADO em auditoria-NOME.resultado.
A velocidade na CPU nao representa a GPU do celular; serve so para comparar MTP ligado x desligado.
"""
import difflib, json, re, sys, time

import litert_lm

MODELO, NOME = sys.argv[1], sys.argv[2]
TEM_MTP = "--mtp" in sys.argv
try:
    litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
except Exception:
    pass

HISTORIA = "Conte a história dos Três Porquinhos para uma criança de 6 anos, em português, com começo, meio e fim."
PERGUNTAS = [
    "Explique em duas frases por que o céu é azul.",
    "Resuma em uma frase: O Suriem AI é um assistente que roda no celular, sem internet, e ajuda a lembrar tarefas.",
    "Quanto é 17 vezes 23? Responda só o número.",
    "Me dê 3 dicas curtas para não esquecer de tomar água durante o dia.",
]
chamadas = []


def criar_lembrete(texto: str, horario: str) -> str:
    """Cria um lembrete para o usuário.

    Args:
        texto: O que deve ser lembrado.
        horario: Quando lembrar, por exemplo "15:00" ou "amanhã às 8h".
    """
    chamadas.append(("criar_lembrete", texto, horario))
    return "Lembrete criado."


def ligar_tv(canal: str) -> str:
    """Liga a TV da sala no canal pedido.

    Args:
        canal: Nome ou número do canal.
    """
    chamadas.append(("ligar_tv", canal))
    return "TV ligada."


def texto_de(resp):
    try:
        return "".join(c.get("text", "") for c in resp.get("content", []) if c.get("type", "text") == "text")
    except Exception:
        return str(resp)


def coerente(t, minimo=8):
    palavras = re.findall(r"\w+", t.lower())
    if len(palavras) < minimo:
        return False, f"curto ({len(palavras)} palavras)"
    if len(palavras) < 8:
        return True, f"ok ({len(palavras)} palavras)"
    tri = list(zip(palavras, palavras[1:], palavras[2:]))
    dist = len(set(tri)) / max(1, len(tri))
    lixo = sum(1 for ch in t if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\t")) / max(1, len(t))
    if dist < 0.6:
        return False, f"muito repetitivo ({dist:.2f})"
    if lixo > 0.01:
        return False, "caracteres estranhos"
    return True, f"ok ({len(palavras)} palavras, variedade {dist:.2f})"


def rodar(mtp):
    kw = {"backend": litert_lm.Backend.CPU()}
    if mtp:
        kw["enable_speculative_decoding"] = True
    r = {"mtp": mtp}
    t0 = time.time()
    with litert_lm.Engine(MODELO, **kw) as eng:
        r["carga_s"] = round(time.time() - t0, 1)
        with eng.create_conversation(max_output_tokens=1500) as conv:
            t = time.time()
            h = texto_de(conv.send_message(HISTORIA))
            r["historia_s"] = round(time.time() - t, 1)
            r["historia"] = h
        r["perguntas"] = []
        for p in PERGUNTAS:
            with eng.create_conversation(max_output_tokens=200) as conv:
                r["perguntas"].append(texto_de(conv.send_message(p)))
        chamadas.clear()
        try:
            with eng.create_conversation(tools=[criar_lembrete, ligar_tv], max_output_tokens=200) as conv:
                conv.send_message("Me lembra de tomar o remédio às 15:00.")
            with eng.create_conversation(tools=[criar_lembrete, ligar_tv], max_output_tokens=200) as conv:
                conv.send_message("Liga a TV no canal Globo.")
            r["funcoes"] = list(chamadas)
        except Exception as e:
            r["funcoes"] = f"erro: {e!r}"
    return r


saida, motivos = [f"# Auditoria: {NOME}\n", f"Arquivo: `{MODELO.rsplit('/',1)[-1]}`\n"], []
try:
    sem = rodar(False)
except Exception as e:
    sem = None
    motivos.append(f"não carregou/gerou sem MTP: {e!r}")
com = None
if TEM_MTP:
    try:
        com = rodar(True)
    except Exception as e:
        motivos.append("O arquivo NÃO tem o rascunhador do MTP (tf_lite_mtp_drafter)" if "mtp_drafter not found" in repr(e) else f"não carregou/gerou com MTP: {e!r}")

for r in [x for x in (sem, com) if x]:
    tag = "MTP ligado" if r["mtp"] else "MTP desligado"
    ok, det = coerente(r["historia"], 120)
    tem = "porquinho" in r["historia"].lower()
    if not ok or not tem:
        motivos.append(f"história com {tag}: {det}{'' if tem else ', sem porquinhos'}")
    saida.append(f"\n## {tag}\n\nCarga: {r['carga_s']} s · História: {r['historia_s']} s · {det}\n\n### História\n\n{r['historia']}\n\n### Perguntas\n")
    for p, a in zip(PERGUNTAS, r["perguntas"]):
        ok2, det2 = coerente(a, 1)
        if not ok2:
            motivos.append(f"pergunta com {tag} ({p[:30]}…): {det2}")
        saida.append(f"- **{p}**\n  {a.strip()}\n")
    if "391" not in r["perguntas"][2]:
        saida.append(f"\n(Conta 17×23 errada com {tag}; só aviso, não reprova.)\n")
    saida.append(f"\n### Funções\n\n{json.dumps(r['funcoes'], ensure_ascii=False)}\n")
    if isinstance(r["funcoes"], list):
        nomes = {c[0] for c in r["funcoes"]}
        if not {"criar_lembrete", "ligar_tv"} <= nomes:
            saida.append(f"\n(Nem todas as funções foram chamadas com {tag}.)\n")

if sem and com:
    sim = difflib.SequenceMatcher(None, sem["historia"], com["historia"]).ratio()
    vel = sem["historia_s"] / max(0.1, com["historia_s"])
    saida.insert(2, f"\nSemelhança da história com MTP x sem MTP: {sim:.0%} · MTP {vel:.2f}x mais rápido na CPU (não é a GPU do celular)\n")
    fs, fc = sem["funcoes"], com["funcoes"]
    if isinstance(fs, list) and isinstance(fc, list) and len({c[0] for c in fc}) < len({c[0] for c in fs}):
        motivos.append("com MTP chamou menos funções que sem MTP")

res = "REPROVADO" if motivos else "APROVADO"
saida.insert(2, f"\n**Resultado: {res}**\n" + "".join(f"\n- {m}" for m in motivos) + "\n")
open(f"auditoria-{NOME}.md", "w").write("\n".join(saida))
open(f"auditoria-{NOME}.resultado", "w").write(res)
print(res, motivos)
