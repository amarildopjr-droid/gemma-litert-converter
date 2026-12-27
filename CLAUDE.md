# Leia antes de qualquer coisa: regras do dono
Valem para toda IA que abrir este repositório, antes de abrir outro arquivo ou rodar um comando. Depois delas, leia só o `HANDOFF.md`, se existir.

## 1. Não gastar tokens à toa
- **Processo demorado (build, conversão de modelo, simulação, teste, download):**
  1. Antes de esperar, diga a previsão, com base no tempo das vezes anteriores.
  2. **Olhe UMA vez, no fim da previsão.** Nada de checar de 10 em 10 minutos, nem em laço, nem "só para ver".
  3. Se não terminou, dê uma nova previsão e olhe só no fim dela.
  4. Se der para agendar a volta, agende em vez de ficar esperando.
  5. Anote no HANDOFF quanto demorou de verdade, para a próxima previsão ser boa.
- Já aconteceu mais de uma vez, inclusive numa conversão de modelo, e o dono teve que repetir a regra. **Não faça ele repetir.**
- Abra só o arquivo da parte que vai mudar. Em arquivo grande, use `grep`. Não releia histórico inteiro.

## 2. Antes de fazer
- Proponha primeiro, faça depois do ok dele.
- Procure solução pronta de código aberto antes de criar do zero.
- Veja no HANDOFF o que já foi testado e deu errado, para não repetir.
- Se um teste falhar, no máximo 3 consertos por rodada. Depois pare, anote e conte a ele.

## 3. Como trabalhar
- Português, respostas curtas. Ele não tem PC: faz tudo pelo celular.
- Código em arquivos separados dentro de `src`. O yml só chama os passos.
- HANDOFF sempre em dia: o que foi feito, o que deu errado e quanto demorou.
- Nunca escreva senhas ou chaves aqui.

## 4. Repositório novo
Todo repositório novo do dono já nasce com este arquivo, copiado inteiro, e com um `HANDOFF.md`.

Se o HANDOFF deste projeto tiver uma regra mais específica, vale a do HANDOFF.
