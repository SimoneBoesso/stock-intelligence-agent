# Piano: analisi Buffett multi-agente

Scritto il 2026-12-22, **prima** di scrivere codice. Le modifiche successive si
annotano in fondo, con data e motivo. Stato: bozza da approvare.

## 1. Cosa fa

L'utente sceglie una delle 20 società di `config/universe.yaml`. Il sistema:

1. controlla che l'ultimo 10-K e i 10-Q successivi siano scaricati, se no li scarica;
2. calcola nel codice i numeri che guarda Buffett, su 10 anni, e il valore intrinseco;
3. un agente legge i report (RAG) e giudica moat, management e prevedibilità;
4. un agente cerca sul web le notizie recenti e i rischi (Tavily);
5. un agente **bull** e uno **bear** argomentano a favore e contro;
6. un **giudice** assegna il voto su una scala e lo motiva.

**È una valutazione, non una previsione.** La domanda è "questa società supera i
criteri di Buffett, a questo prezzo?", non "il titolo salirà?". Che l'LLM non sappia
prevedere i titoli è già stato dimostrato (tag `forecast-v1`).

**Scopo:** un progetto da portfolio che mostri **orchestrazione di agenti** e **RAG**.

## 2. La scala

Due assi, come in Buffett: **qualità della società** e **prezzo**.

| Voto | Quando |
|---|---|
| **Compra** | società eccellente e margine di sicurezza ≥ 25% |
| **Prezzo da attendere** | società eccellente o buona, ma prezzo vicino o sopra il valore intrinseco |
| **Evita** | qualità insufficiente (moat debole, debito alto, utili instabili) |
| **Fuori dal cerchio** | business non prevedibile o modello non adatto (es. utili troppo ciclici per stimare il valore) |

Il voto lo dà il giudice, **dentro limiti fissati nel codice**. Esempio: non può dare
"Compra" se il margine di sicurezza calcolato è negativo. Se il giudice ci prova, il
conflitto si vede nella dashboard e non viene nascosto.

## 3. Chi fa cosa

| Passo | Chi | RAG / tool |
|---|---|---|
| 0. Dati presenti? Se no, scarica | codice | SEC EDGAR, XBRL, prezzi |
| 1. Metriche su 10 anni e valore intrinseco | **codice** (l'LLM non fa conti) | XBRL |
| 2. Qualità: moat, management, rischi | **agente analista**, con tool | `search_filings`, `get_metric` |
| 3. Contesto recente | **agente ricercatore**, con tool | `web_search` (Tavily) |
| 4. Tesi a favore | **agente bull** | solo il dossier dei passi 1–3 |
| 5. Tesi contro | **agente bear** | solo il dossier dei passi 1–3 |
| 6. Controllo delle citazioni | **codice** | citazioni contro passaggi e pagine |
| 7. Voto e motivazione | **giudice** | dossier + tesi + limiti del passo 1 |

I passi 2 e 3 girano **in parallelo**, così come i passi 4 e 5. La sequenza è un
grafo **LangGraph** (`StateGraph`) con uno stato condiviso tipizzato (il "dossier");
gli agenti con tool sono sotto-grafi ReAct. Ogni passo registra input,
output, tool chiamati, token e tempo: la dashboard mostra questa traccia, che è la
parte "orchestrazione" da far vedere.

**Regola per bull e bear:** possono usare solo fatti del dossier, e ogni fatto porta
il suo id (`M3` per una metrica, `F12` per un passaggio dei filing, `W4` per una fonte
web). Un'affermazione senza id, o con un id inesistente, viene scartata dal codice
prima che la veda il giudice.

## 4. Dati

| Cosa | Fonte | Stato oggi |
|---|---|---|
| Bilanci annuali, 10+ anni | SEC XBRL companyfacts | scaricati (`data/raw/xbrl`), da estendere a più campi |
| Testo dei filing | SEC, edgartools | da luglio 2025, ma **solo MD&A**: per Buffett servono anche **Item 1 (Business)** e **1A (Risk Factors)** del 10-K |
| Prezzo e numero di azioni | yfinance | prezzi fino al 18/12/2026, ma lo script non c'è più: va riscritto (piccolo) |
| Notizie e contesto | Tavily | nuova chiave API |

**"Controlla e scarica":** `ensure_data(ticker)` guarda la lista dei filing della SEC e
scarica solo i report più recenti che mancano (10-K e 10-Q successivi), più companyfacts
e prezzi se sono più vecchi di un giorno. Nella dashboard c'è una barra di avanzamento.

**Indice RAG:** riuso la ricerca ibrida che c'è già (embedding `bge-small` + BM25, fusi
con RRF, chunk con i titoli di sezione). Un 10-K con Item 1, 1A e 7 fa circa 300–500
passaggi: gli embedding si salvano su disco per filing, per non ricalcolarli a ogni
analisi.

## 5. Metriche (codice)

Su 10 anni, da XBRL: ricavi, utile netto, utile operativo, patrimonio netto, debito a
lungo termine, cash flow operativo, capex, azioni in circolazione, dividendi, buyback.

Derivate: ROE medio e minimo, margine operativo e sua stabilità, debito/utile netto,
owner earnings (CFO − capex), crescita per azione, utili trattenuti contro crescita
del valore (il "test del dollaro" di Buffett).

**Valore intrinseco:** DCF sugli owner earnings per azione. Crescita prudente (la
mediana storica, con un tetto), sconto al 10%, 10 anni più valore terminale. In
dashboard compare come un intervallo (scenario prudente / base), non come un numero
solo. Margine di sicurezza = 1 − prezzo / valore base.

**Casi speciali:**
- **Banche (JPM)**, e in parte V e MA: niente FCF o debito/utile. Si usano ROE, ROA,
  crescita del valore contabile per azione e P/B.
- **Ciclici (XOM, CVX):** medie sull'intero ciclo e un avviso esplicito.
- **BRK-B:** si analizza come le altre, ma il valore contabile pesa di più.

## 6. LLM

Groq, piano developer. `openai/gpt-oss-120b` per analista, bull, bear e giudice;
`gpt-oss-20b` per i passi semplici (es. riscrivere le query di ricerca). Tool calling e
output strutturato (pydantic e `strict_schema`, già presenti). Ollama resta per lo
sviluppo locale.

## 7. Dashboard (Streamlit)

1. Scelta della società, poi lo stato dei dati ("10-K del 2026-07-30 presente, 10-Q mancante").
2. **Verdetto:** voto, una riga di motivazione, valore intrinseco contro prezzo.
3. **Numeri:** grafici su 10 anni (ROE, margini, owner earnings, debito).
4. **Qualità:** giudizio su moat e management, ogni frase con la citazione del 10-K apribile.
5. **Dibattito:** tesi bull e bear affiancate, le affermazioni scartate in grigio.
6. **Web:** fonti con link e data.
7. **Traccia:** il grafo degli agenti, con chiamate, tool, token e tempi.

**Demo online:** le 20 analisi precalcolate in `data/sample/`, senza chiavi.
L'analisi live gira solo in locale.

## 8. Cosa si elimina

Prima: tag `earnings-brief-v1` sul commit attuale, così i risultati del brief restano
consultabili come `forecast-v1`.

**Si elimina:** `extraction/earnings.py`, `brief/card.py`, `brief/write.py`,
`brief/sources.py`, `brief/period.py`, `scripts/pipeline/download_earnings_sources.py`,
`scripts/tools/earnings_brief.py`, `scripts/evaluation/eval_briefs.py`,
`scripts/evaluation/eval_extraction.py`, `docs/earnings_agent_plan.md`,
`docs/extraction.md`, i relativi test e la dashboard attuale.

**Si tiene e si sposta in `rag/`:** `ranking.py` (BM25, RRF), `passages.py`
(`PassageSearch`, chunk con titoli), il controllo delle citazioni di `explain.py`
(`_quoted`, `closest_sentence`, `_known`).
**Si tiene così com'è:** `data/edgar.py`, `data/filings.py` (più sezioni del 10-K),
`data/xbrl.py` (passa da trimestri ad anni), `llm/call.py` (più tool calling),
`config.py`, `evaluation/stats.py`.

**`docs/results.md` e il README** si riscrivono: i risultati vecchi restano nel tag.

## 9. Struttura nuova

```
src/stock_intelligence/
  data/        edgar, filings, xbrl, prices, ensure (controlla e scarica)
  rag/         chunking, ranking, search (indice su disco), quotes (controllo citazioni)
  fundamentals/ metrics, valuation, sectors
  agents/      analyst, researcher, bull, bear, judge, tools, prompts
  orchestrator/ graph (LangGraph: nodi, stato, parallelismo), trace
  llm/         call (+ tool calling)
dashboard/     app, components
scripts/       analyze.py (CLI), precompute_demo.py
```

## 10. Come si misura (leggero, regole fissate prima)

1. **Numeri:** test unitari delle metriche contro valori XBRL controllati a mano (3 società).
2. **Citazioni:** quota di affermazioni con fonte valida, prima e dopo il controllo nel codice.
3. **Stabilità:** 3 esecuzioni per società; quante volte il voto cambia.
4. **Limiti del giudice:** quante volte il voto proposto viola i limiti del codice.
5. **Buon senso:** i voti sulle società che Berkshire possiede o ha posseduto (AAPL, V, MA,
   CVX) contro le altre. Non è una prova di correttezza, e lo diciamo.

## 11. Fasi (un commit o PR ciascuna)

| # | Fase | Fatto quando |
|---|---|---|
| 1 | Tag ed eliminazione del vecchio brief | `pytest` verde, repo senza codice morto |
| 2 | Dati: 10-K Item 1/1A/7, XBRL annuale, prezzi, `ensure_data` | dati delle 20 società aggiornati da zero con un comando |
| 3 | Fondamentali e valutazione (solo codice) | metriche e DCF per 20 società, test sui 3 casi controllati |
| 4 | RAG: indice su disco e tool `search_filings` | ricerca su un 10-K in < 1 s dopo il primo caricamento |
| 5 | Agenti: analista e ricercatore con tool, poi bull, bear e giudice | un'analisi completa da CLI per MSFT |
| 6 | Orchestratore: grafo, parallelismo, traccia, limiti del codice | traccia JSON completa, passi paralleli |
| 7 | Dashboard e demo precalcolata | demo online senza chiavi |
| 8 | Misure (sezione 10), README e results.md | numeri nel README |

## 12. Decisioni prese dopo la bozza

- **Orchestrazione:** LangGraph.
- **Prezzi:** yfinance (non è un'API ufficiale, ma basta per un portfolio).
- **Tasso di sconto:** 10% fisso.

## 13. Modifiche al piano

- 2026-12-22, fase 2:
  - dal 10-Q si tiene solo l'MD&A: i suoi Risk Factors ripetono quelli del 10-K (MSFT: 11.700 parole uguali) o dicono solo che nulla è cambiato;
  - **XOM** ha cambiato CIK nel 2026 (ExxonMobil Holdings Corporation): la storia è sul CIK precedente, ora indicato in `predecessors` di `config/universe.yaml`;
  - edgartools non trova il testo dell'MD&A nei 10-Q di **Mastercard** (solo il titolo): le sezioni sotto 100 parole si scartano, per MA resta l'MD&A del 10-K;
  - il numero di azioni della copertina SEC non è affidabile (GOOGL e META assenti, BRK-B e V fermi al 2010–2011): prezzo, azioni e capitalizzazione vengono da yfinance, che conta tutte le classi.
- 2026-12-22, fase 3:
  - **owner earnings in due versioni:** scenario base = cash flow operativo meno il capex fino all'ammortamento (il resto è investimento per crescere, come intende Buffett); scenario prudente = meno tutto il capex. Senza questa distinzione MSFT, META e GOOGL, che nel 2024–2026 spendono 3–4 volte l'ammortamento, risultavano care del 40–90%;
  - valutazione a livello di **società intera** (capitalizzazione, non prezzo per azione): il numero di azioni in XBRL non è affidabile per chi ha più classi;
  - **ciclici** (XOM, CVX): media su 10 anni e crescita zero; **banche e assicurazioni**: patrimonio × (ROE − g) / (r − g);
  - utile operativo: dove manca (JNJ, MRK, XOM) si usa l'utile ante imposte; crescita: dove il capex manca nei primi anni (NVDA) si usa la crescita dell'utile netto;
  - la stabilità dei margini si misura come **calo massimo in un anno** (≤ 5 punti), non come differenza tra massimo e minimo, che puniva i margini in crescita;
  - i controlli sui numeri usano dati costruiti a mano nei test (il CI non ha i dati SEC); su quelli reali ho verificato a campione XOM e MSFT.
- 2026-12-22, fase 4: gli embedding si salvano per filing in `data/cache/embeddings/` e si calcolano in `update_data.py`. Su CPU il primo calcolo richiede 9 s per MSFT (166 passaggi) e 69 s per JPM (992); dalla cache l'indice si costruisce in 0,02–0,12 s e una ricerca richiede 0,01–0,1 s. Il tool `search_filings` assegna gli id F1, F2… ai passaggi restituiti, e `verify` controlla le citazioni nel codice.
- 2026-12-22, fase 5 (con buona parte della 6):
  - il grafo LangGraph è già quello finale: analista e ricercatore in parallelo, poi `check` (codice), bull e bear in parallelo, giudice; traccia con tempi, chiamate ai tool e token per ogni nodo; limiti del codice sul voto;
  - gli agenti con tool sono sotto-grafi ReAct scritti con `StateGraph` e `ToolNode` (non l'agente prebuilt), con un tetto alle chiamate (analista 10, ricercatore 5);
  - la risposta finale strutturata si chiede su un trascritto testuale delle ricerche: con le chiamate ai tool nel contesto, `gpt-oss` a volte chiamava ancora un tool invece di rispondere, e Groq rifiutava la risposta. Serve anche `max_completion_tokens` alto (16k): il ragionamento consuma il budget;
  - la valutazione ha i suoi id (V1–V5), con la regola del 25% scritta, e gli id citati dentro il testo non contano come numeri;
  - il giudice non può scartare fatti, ma le sue motivazioni passano lo stesso controllo dei punti: i problemi si mostrano (`verdict_problems`). Su MSFT, nella prima prova, aveva scritto "un calo del 30%", che era un suo calcolo, e sbagliato;
  - prime prove: MSFT **wait** (qualità eccellente), JPM **wait** (buona); circa 70 s e circa 70k token per analisi; affermazioni scartate dal codice: 4–7 su 17–20 (citazioni accorciate con "…", numeri non presenti nella frase citata).
- 2026-12-23, misura 7 (aggiunta dopo i risultati): 25 società più economiche in `candidates` di `config/universe.yaml`, fuori dalla demo. Il codice permette "buy" solo per CI, CMCSA, MO e QCOM; con BMY e KHC come controllo sono 6 società × 3 run. Le altre 19 non sono state analizzate: non rispondono alla domanda. `measure.py --folder` tiene questi run e il loro riepilogo separati da quelli delle 20. Correzioni trovate sulle candidate: l'utile netto di TGT prima del 2021 ha un altro concetto XBRL, e il rendimento degli utili trattenuti non è definito se mancano gli anni iniziali.
- 2026-12-22, fase 8 (risultati in [results.md](results.md)):
  - la misura 1 ha trovato un errore: le proxy (DEF 14A, tabelle "pay versus performance") etichettano l'utile netto arrotondato e, depositate dopo il 10-K, vincevano come ultima riesposizione (MRK 2021: 12.345 invece di 13.049 milioni). Ora si usano solo 10-K e 10-Q;
  - la misura 2 ha trovato che il controllo delle citazioni era troppo severo: 180 delle 266 citazioni "non trovate" c'erano, con "…" al posto di parole omesse. Ora ogni pezzo (almeno 3 parole) deve essere nel testo, in ordine. Le 60 analisi sono state ricontrollate con il nuovo codice, senza rifare le chiamate all'LLM;
  - la misura 1 usa 3 società (MSFT, AAPL, JPM) e 8 cifre, come previsto.
- 2026-12-22, fasi 6–7:
  - **errore trovato con la dashboard:** gli split azionari (AAPL 4:1 nel 2020, NVDA, GOOGL e AMZN 20:1 nel 2022) non sono riesposti nei valori XBRL degli anni precedenti, e risultavano come una "diluizione" del 12% l'anno, che il giudice di AAPL aveva usato come motivazione. Ora gli split si riconoscono dai salti (≥ 1,6× in un anno, vicini a un numero intero) e le analisi della demo sono state ricalcolate;
  - **patrimonio netto negativo** per i buyback (HD, ABBV in 3 anni su 10): il ROE di quegli anni era −255% e il giudice di HD aveva dato "avoid" per un "ROE profondamente negativo". Ora il ROE non è definito dove il patrimonio è negativo e la pagina lo segnala; HD passa a "wait";
  - Groq a volte rifiuta una chiamata allo strumento con JSON non valido (`tool_use_failed`): l'agente ripete il passo spiegando l'errore e con temperatura 0,6 (a temperatura 0 ripeteva la stessa chiamata sbagliata);
  - un nodo che fallisce (analista o ricercatore) non ferma l'analisi: l'errore compare nella traccia e nella pagina;
  - la dashboard segue i passi in diretta (`stream_analysis`, LangGraph `stream_mode` updates + values);
  - la demo online legge `data/sample/analyses/`: degli articoli web si tengono solo titolo, link, data e la frase citata (il testo appartiene all'editore); dei filing SEC solo i passaggi citati.
- 2026-12-22: orchestrazione con **LangGraph** invece di un grafo scritto a mano (scelta dell'utente: è riconoscibile in un portfolio).
