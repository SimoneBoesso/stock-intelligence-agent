# Piano: scheda verificata dei risultati trimestrali

Scritto il 2026-12-21, **prima** di scrivere codice. Le modifiche successive si
annotano in fondo, con data e motivo. Stato: fatto il punto 1 della sezione 5 (scheda con i soli numeri).

## 1. Cosa fa

Input: una società e un trimestre. Output: una scheda breve con

1. i **numeri chiave** (ricavi, utile netto, EPS) e la variazione su un anno prima;
2. **perché** sono cambiati, con la fonte di ogni frase;
3. **"non trovato"** quando il dato o la causa non c'è.

Perché questo e non la previsione: la previsione a 30 giorni non batte "sempre
up" ([results.md](results.md)), l'estrazione dai comunicati invece funziona
([extraction.md](extraction.md)). La previsione resta nel repo come esperimento chiuso.

## 2. Chi fa cosa

| Passo | Chi | RAG? |
|---|---|---|
| 1. Estrarre i numeri dal comunicato | LLM, una chiamata, documento intero | no |
| 2. Calcolare le variazioni | codice (l'LLM non fa conti) | no |
| 3. Cercare il perché | **agente** | sì |
| 4. Verificare ogni frase contro la fonte | giudice: LLM, una chiamata per frase | sì |
| 5. Correggere solo le frasi bocciate | **agente**, al massimo 2 volte | sì |

**Strumenti dell'agente:** cerca in un documento · cerca nei trimestri precedenti ·
leggi una sezione · "ho finito" / "causa non trovata".

**Limiti fissi, imposti dal codice:**
- al massimo 6 ricerche per scheda;
- solo documenti accettati dalla SEC entro la data della scheda;
- una risposta illeggibile del giudice vale come bocciatura;
- una frase ancora bocciata dopo 2 correzioni viene tolta.

## 3. Cosa c'è già e cosa manca

| Pezzo | Stato |
|---|---|
| Estrazione dei numeri (`extraction/earnings.py`) e verità XBRL | c'è |
| 120 comunicati di 20 società, da luglio 2025 | c'è |
| Indice dei documenti SEC (comunicati e MD&A di 10-Q/10-K) | c'è |
| Ricerca hybrid | c'è, ma misurata solo sulle news: va rimisurata qui |
| Valori di un anno prima (da XBRL) e variazioni | c'è (`brief/card.py`); manca l'EPS del quarto trimestre, che XBRL non riporta |
| Fattori di rischio (Item 1A) | **non** sono nell'indice: fuori dalla prima versione |
| Scheda con i soli numeri (`scripts/tools/earnings_card.py`) | c'è, provata sui 6 comunicati di Microsoft |
| Strumenti, agente, giudice | da scrivere |

## 4. Come si misura

| Domanda | Misura | Verità |
|---|---|---|
| I numeri sono giusti? | accuratezza per campo | XBRL |
| Il RAG trova il passaggio giusto? | recall@5 sui passaggi che contengono il numero vero | XBRL, senza etichette |
| Le frasi sono sostenute? | % di frasi sostenute dalla fonte citata | controllo a mano |
| Il giudice è affidabile? | errori trovati e falsi allarmi | circa 100 frasi etichettate a mano, alla cieca |
| Quanto costa? | chiamate, token e secondi per scheda | – |

**Confronti, sugli stessi comunicati:**
- **A. Fisso:** sempre le stesse 3 ricerche, nessun giudice:
  1. documento del trimestre: cause della variazione dei ricavi;
  2. documento del trimestre: cause della variazione di costi, margini e utile;
  3. documento del trimestre precedente: previsioni e avvertimenti della società.
- **B. Agente:** sceglie lui cosa cercare, dove e quando fermarsi, nessun giudice.
- **C. Agente + giudice.**
- **A parità di condizioni:** stessi documenti, stesso indice, stesso modello e
  al massimo 30 passaggi letti per scheda (A: 3 ricerche × 10; B: fino a 6 × 5).
  Così, se B vince, non è perché ha letto di più.
- Controllo a parte: **documento intero al posto del RAG**, dove entra nel prompt.

**Regole decise prima:**
- prompt e regole si mettono a punto su 5 società; il risultato si riporta sulle altre 15;
- l'agente si tiene solo se B batte A sulle frasi sostenute **senza** trovare meno cause;
  il giudice solo se C batte B. Altrimenti si tiene la versione più semplice, e lo si scrive;
- si riportano anche i risultati negativi e quante frasi sono state tolte.

## 5. Ordine di lavoro

1. Passi 1 e 2 su **una società e un comunicato**: scheda con i soli numeri.
2. Versione A, con le fonti.
3. Agente (B) su quello stesso comunicato, leggendo a mano ogni passo.
4. Etichettare circa 100 frasi, poi aggiungere il giudice (C).
5. Misura sulle 15 società tenute da parte.
6. La scheda diventa la pagina principale della demo.

## 6. Fuori dalla prima versione

Consigli di investimento, chat libera, altri tipi di documenti, più agenti che
discutono tra loro, nuove società oltre alle 20.

## 7. Da decidere

- Il giudice: stesso modello dell'agente o uno diverso (preferibile)?
- Quali 5 società usare per la messa a punto?
- Nome del progetto: "Stock Intelligence Agent" va ancora bene?

## 8. Modifiche al piano

- **2026-12-21, prima di scrivere codice:** definite le 3 ricerche della versione A
  e fissato lo stesso numero massimo di passaggi per A e B. Prima B poteva fare
  il doppio delle ricerche di A, quindi il confronto non era equo.
- **2026-12-22, punto 1 fatto.** Sui 6 comunicati di Microsoft, 15 variazioni calcolate
  su 16 coincidono con quelle scritte nel comunicato. L'unica diversa (utile, luglio
  2025: +23% invece di +24%) nasce dal fatto che l'LLM ha estratto la cifra arrotondata
  del titolo invece di quella esatta in tabella: errore già noto, da correggere nel
  prompt v3 (docs/extraction.md, sezione 8).
