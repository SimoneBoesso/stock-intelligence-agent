# Piano: scheda verificata dei risultati trimestrali

Scritto il 2026-12-21, **prima** di scrivere codice. Le modifiche successive si
annotano in fondo, con data e motivo. Stato: scheda, spiegazioni (A5) e giudice (j2) congelati; fatta la prova sulle 15 società mai viste (sezione 10); versione B1 provata sul trimestre precedente (sezione 12).

## 1. Cosa fa

Input: una società e un trimestre. Output: una scheda breve con

1. i **numeri chiave** (ricavi, utile netto, EPS) e la variazione su un anno prima;
2. **perché** sono cambiati, con la fonte di ogni frase;
3. **"non trovato"** quando il dato o la causa non c'è.

Perché questo e non la previsione: la previsione a 30 giorni non batte "sempre
up" ([results.md](results.md)), l'estrazione dai comunicati invece funziona
([extraction.md](extraction.md)). La previsione è un esperimento chiuso, archiviato nel tag `forecast-v1`.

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
| Scheda con i soli numeri (ora parte di `scripts/tools/earnings_brief.py`) | c'è, provata sui 6 comunicati di Microsoft |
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
- prompt e regole si mettono a punto su 5 società (**MSFT, COST, CVX, PG, XOM**); il
  risultato si riporta sulle altre 15;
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
- **2026-12-22, versione A scritta** (`brief/passages.py`, `brief/explain.py`,
  `scripts/tools/earnings_brief.py`), prima di vedere risposte dell'LLM:
  - società di messa a punto: MSFT, più COST, CVX, PG e XOM, di cui avevamo già letto
    gli errori di estrazione e che quindi non possono stare nel test finale;
  - i documenti di un trimestre sono il comunicato e il primo 10-Q/10-K accettato entro
    45 giorni: la scheda completa esiste solo da quando c'è anche quest'ultimo;
  - ogni frase deve copiare una citazione; il codice controlla che citazione e numeri
    siano nel passaggio. Vale per A, B e C allo stesso modo. Non dice se la frase
    interpreta bene la fonte: quello è il compito del giudice.
- **2026-12-22, primo giro della versione A (A1)** sulle 5 società di messa a punto, un
  comunicato ciascuna, 36 frasi. Giudizi di un'AI (Claude), non ancora ricontrollati a mano:
  - 17 frasi buone, 19 no; il controllo del codice ne ha segnalate 5 delle 19, le altre 14
    avevano citazione e numeri veri;
  - tipi di errore: una parte presentata come tutta la società (7), non spiega ma ripete il
    risultato (4), effetto piccolo dato come causa (4), periodo di nove mesi invece del
    trimestre (4).
- **2026-12-22, correzioni prima del secondo giro (A2)**, uguali per tutte le società:
  - scheda: se una riga della tabella contiene il valore XBRL di un anno prima, il valore di
    quest'anno si prende da quella riga (esatto e con la stessa definizione). Prima 54
    variazioni su 61 erano giuste sui comunicati delle 5 società, ora 61 su 61; P&G ottobre
    2026 passava da circa 0% a +1%. La regola è nata su questi stessi dati: va verificata
    sulle altre 15 società;
  - passaggi: ogni pezzo porta i titoli sotto cui si trova. Senza, "utile -1% a 868 milioni"
    sembrava di P&G ed era del solo settore Beauty;
  - prompt: niente frasi che ripetono il risultato, confrontare la dimensione della causa con
    la variazione, guardare anche l'anno prima, nominare il settore;
  - l'EPS non si spiega più a parte: ripeteva le frasi sull'utile;
  - controllo dei numeri: 7,66 miliardi e 7.660 milioni sono lo stesso numero.
- **2026-12-22, secondo giro (A2):** 25 frasi, 13 buone (52%) contro 17 su 36 (47%) di A1:
  nessun miglioramento reale. Restano una parte presentata come tutta la società e cause
  piccole date come principali, anche quando il prompt lo vieta. In più i titoli aggiunti ai
  passaggi avevano peggiorato la ricerca (P&G: perso il passaggio sulle vendite totali).
- **2026-12-22, correzioni prima del terzo giro (A3):**
  - i titoli si mostrano all'LLM ma non contano per la ricerca;
  - le ricerche contengono i numeri già verificati della scheda ("$23.3 billion"), che
    distinguono il passaggio sulla società da quelli sui settori. Su 9 passaggi scelti a mano
    nelle 5 società: A1 ne trovava 7, A2 6; le nuove ricerche, solo per parole chiave, 9;
  - una citazione vera con il numero di passaggio sbagliato viene ricollegata al passaggio giusto;
  - il prompt **non** cambia più: due giri mostrano che non è lì il problema.
- **Confronto deciso prima di vedere A3:** stesse ricerche e stesso prompt con `gpt-oss-20b` e
  `gpt-oss-120b`, per capire se il limite è il modello.
- **2026-12-22, terzo giro (A3), 5 comunicati, giudizi di un'AI:**

  | | Frasi | Buone | Passaggi giusti trovati |
  |---|---|---|---|
  | A1, `gpt-oss-20b` | 36 | 17 (47%) | 7 su 9 |
  | A2, `gpt-oss-20b` | 25 | 13 (52%) | 6 su 9 |
  | A3, `gpt-oss-20b` | 26 | 17 (65%) | 9 su 9 |
  | A3, `gpt-oss-120b` | 23 | 15 (65%) | 9 su 9 |

  Un solo giro per versione e poche frasi: la differenza tra 47% e 65% non è una prova. Il
  modello grande non ha una quota di frasi buone più alta, anche se coglie due cause difficili
  che il piccolo manca (Microsoft: la perdita su OpenAI dell'anno prima; P&G: il margine lordo).
- **2026-12-22, cambio di ordine: il giudice prima dell'agente.** Con i passaggi giusti tutti
  trovati, circa una frase su tre resta sbagliata: il limite ora è leggere, non cercare. Si
  misura quindi A contro A + giudice; l'agente viene dopo, e solo se restano cause non trovate.
- **2026-12-22, giudice j1** (`brief/judge.py`), scritto prima di vederne le risposte: modello
  `gpt-oss-120b`, diverso da chi scrive (`gpt-oss-20b`). Si prova sulle 110 frasi dei tre giri.
  Il prompt è nato dagli errori visti su queste stesse frasi, quindi il risultato qui è
  ottimistico: quello che conta sarà sulle 15 società tenute da parte. 40 frasi scelte a caso
  vengono etichettate anche a mano, senza vedere i giudizi dell'AI.
- **2026-12-22, esito di j1 (110 frasi, etichette di un'AI):** trova 35 errori su 48 ma boccia
  35 frasi buone su 62. Tra le frasi accettate restano sbagliate il 32%, contro il 39% del solo
  controllo del codice: troppo poco per tenerlo così. Leggendo le motivazioni:
  - "è vero?" e "è abbastanza grande?" erano nella stessa domanda: 17 bocciature su 35 erano
    cause vere ma parziali;
  - 9 erano passaggi contabili ovvi ("più utile operativo alza l'utile netto") respinti
    perché non scritti nella fonte;
  - in alcuni casi aveva ragione lui e torto le etichette (Chevron: "international" non nominato).
- **2026-12-22, giudice j2 e versione A4, scritti prima di vederne le risposte:**
  - il giudice risponde a domande separate (periodo, parte dell'azienda, direzione, importi,
    presente anche l'anno prima) e il verdetto lo decide il codice;
  - il peso di una causa lo calcola il codice: importo nella citazione diviso variazione totale,
    mostrato nella scheda ("circa 2% della variazione"). Una causa piccola non è più un errore,
    purché si veda che è piccola;
  - le etichette ora dicono solo se la frase è fedele alla fonte, e riguardano A3 (49 frasi, 16
    sbagliate). Sono state riviste **dopo** aver letto j1: ragione in più per l'etichettatura a mano.
  - **Regola decisa ora:** il giudice si tiene se, sulle etichette a mano, trova almeno 6 errori
    su 10 e boccia al massimo 2 frasi buone su 10. Altrimenti si lascia spento e lo si scrive.
- **2026-12-22, esito di A4 e j2 sulle 5 società di messa a punto** (etichette di un'AI):

  | | Frasi | Sbagliate | Trovate dal giudice | Buone bocciate |
  |---|---|---|---|---|
  | A3 | 49 | 16 | 10 | 6 su 33 |
  | A4 | 26 | 7 | 6 | 2 su 19 |

  In A4 le frasi buone sono 19 su 26 (73%); togliendo quelle respinte dal giudice, 17 su 18.
  Per Microsoft il modello ora cita la perdita su OpenAI dell'anno prima, con il suo peso.
- **2026-12-22, A5:** uguale ad A4 per ricerche e prompt; cambia solo il controllo del codice,
  che cerca i numeri della frase nella citazione e non in tutto il passaggio (per Costco un
  importo inventato, 4.293 milioni, compariva altrove nel testo).

## 9. La prova sulle società mai viste (decisa il 2026-12-22, prima di eseguirla)

- **Cosa:** A5 con `gpt-oss-20b` e giudice j2 con `gpt-oss-120b`, sull'ultimo comunicato di AAPL,
  GOOGL, AMZN, META, NVDA, BRK-B, JPM, V, UNH, JNJ, MA, HD, ABBV, MRK, PEP.
- **Congelato:** da qui prompt, ricerche, regole e controlli non cambiano fino al risultato.
  Se uno script si rompe si corregge il guasto, e lo si scrive.
- **Etichette:** un campione casuale di 50 frasi, etichettato a mano da Simone senza vedere i
  giudizi dell'AI né del giudice. Una frase è `good` se la fonte la dice o la implica in modo
  ovvio, nomina il settore se riguarda un settore, e parla del trimestre giusto nella direzione giusta.
- **Il giudice si tiene** se trova almeno 6 errori su 10 e boccia al massimo 2 frasi buone su 10.
- **Si riporta comunque:** frasi buone prima e dopo il giudice, con intervalli di confidenza;
  quante frasi sono state tolte; le schede rimaste senza spiegazione.

## 10. Risultato sulle società mai viste (2026-12-22)

83 frasi, tutte le 15 schede con almeno una spiegazione prima del giudice. Tra parentesi
l'intervallo di confidenza al 95% (Wilson; tratta le frasi come indipendenti, quindi è ottimista).

| | Campione di 50 (previsto) | Tutte le 83 (aggiunto dopo) |
|---|---|---|
| Frasi buone prima del giudice | 27/50, 54% (40-67) | 49/83, 59% (48-69) |
| Errori trovati dal giudice | 17/23, 74% (54-87) | 23/34, 68% (51-81) |
| Frasi buone bocciate | 4/27, 15% (6-32) | 10/49, 20% (11-34) |
| **Frasi buone dopo il giudice** | **23/29, 79% (62-90)** | **39/50, 78% (65-87)** |

**Scostamenti dal piano, da dichiarare sempre insieme ai numeri:**

- Le etichette dovevano essere a mano, di Simone. Le ha date invece un'AI (Claude), che ha anche
  aiutato a scrivere il sistema e **aveva già visto i giudizi del giudice**. Non sono cieche.
- La regola per tenere il giudice chiedeva etichette a mano, quindi **non è verificata**. Con le
  etichette dell'AI le soglie sono rispettate sul campione; su tutte le 83 le frasi buone bocciate
  sono 20,4%, appena oltre il limite del 20%.

**Cosa si è visto:**

- Rispetto alle 5 società di messa a punto il risultato scende (dopo il giudice: 17/18 contro 39/50).
- Circa 20 errori su 34 hanno la stessa causa: la fonte parla dell'anno o dei nove mesi, non del
  trimestre (AAPL, JPM, PEP, V, META, UNH). Il giudice ne lascia passare 9.
- Due società restano senza spiegazioni dopo il giudice: AAPL (giusto, erano tutte sull'anno)
  e BRK-B (3 frasi buone bocciate).

**Da qui in poi** queste 15 società non sono più "mai viste". Una modifica al sistema va
provata su un trimestre diverso.

## 11. Versione B1 e seconda prova (decisa il 2026-12-22, prima di eseguirla)

**Cosa cambia rispetto ad A5 + j2:**

1. **Periodo, controllato dal codice** (`brief/period.py`): una citazione che parla di nove mesi o
   dell'anno viene respinta, e i passaggi che parlano solo di periodi lunghi non arrivano all'LLM.
2. **Citazioni riparate:** se l'LLM salta qualche parola, la citazione diventa la frase vera del
   documento; codice e giudice controllano su quella.
3. **Giudice j3:** tolta la domanda sulla voce "già presente un anno prima": sulle 158 frasi votate
   aveva bocciato 6 frasi buone e solo 4 sbagliate.
4. **Giudice dentro la scheda** (`brief/write.py`): si mostrano solo le frasi che superano codice e
   giudice. Il giudice legge solo quelle non respinte dal codice.

**Sulle frasi già votate** (83 della prima prova, riusando i voti di j2) la scheda mostrerebbe 47
frasi, 41 giuste (87%), contro 39 su 50 (78%). È ottimista: le regole sono nate guardando queste frasi.

**Protocollo della seconda prova:**

- **Dati:** il trimestre **precedente** (comunicati di luglio-settembre 2026) delle 20 società. Le
  società sono note, i documenti no.
- **Congelato:** B1 non cambia fino al risultato. Se uno script si rompe si corregge il guasto e lo si scrive.
- **Misura principale:** quota di frasi giuste tra quelle **mostrate**, con intervallo al 95%.
  Obiettivo: almeno 85%.
- **Si riporta anche:** frasi giuste prima dei controlli, frasi giuste scartate, frasi mostrate per scheda,
  schede senza spiegazioni.
- **Etichette:** date da un'AI (Claude) su tutte le frasi, con la stessa definizione della sezione 9,
  **prima** di guardare l'esito di codice e giudice. Restano voti di un'AI, non di una persona.

## 12. Risultato della seconda prova (2026-12-22)

102 frasi, 20 società (Exxon senza frasi: nessun numero estratto dal comunicato).

| | Frasi | Giuste |
|---|---|---|
| Senza controlli | 102 | 75, 74% (64-81) |
| Dopo il codice | 65 | 58, 89% (79-95) |
| **Mostrate (codice e giudice)** | **56** | **49, 88% (76-94)** |

- **Obiettivo (almeno 85%):** la stima lo supera, l'intervallo no (parte da 76%).
- **Il giudice qui non è servito:** dei 7 errori lasciati dal codice non ne ha trovato nessuno, e ha
  bocciato 9 frasi giuste.
- **Il codice è troppo severo:** 17 frasi giuste respinte, di solito per una citazione copiata
  con una piccola differenza, un calcolo giusto che non è nella citazione o "11%" al posto di "11,0%".
- **Schede senza spiegazioni:** COST, UNH, XOM.
- **Etichette:** di un'AI (Claude), date prima di vedere l'esito delle singole frasi. Era però già
  visibile quante frasi erano state accettate per ogni società.

## 13. Stato al 2026-12-22

- **Previsione archiviata** nel tag `forecast-v1`: in `main` resta solo la scheda.
- **Niente agente (versione B), per ora:** le ricerche fisse trovano i passaggi giusti e il problema
  era leggerli bene. L'agente torna utile solo se una prova mostra cause che le ricerche non trovano.
- **Aperti:** controlli del codice troppo severi, utilità del giudice da dimostrare, Exxon senza numeri.
