# Come nasce una previsione

Questo documento spiega cosa entra in una previsione, come viene usato e come
viene valutata. I percorsi senza `scripts/` sono relativi a `src/stock_intelligence/`.

> Progetto dimostrativo, non è consulenza finanziaria.

---

## 1. La domanda

Per un **ticker** e una **data di previsione D**:

> Nei prossimi **30 giorni di borsa** il titolo farà **meglio (`up`) o peggio
> (`down`) di SPY**?

SPY è l'ETF che replica l'S&P 500: è il "mercato". Confrontarsi con SPY
toglie l'effetto del mercato nel suo insieme.

---

## 2. La regola d'oro: niente futuro

Tutto quello che entra nella previsione viene da **prima di D**.

```
         news usate                metriche           base label       esito label
  [D-30gg ............ D 00:00 UTC)   ≤ chiusura D-1     chiusura D     chiusura D+30 (giorni di borsa)
  ─────────────────────────────┼─────────────────────────┼──────────────────────────┼──
                               D                    (il job gira alle 18:30 CET,
                                                     mercato USA ancora aperto)
```

- **News:** pubblicate nella finestra `[D − 30 giorni, D)`, con D a mezzanotte UTC.
- **Metriche:** calcolate con le chiusure **fino al giorno di borsa prima di D**.
  La barra di D è esclusa, perché alle 18:30 italiane la borsa USA è ancora aperta.
- **Label:** si calcola solo dopo, dalla chiusura di D a quella di 30 giorni di
  borsa dopo.

Queste regole sono coperte da test:
- `tests/test_point_in_time_retrieve.py` controlla le news;
- `tests/test_features.py` controlla le metriche.

---

## 3. Gli input

### 3.1 News (RAG)

| Passo | Cosa succede | Dove |
|---|---|---|
| Archivio | News Finnhub (con titolo e sommario) + GDELT (solo titolo, archivio non più aggiornato dal job) → `news.parquet` | `data/finnhub.py`, `data/gdelt.py`, `data/news.py` |
| Indice | Testo = titolo + sommario → vettore con `BAAI/bge-small-en-v1.5` → LanceDB, con ticker e `published_at` | `rag/index.py` |
| Query | Frase fissa: `"{TICKER} company news earnings"`, trasformata in vettore con lo stesso modello | `scripts/forward/forward_log.py` |
| Filtro | `ticker = TICKER` **e** `D − 30gg ≤ published_at < D`, applicato **prima** della ricerca (`prefilter`) | `rag/retrieve_news.py` |
| Top-k | Le **5** news più vicine alla query (similarità coseno) | `--k`, default 5 |
| Doppio controllo | Le date vengono ricontrollate in pandas come timestamp veri | `rag/retrieve_news.py` |

**In pratica:** l'agente riceve le 5 news più "somiglianti" a
*company news earnings* tra quelle uscite nell'ultimo mese.

**Versioni del retrieval** (`--retrieval`, salvata in `retrieval_version`):

| Versione | Cosa vede l'LLM |
|---|---|
| `v1-vector` (default) | quanto descritto sopra |
| `v2-hybrid` | 5 news da ricerca vettoriale + BM25 (parole chiave) fuse con RRF, senza titoli quasi uguali |
| `v3-hybrid-filings` | le news di `v2-hybrid` + i 2 migliori blocchi di filing SEC (item degli 8-K e comunicato, MD&A di 10-Q/10-K) accettati dalla SEC negli ultimi 100 giorni, in una sezione a parte del prompt |

Per i filing l'istante di pubblicazione è l'ora di accettazione SEC
(`acceptanceDateTime`, UTC), non la data del filing: un 8-K accettato alle 22:00
non entra nella previsione di quel giorno. Le versioni si confrontano sulle
stesse righe: `scripts/evaluation/eval_retrieval.py` misura il retrieval da solo
(NDCG@5), `eval_independent.py --retrieval ...` l'effetto sulle previsioni.

### 3.2 Metriche di prezzo (features)

Calcolate in `features.py`, per ticker, dai prezzi giornalieri yfinance (chiusure aggiustate) in
`prices.parquet`:

| Feature | Formula | Significato |
|---|---|---|
| `ret_1d` | close_t / close_t−1 − 1 | rendimento dell'ultimo giorno |
| `ret_5d` | close_t / close_t−5 − 1 | rendimento dell'ultima settimana di borsa |
| `ret_21d` | close_t / close_t−21 − 1 | rendimento dell'ultimo mese di borsa |
| `vol_21d` | deviazione standard dei `ret_1d` sugli ultimi 21 giorni | quanto si è mosso il titolo (rischio) |
| `ex_ret_5d` | `ret_5d` del titolo − `ret_5d` di SPY | ha fatto meglio o peggio del mercato nell'ultima settimana? |
| `ex_ret_21d` | `ret_21d` del titolo − `ret_21d` di SPY | ha fatto meglio o peggio del mercato nell'ultimo mese? |

- **Quale giorno si usa:** `metrics_asof(ticker, D)` prende l'**ultima riga con
  data < D**. Di sabato o domenica è quindi la chiusura del venerdì.
- **Se mancano i dati:** con meno di 22 chiusure le metriche non esistono, e se
  l'ultima chiusura è più vecchia di 7 giorni si considerano scadute. In
  entrambi i casi `metrics_asof` dà errore invece di usare numeri sbagliati.
- **Nel prompt** arrivano formattate come percentuali leggibili, per esempio
  `21-trading-day return: -3.84%` (`format_metrics`).

Le ultime due sono **relative a SPY**, come il target: dicono se il titolo
sta già facendo meglio o peggio del mercato, non solo se sale o scende.

---

## 4. Le due varianti

Per ogni (ticker, D) `forward_log.py` fa **due previsioni sulle stesse news**:

| Variante | Cosa vede l'LLM |
|---|---|
| `news` | solo le 5 news |
| `news_metrics` | le stesse 5 news + le 6 metriche |

Confrontandole si capisce se le metriche aiutano. Se le metriche non ci sono,
`news` si fa comunque e `news_metrics` fallisce senza essere salvata.

---

## 5. Dal prompt alla previsione

1. **Prompt** (`agent/prompt.py`): contiene il compito (direzione a 30 giorni contro
   SPY), il blocco METRICS (o "No metrics provided") e il blocco NEWS. Per ogni
   news ci sono la data, i primi 500 caratteri, la fonte e l'URL. Le regole sono:
   - usare solo questi dati;
   - citare le fonti, cioè gli URL delle news oppure `"METRICS"`;
   - rispondere **solo** con un JSON.
2. **LLM** (`llm/call.py`):
   - **ufficiale:** Groq `openai/gpt-oss-20b`, temperatura 0.2;
   - **sviluppo:** `LLM_PROVIDER=ollama` con `qwen2.5:7b-instruct` in locale.
   - Ogni riga salva il nome del modello usato.
   - Sui limiti di Groq: se il rate limit è breve aspetta e riprova; se è finita
     la quota giornaliera si ferma.
3. **Parsing e validazione** (`agent/forecast.py` + `schemas/forecast.py`): estrae il
   JSON e lo valida con Pydantic.

   | Campo | Vincolo |
   |---|---|
   | `ticker`, `forecast_date` | stringhe |
   | `direction` | `up` o `down` |
   | `confidence` | numero tra 0 e 1 |
   | `rationale` | testo non vuoto |
   | `sources` | almeno una fonte |

   Se la validazione fallisce, il modello viene richiamato **una volta** con
   l'errore nel prompt.

---

## 6. La baseline: regressione logistica

Serve solo come **termine di paragone**: l'LLM non la vede mai.

- **Input:** le **stesse 6 metriche**, con lo stesso sfasamento di un giorno
  (`lag_features`).
- **Modello:** `StandardScaler` + `LogisticRegression`, allenato sulle label
  **prima del 2023-01-01** (`baseline.py`).
- **Output salvato nella riga:**
  - `logreg_pred`, la direzione;
  - `logreg_p_up`, la probabilità di `up`.
- **Confronto:** `compare_paired` (`evaluation/stats.py`) conta solo i casi in cui LLM e logistica
  **non sono d'accordo**. Sono gli unici che dicono chi è migliore.

---

## 7. Cosa viene salvato e come si valuta

Ogni previsione è una riga di `data/processed/forward_forecasts.parquet`. Una
previsione salvata non viene mai sostituita, tranne quando la si rifà con `--force` (`forward/registry.py`).

| Gruppo | Colonne |
|---|---|
| Chiave | `ticker`, `forecast_date`, `variant` |
| Modalità | `mode`: `forward` (fatta in tempo reale) o `backfill` (ricostruita dopo) |
| Previsione | `pred`, `confidence`, `rationale`, `sources`, `n_news`, `n_filings` |
| Contesto | `embed_model`, `llm_model`, `k`, `retrieval_version`, metriche, `logreg_pred`, `logreg_p_up` |
| Esito | `label`, `correct`, `resolved_at_utc` |

**La label** (`labels.py`):

```
fwd_ret     = close[t+30] / close[t] − 1        (30 giorni di borsa)
excess_ret  = fwd_ret(titolo) − fwd_ret(SPY)
label       = up se excess_ret > 0, altrimenti down
```

**Il resolve** (`forward/resolve.py`):
- D viene agganciata al **primo giorno di borsa ≥ D**. Di sabato quindi vale il
  lunedì, mai il venerdì prima.
- Quando la label esiste, si salvano `label` e `correct = (pred == label)`.

**Il report** (`forward/report.py`) separa i risultati per `mode` e `variant` e
mostra:
- l'hit rate;
- "sempre up" sulle stesse righe;
- il confronto con la logistica.

### 7.1 Come misuriamo: hit rate e classifica (rank IC)

**Il target non cambia.** È sempre il rendimento a 30 giorni di borsa meno quello
di SPY (`excess_ret`). Cambia solo come si misura se il modello ci prende.

| | Hit rate | Rank IC |
|---|---|---|
| Cosa usa del target | solo il segno (`up`/`down`) | il valore (+5%, −1%…) |
| Cosa usa della previsione | solo `up`/`down` | `up`/`down` **e** la fiducia |
| Domanda a cui risponde | "il titolo batterà SPY?" | "quali titoli andranno meglio degli altri?" |

**Perché l'hit rate da solo non basta:**
1. **Dipende da com'è andato il mercato quel mese.** Se 16 titoli su 20 battono
   SPY, chi dice sempre `up` fa 80% senza sapere niente. Per questo "sempre up"
   è così difficile da battere.
2. **Tutti gli errori pesano uguale.** Indovinare un +0,1% vale come indovinare
   un +15%; un `up` con fiducia 0,9 vale come uno con fiducia 0,51.
3. **Non misura quello che serve a chi investe**: scegliere i titoli migliori
   tra quelli disponibili.

**Come si calcola la classifica** (`evaluation/scoring.py`):
1. Ogni previsione diventa un punteggio da 0 a 1 (`p_up`): `up` con fiducia c → c,
   `down` con fiducia c → 1 − c. Più alto = "andrà meglio".
2. A ogni data si ordinano i 20 titoli per punteggio e, a parte, per `excess_ret`
   realizzato.
3. **Rank IC** = correlazione di Spearman tra le due classifiche: +1 identiche,
   0 nessun legame (caso), −1 una il contrario dell'altra. In finanza già 0,05
   di media è considerato utile.
4. Si fa la media sulle date. Accanto: la `t` (media / errore standard; circa 2 o
   più = difficilmente è fortuna), la quota di date con IC positivo e lo
   **spread top–bottom 20%**: rendimento in eccesso medio dei primi 4 titoli
   della classifica meno quello degli ultimi 4.

**Esempio con 4 titoli**

| Titolo | Previsione LLM | Punteggio | Risultato vero |
|---|---|---|---|
| A | up, fiducia 0,8 | 0,8 | +5% |
| B | up, fiducia 0,6 | 0,6 | −1% |
| C | down, fiducia 0,6 | 0,4 | +2% |
| D | down, fiducia 0,9 | 0,1 | −4% |

Classifica dell'LLM: A, B, C, D. Classifica vera: A, C, B, D. Ha scambiato solo
B e C, quindi **rank IC = 0,8**. Eppure l'hit rate è **50%** (sbaglia B e C):
l'hit rate dice "come una moneta", la classifica dice "quasi perfetta".
Questo esempio è anche un test (`tests/test_evaluation.py`).

**Date ravvicinate (`--step 10`).** Con 30 giorni tra una data e l'altra le
finestre non si sovrappongono e le date sono ~7 in un anno. Con `--step 10` sono
~21, ma la finestra di una data condivide 20 giorni con le 2 successive: i loro
risultati si muovono insieme. Per questo la `t` del rank IC usa l'errore
standard di Newey-West (tiene conto delle 2 date vicine), mentre IC 95%
dell'hit rate e McNemar, che contano ogni riga come indipendente, diventano
troppo ottimisti: lo script lo segnala. Le date con `--step 10` includono tutte
quelle con `--step 30`, quindi i risultati a 30 giorni restano ricalcolabili.

`eval_independent.py` stampa entrambe le misure. La logistica ha il suo
punteggio (`logreg_p_up`); "sempre up" non ha classifica (punteggio costante).

### 7.2 Risultati della fase B (2026-12-21)

140 previsioni: 20 ticker × 7 date distanziate di 30 giorni di borsa (nessuna
sovrapposizione), `openai/gpt-oss-20b` su Groq, retrieval `v1-vector`.

| Variante | Hit rate [IC 95%] | vs sempre up (McNemar) | Rank IC (t) | Top−bottom 20% |
|---|---|---|---|---|
| sempre up | 50,7% [42,5, 58,9] | – | – | – |
| logistica | 50,7% | – | +0,04 (0,3) | +0,1% |
| LLM solo news | 47,1% [39,1, 55,4] | p = 0,44 | −0,12 (−2,1) | −4,0% |
| LLM news + metriche | 44,3% [36,3, 52,6] | p = 0,29 | −0,08 (−0,7) | −3,1% |

- Nessuna variante LLM batte "sempre up" sull'hit rate.
- La classifica dell'LLM con sole news è **al contrario**: i titoli che mette in
  cima vanno in media peggio di quelli in fondo (IC negativo in 5 date su 7).
  Ipotesi: le news dei 30 giorni prima sono già nel prezzo e il titolo tende a
  invertire (reversal). Con 7 date è un indizio, non una prova: va verificato
  su date nuove prima di usarlo (girare il segno dopo averlo visto sarebbe
  scegliere la regola guardando il risultato).
- **21 date** (`--step 10`, finestre sovrapposte, `t` di Newey-West): solo news
  48,0%, news + metriche 44,4%, sempre up 50,6%; rank IC −0,08 (t −1,75) e −0,05
  (t −1,1), negativo in 15 date su 21. L'indizio di "classifica al contrario" si
  indebolisce con più date e resta non significativo.
- **Retrieval `v3-hybrid-filings`** (stesse 140 righe): solo news 44,3%, news +
  metriche 41,4%; rank IC −0,15 e −0,10. I filing non cambiano nulla di misurabile.
- **Retrieval `v2-hybrid`** (stesse 140 righe): news più pertinenti (NDCG@5
  0,629 → 0,692 su 30 coppie ticker-data, p = 0,09: un indizio, non una prova;
  etichette di rilevanza assegnate da un'AI, vedi 8) ma previsioni non migliori: solo news
  40,7% (vs v1: p = 0,078), news + metriche 44,3%; rank IC −0,14 e −0,12.
  Migliorare il retrieval non basta a migliorare la previsione.
- **Reranking con cross-encoder, provato e scartato:** NDCG@5 0,428, sotto
  `v2-hybrid` (0,692) e sotto il baseline (0,629). Porta in alto più recap di
  prezzo (18% contro 7% di `v2-hybrid`) e meno fonti diverse (1,2 contro 1,9 su 5 news).

---

## 8. Limiti noti

- **Le metriche relative a SPY sono state aggiunte il 2026-12-15:** le previsioni
  `news_metrics` precedenti, se ce ne sono, hanno visto solo le 4 metriche assolute.
- **La logistica è quasi "sempre up":** sui dati 2023–2026 prevede `up` nel 99%
  dei casi (probabilità tra 0,45 e 0,58): le metriche di prezzo hanno pochissimo segnale per questo target.
- **Previsioni non indipendenti:** finestre di 30 giorni che partono a un giorno
  di distanza si sovrappongono quasi del tutto. Molte previsioni consecutive
  valgono circa come una scommessa sola per ticker.
- **News ripetitive:** giorni vicini vedono quasi le stesse news, quasi tutte di
  Yahoo Finance (82% con `v1-vector`). `v2-hybrid` le rende più varie ma non
  migliora la previsione (7.2).
- **Etichette di rilevanza assegnate da un'AI:** le 420 etichette usate per
  l'NDCG non sono umane e non sono ancora state ricontrollate a mano. Le 90 delle
  news trovate solo dal rerank sono state aggiunte dopo, leggendo solo i titoli e
  sapendo da quale strategia venivano.
- **Confidenza non calibrata:** le previsioni più "sicure" non sono più precise.
- **Poche date per la classifica:** il rank IC medio si basa su 7 date; per
  conclusioni solide servono più date o più titoli.
- **Fonti non verificate:** Pydantic controlla che ci sia una fonte, non che sia
  tra le news recuperate.
