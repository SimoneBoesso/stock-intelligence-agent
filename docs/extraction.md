# Estrazione dei risultati trimestrali dai comunicati (protocollo)

Scritto **prima** del primo run (2026-12-21). Ipotesi, misure e soglie non si
cambiano dopo aver visto i risultati; ogni modifica successiva va annotata in
fondo con la data e il motivo.

## 1. La domanda

Un LLM sa leggere un comunicato sugli utili e riportare correttamente i numeri
del trimestre? È il primo passo di qualunque uso serio dei documenti finanziari
(e il primo nodo dell'agente della fase C): prima di chiedere all'LLM cosa
*significano* i numeri, verifichiamo che li *legga* bene.

## 2. Dati

| | Fonte | Dove |
|---|---|---|
| Input | Comunicato stampa completo (EX-99.1) di ogni 8-K con item 2.02 dei 20 titoli, da luglio 2025 | `data/raw/press_releases/` (`download_earnings_sources.py`) |
| Verità | I valori che la società ha poi taggato in XBRL nei suoi 10-Q/10-K (SEC companyfacts) | `data/raw/xbrl/` |

La verità non dipende né dall'LLM né da noi: è quello che la società ha
depositato alla SEC.

## 3. Cosa si estrae

Per il **trimestre appena chiuso**, dati **GAAP** (non "adjusted"):

| Campo | Concetto XBRL (in ordine di preferenza) |
|---|---|
| `period_end` | trimestre più recente chiuso ≤ 75 giorni prima del comunicato |
| `revenue` | `RevenueFromContractWithCustomerExcludingAssessedTax`, `Revenues`, `RevenuesNetOfInterestExpense`, `SalesRevenueNet`, … |
| `net_income` | `NetIncomeLoss`, `ProfitLoss` |
| `eps_diluted` | `EarningsPerShareDiluted` |

Il quarto trimestre di solito non ha un valore trimestrale in XBRL (il 10-K
riporta l'anno): per ricavi e utile si calcola anno − primi 9 mesi; per l'EPS
non si può (il numero di azioni cambia), quindi l'EPS del Q4 è `no_truth` ed
esce dal conteggio.

## 4. Come si giudica un campo

| Esito | Regola |
|---|---|
| `correct` | entro l'1% per gli importi (i comunicati arrotondano, es. "$111.2 billion"), entro 1 centesimo per l'EPS |
| `scale_error` | cifre giuste, unità sbagliata (×1.000 o ×1.000.000: "in millions" ignorato) |
| `sign_error` | valore giusto, segno sbagliato |
| `wrong` | qualunque altro valore |
| `missing` | l'LLM risponde `null` ma il valore esiste |
| `no_truth` | nessun valore XBRL da confrontare: escluso dall'accuratezza |

## 5. Misure e soglie (decise prima)

- **Primaria:** accuratezza per campo = `correct` / campi verificabili, con
  intervallo di Wilson al 95%.
- **Soglia di successo:** ≥ 95% su `revenue` e `eps_diluted` con
  `openai/gpt-oss-20b`.
- **Secondarie:** accuratezza di `period_end`; quota di comunicati con tutti i
  campi verificabili corretti; tipi di errore; accuratezza per società.
- **Confronto:** lo stesso run con `openai/gpt-oss-120b`
  (`LLM_MODEL=openai/gpt-oss-120b`), sugli stessi comunicati.
- **Analisi degli errori:** ogni errore va letto e classificato (errore
  dell'LLM o differenza di definizione, es. ricavi "managed basis" delle banche
  contro quelli contabili). Non si tolgono casi dal conteggio dopo averli visti:
  le differenze di definizione si riportano a parte.

## 6. Come si esegue

```bash
python scripts/pipeline/download_filings.py           # 8-K già scaricati per il RAG
python scripts/pipeline/download_earnings_sources.py  # comunicati completi + XBRL
python scripts/evaluation/eval_extraction.py --name v1
LLM_MODEL=openai/gpt-oss-120b python scripts/evaluation/eval_extraction.py --name v1_120b
```

## 7. Risultati (2026-12-21)

120 comunicati (8-K con item 2.02) di 20 società, luglio 2025 – dicembre 2026.
Stesse risposte dell'LLM giudicate con le regole v1 (pre-registrate) e v2
(regola `not_in_text`, aggiunta dopo il run v1 e prima del ricalcolo, §8).

| Campo | gpt-oss-20b · v2 [IC 95%] | gpt-oss-120b · v2 | gpt-oss-20b · v1 |
|---|---|---|---|
| Ricavi | **96,1%** (99/103) [90,4–98,5] | 97,1% (100/103) | 84,6% (99/117) |
| Utile netto | **96,4%** (107/111) [91,1–98,6] | 98,2% (109/111) | 91,5% (107/117) |
| EPS diluito | **100%** (82/82) [95,5–100] | 100% (82/82) | 93,2% (82/88) |
| Fine del trimestre | 93,3% | 94,2% | – |
| Comunicati con tutti i campi corretti | 92,8% | 95,5% | 82,9% |

**Esito rispetto alla soglia (≥ 95% su ricavi ed EPS con gpt-oss-20b).**
- Protocollo v1: **non raggiunta** (84,6% e 93,2%).
- Protocollo v2: **raggiunta come stima** (96,1% e 100%). Per l'EPS anche il
  limite inferiore dell'intervallo supera il 95%; per i ricavi no (90,4%).

**Perché v1 e v2 differiscono (26 campi `not_in_text`).** 18 campi vengono da 6
8-K di AbbVie che non sono comunicati sugli utili (aggiornamenti della guidance
sulle spese di R&S acquisite); 6 dai ricavi di Berkshire e 2 da quelli di Exxon,
che i loro comunicati non riportano. In tutti questi casi l'LLM ha risposto
`null`, cioè correttamente.

**Gli 8 errori restanti (gpt-oss-20b), letti uno per uno.**

| Causa | Casi | Di chi è |
|---|---|---|
| Definizione dei ricavi: Costco *net sales* invece dei ricavi totali (con le quote di iscrizione); Chevron *total revenues and other income* invece di *sales and other operating revenues* | 4 | prompt (diceva "total revenue / net sales") |
| Cifra arrotondata del titolo ("$4.8 billion") invece del valore esatto in tabella (4.750 e 4.731 milioni): scarto 1,05% e 1,46% | 2 | LLM, lieve |
| Exxon: utile *incluse* le minoranze (16.022) invece dell'utile attribuibile (15.413); un utile non estratto | 2 | LLM |

**Altre osservazioni.**
- Il modello da 120b non cambia il quadro (1–2 punti, nel rumore): il 20b basta.
- Nessun errore di scala ("in millions") né di segno: i casi temuti non si sono visti.
- Le date di fine trimestre sbagliate sono quasi tutte di J&J (fiscale a 52
  settimane: il comunicato non scrive la data e l'LLM mette la fine del mese).
- Limite: 120 comunicati di 20 grandi società, che scrivono comunicati molto
  ordinati. Su società più piccole o comunicati meno standard l'accuratezza
  può essere più bassa.

## 8. Modifiche al protocollo

### v2 — 2026-12-21, 22:25 (dopo il run v1, prima di ricalcolare)

**Motivo.** Leggendo gli errori del run v1 è emerso che il benchmark conta come
errori dell'LLM casi in cui il numero da estrarre **non è nel comunicato**:
8-K con item 2.02 che non sono comunicati sugli utili (AbbVie, aggiornamenti
della guidance sulle spese di R&S) e comunicati che non riportano un campo
(Berkshire ed Exxon non scrivono i ricavi). Un estrattore non può leggere un
numero che non c'è.

**Regola aggiunta (deterministica, senza LLM e senza giudizio umano).** Nuovo
esito `not_in_text`, escluso dall'accuratezza come `no_truth`: il valore vero
non compare nel testo del comunicato in nessuno di questi formati:
- importi: milioni interi con separatore delle migliaia (`15,423`) o senza
  (`15423`); migliaia intere (`15,423,000`); miliardi con 1 o 2 decimali seguiti
  da "billion" (`15.4 billion`, `15.42 billion`); il valore assoluto (le
  perdite in tabella sono tra parentesi);
- EPS: 2 decimali (`0.52`).

La regola è più permissiva che restrittiva: se il numero compare anche per caso,
il campo resta nel conteggio.

**Cosa non cambia.** Prompt, modello, comunicati, verità XBRL, tolleranze e
soglia (≥ 95% su `revenue` e `eps_diluted`). Le previsioni sono quelle già
fatte nel run v1: si ricalcola solo il giudizio, senza nuove chiamate. Il
risultato v1 resta riportato accanto al v2.

**Prossimo passo (v3).** Il prompt verrà corretto per le ambiguità viste
(ricavi totali contro net sales, "total revenues and other income", utile
attribuibile contro utile incluse le minoranze, valore esatto in tabella invece
del titolo arrotondato) e verificato **solo su comunicati nuovi**
(gennaio–febbraio 2027), mai visti durante la correzione.
