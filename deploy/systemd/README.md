# Il job giornaliero

Un timer systemd lancia `scripts/forward_daily.py` dal lunedì al venerdì alle 18:30,
per AAPL, MSFT e PG. Con `Persistent=true`, se il PC era spento a quell'ora il job
parte alla prima accensione successiva.

## Cosa fa

1. **News:** scarica da Finnhub, ricrea `news.parquet`, riaggiunge le news GDELT già in archivio e ricostruisce l'indice.
2. **Prezzi:** scarica da Yahoo, ricrea `prices.parquet` e calcola le label.
3. **Previsioni vecchie:** assegna l'esito a quelle arrivate a 30 giorni di borsa.
4. **Previsioni nuove:** ne registra due per ticker (`news` e `news_metrics`). Quelle già fatte per quella data si saltano.
5. **Report:** stampa i risultati fino a oggi.

Il primo passo che fallisce ferma il job. Solo le previsioni proseguono con gli altri ticker: se ne manca
qualcuna, il job finisce con `ERROR: forecasts missing for …`. Rilanciarlo è sicuro: non crea duplicati.

GDELT non viene più scaricato: forniva circa l'1% delle notizie recuperate e il suo limite di richieste
(HTTP 429) costava fino a 15 minuti a lancio. Per aggiornarlo a mano c'è `scripts/pipeline/download_gdelt.py`.

## Installazione

Servono il venv in `.venv`, un file `.env` con `GROQ_API_KEY` e `FINNHUB_API_KEY` e la cartella `logs/`.
I percorsi in `forward-daily.service` sono assoluti: se il repo è in un'altra cartella, vanno cambiati.

Dalla cartella del repo:

```bash
mkdir -p logs ~/.config/systemd/user
ln -sf "$PWD/deploy/systemd/forward-daily.service" ~/.config/systemd/user/
ln -sf "$PWD/deploy/systemd/forward-daily.timer"   ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now forward-daily.timer
```

Opzionale, per farlo girare anche senza login: `sudo loginctl enable-linger $USER`.

## Verifica

```bash
systemctl --user list-timers                    # prossimo lancio
systemctl --user status forward-daily.service   # esito dell'ultimo
tail -50 logs/forward_daily.out                 # finito bene: ultima riga "forward_daily done."
systemctl --user start forward-daily.service    # lancio a mano
```

| File | Contenuto |
|---|---|
| `logs/forward_daily.out` | tutto quello che il job stampa, errori compresi |
| `logs/<nome dello script>.log` | dettagli di un singolo passo, per esempio `logs/forward_log.log` |
| `data/processed/forward_forecasts.parquet` | registro delle previsioni |
| `data/processed/backups/` | una copia del registro per ogni giorno in cui viene scritto, le ultime 30 |

## Opzioni di `forward_daily.py`

| Opzione | Effetto |
|---|---|
| `--tickers AAPL,MSFT` | fa previsioni solo per quei ticker (senza: tutto l'universo) |
| `--skip-news`, `--skip-prices`, `--skip-resolve`, `--skip-log`, `--skip-report` | salta un passo |
| `--date YYYY-MM-DD` | cambia la data di previsione |
| `--k`, `--sleep` | numero di news per previsione e pausa in secondi tra le chiamate all'LLM |

## Se qualcosa va storto

- **Previsioni mancanti:** rilancia il job lo stesso giorno con `--skip-news --skip-prices --skip-resolve`: fa solo quelle che mancano.
- **Quota Groq finita:** le previsioni già fatte vengono salvate e i ticker successivi saltati. Si recuperano come sopra.
- **Registro rovinato:** copia l'ultimo file buono da `data/processed/backups/` sopra `forward_forecasts.parquet`.
- **Giorni persi:** il lancio recuperato usa la data in cui parte, non quella saltata. I giorni mancanti si
  recuperano con `scripts/forward/backfill_forward.py` e restano separati dalle previsioni dal vivo.
- **PC spento per settimane:** il download riparte dall'ultima news in archivio e segnala i giorni rimasti senza notizie.
