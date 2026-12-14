# systemd timer: forward-test giornaliero

Sostituisce il cron di `docs/forward_cron.md`. Con `Persistent=true`, se il PC
era spento alle 18:30 il job parte alla prima accensione successiva.
I duplicati sono evitati da `forward_log.py` (skip per ticker + forecast_date).

## Installazione

```bash
mkdir -p ~/.config/systemd/user
ln -sf "$PWD/deploy/systemd/forward-daily.service" ~/.config/systemd/user/
ln -sf "$PWD/deploy/systemd/forward-daily.timer"   ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now forward-daily.timer
crontab -e   # rimuovere la vecchia riga di forward_daily
```

Opzionale, per farlo girare anche senza login: `sudo loginctl enable-linger $USER`.

## Verifica

```bash
systemctl --user list-timers
systemctl --user start forward-daily.service
systemctl --user status forward-daily.service
```

## Note

- Il giro recuperato usa la data del giorno in cui parte (`date.today()`), non quella del giro saltato.
