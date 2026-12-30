# Commands


The desktop icon runs `nomad-turbo toggle`. It opens or raises the window. It does not stop indexing. With **Stay on** on, opening the window starts a session and keeps it watching, even when the queue is empty. If the embed queue is still paused, a progress window counts the file records being put back, and the indexing window opens when that finishes. A second click raises the progress window.

- `nomad-turbo plan` prints the call size for the computer it is running on. It does not pause NOMAD or start containers.
- `nomad-turbo status` prints whether indexing is running, or only the window is open.
- `nomad-turbo stop` ends the embed that is already running and keeps the last article that was fully saved.
- `nomad-turbo recover` puts the ingest policy back and resumes NOMAD embedding after a crash that left the queue paused. A progress window counts the file records while that happens. A repair delete that may still be running leaves embedding paused.
- `nomad-turbo remote-search status` shows whether library search runs beside a remote AI server. `nomad-turbo remote-search on` and `nomad-turbo remote-search off` do the same as the switch on Models and restart NOMAD.
