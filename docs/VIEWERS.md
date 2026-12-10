# Viewers and Destinations

vibetrack always writes experiment data to SQLite and local media files. Viewers
and destinations are additional outputs for displaying or forwarding events.

## Launch the dashboard

```bash
vibetrack
# -> Web UI on http://0.0.0.0:6116
# -> MCP is also mounted when installed with vibetrack[all] on Python 3.10+
```

```bash
vibetrack my_project/
vibetrack --viewer console
vibetrack --viewer gradio
vibetrack --viewer mcp
```

### Exposing the dashboard

Without `--token` the dashboard has no auth, so keep it on `127.0.0.1` or pass a
token whenever it listens on a network address:

```bash
vibetrack --host 0.0.0.0 --token mysecret
# -> vibetrack web UI: http://192.168.1.10:6116/?token=mysecret
```

Open the printed URL once: the token is swapped for an HttpOnly cookie and
dropped from the address bar. Scripts and MCP clients send
`Authorization: Bearer mysecret` instead.

On a loopback bind, requests whose `Host` isn't `localhost`/`127.0.0.1`/`[::1]`
are refused, which blocks DNS-rebinding attacks. Behind a reverse proxy that
forwards its own hostname, allow it explicitly:

```bash
vibetrack --allow-host vt.example.com      # or VIBETRACK_ALLOWED_HOSTS=vt.example.com
```

Notification credentials (`telegram`, `slack` in `config.json`) are never
returned or changed by the web API; edit the file directly. Gradio's public
share link is off by default; `vibetrack gradio --share` opts in.

### Reading the dashboard

- **Scalar groups.** Tags are grouped by the part before the first `/`
  (`eval/fid` and `eval/lpips` go under `eval`). Click a group header to
  collapse or expand it; the state is kept per project in the browser.
  Collapsed groups build no charts. Tags without a `/` come first, ungrouped.
- **Constants.** A scalar that never changes (a fixed learning rate, a value
  logged once) is a compact row at the top of its group instead of a flat
  chart. When the selected runs differ, the row shows each run's value with
  its colour dot.
- **Steps: From start / Absolute.** Images and Video share one setting. In
  *From start* (default) each run's slider position counts from that run's
  first frame of the tag, so a run resumed at step 40000 and a fresh run both
  show a frame at +0. Labels give both numbers (`step 40500 · +500`). A run
  that has no frame at the current position holds its previous frame
  (marked *held*); once it has run out of frames it shows
  `no frame · ended at +N`. *Absolute* matches steps exactly, as before. The
  toggle only appears when the runs start at different steps.
- **Video.** One slider per tag drives every run's clip; *Compare row* opens
  the clips at the current position side by side.
- **HParams.** The table has a *Started* column and is sorted newest first;
  click *Started* or the result column header to change the sort. The arrow
  next to the result (*Best eval/fid ↓*) says which way is better: ↓ lower,
  ↑ higher. Click it to flip; the choice is remembered per tag. Losses,
  errors and distance metrics (FID, KID, LPIPS, MSE…) start at ↓.
- **Settings → Project Info.** When every run logs into its own folder (the
  central-DB layout), Project Info shows the common parent once plus a
  collapsible list of each run's folder, each with its own move field.

## Event Dispatch

Each `add_*` and `log()` call returns an event handle, so you can forward a
single event with `.to(name, **creds)`. Use `writer.to(name, every=...)` to
attach a persistent destination for future events. Dispatch is best-effort:
adapter failures are caught and never interrupt the training loop.

```python
from vibetrack import SummaryWriter

writer = SummaryWriter("runs/exp1", project_folder="my_project")

writer = (
    writer
    .to("console")                          # every event -> stdout
    .to("telegram", every=100)              # every 100 events
    .to("slack", every="15m")               # time-based digest
)

for step in range(1000):
    writer.add_scalar("loss", 1.0 / (step + 1), step)

# One-shot dispatch for just this event.
writer.add_image("samples", "out.png", step=999).to("telegram")

writer.close()
```

`every=` accepts `None` for every event, an `int` for every N events, or a
duration string such as `"5s"`, `"15m"`, `"1h"`, or `"2d"`.

Module-level equivalent:

```python
import vibetrack

vibetrack.init(project="cifar10", name="resnet18", to=["console", "telegram"])
```

For destinations that need arguments:

```python
vibetrack.init(
    project="cifar10",
    name="resnet18",
    to=[
        {
            "name": "remote",
            "url": "http://server:8080",
            "token": "devtoken",
            "every": "10m",
        }
    ],
)
```

## Built-In Viewers

Viewers are auto-discovered from `vibetrack/viewers/`. Any `.py` file except
`__init__.py`, `base.py`, and `event.py` becomes available via `--viewer=name`
when it exposes a `BaseOutput` subclass. Filename mapping strips a trailing
`_ui` suffix.

| Name | Purpose | Notes |
| --- | --- | --- |
| `web` | Browser dashboard | Default viewer; included in base install |
| `console` | Terminal summaries | No extra dependencies |
| `gradio` | Gradio dashboard | Optional Gradio dependency |
| `telegram` | Telegram notifications | Scalars, text, media, summaries |
| `slack` | Slack notifications | Webhook text or bot-token media uploads |
| `jupyter` | Notebook display | Available when the Jupyter viewer module is installed |
| `mcp` | LLM/agent integration | See [MCP.md](MCP.md) |
| `remote` | Forward events to another vibetrack server | Best-effort HTTP dispatch |
| custom | User-defined viewer | Add a viewer module and call `.to("name")` |

The built-in web dashboard and SQLite store are always active; `.to(...)` adds
additional destinations.

## Telegram and Slack Credentials

Telegram needs:

- `VIBETRACK_TELEGRAM_TOKEN` and `VIBETRACK_TELEGRAM_CHAT_ID`
- or explicit `token=` and `chat_id=`

Slack needs either:

- `SLACK_WEBHOOK_URL` or explicit `webhook=` for text-only webhook posts
- or `SLACK_BOT_TOKEN` and `SLACK_CHANNEL` for media uploads

Credential precedence is:

```text
explicit kwargs > environment variables > config credentials
```

Config-backed credentials are available, but they are not read by default
because `~/.vibetrack/config.json` is plain JSON. Opt in explicitly:

```python
writer.to("telegram", use_config_credentials=True)
writer.to("slack", use_config_credentials=True)
```

```json
{
  "telegram": {"token": "BOT_TOKEN", "chat_id": "CHAT_ID"},
  "slack": {
    "webhook": "https://hooks.slack.com/services/...",
    "bot_token": "xoxb-...",
    "channel": "C0123ABCD"
  }
}
```

## Remote Event Forwarding

Run `vibetrack --listen HOST:PORT` on a peer machine to expose `/log`,
`/media`, and `/hparams` ingest endpoints. Then point a training run at it with
`writer.to("remote", url=..., token=...)`.

```bash
# Server side
vibetrack --listen 0.0.0.0:8080 --token devtoken --project-folder /srv/runs
```

```python
# Client side
import vibetrack

writer = vibetrack.init(project="cifar10", name="resnet18")
writer.to(
    "remote",
    url="http://server:8080",
    token="devtoken",
    every="10m",
)

vibetrack.log({"loss": 0.5})
```

All event kinds round-trip: scalars, texts, histograms, images, audio, video,
artifacts, and hparams. Local SQLite stays the source of truth; if the remote
server is unreachable, the adapter logs one warning and keeps training going.

## Direct HTTP Ingest

The built-in web server also accepts metrics from remote machines:

```bash
vibetrack my_project/ --token mysecret
# -> Ingest at http://host:6116/{project}/listen/log
```

```python
import requests

requests.post(
    "http://server:6116/my_project/listen/log",
    json={
        "experiment": "remote_run",
        "step": 42,
        "scalars": {"loss": 0.3, "acc": 0.91},
        "texts": {"note": "checkpoint saved"},
    },
    headers={"Authorization": "Bearer mysecret"},
)
```

Upload media:

```python
requests.post(
    "http://server:6116/my_project/listen/media",
    data={
        "experiment": "remote_run",
        "tag": "sample",
        "step": "0",
        "type": "image",
    },
    files={"file": open("output.png", "rb")},
    headers={"Authorization": "Bearer mysecret"},
)
```
