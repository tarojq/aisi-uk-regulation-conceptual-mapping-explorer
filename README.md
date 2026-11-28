# UK AI Safety Crosswalk Dashboard

Interactive dashboard for the MSc dissertation *The UK AI Safety Ecosystem's Evidence Dilemma*: browse the mapping from AISI evaluation recommendations to UK regulator obligations through shared evidence artefacts.

The hosted version is protected by a passphrase given in the dissertation. The datasets are published separately at https://github.com/tarojq/aisi-research-uk-regulation-datasets.

## Run locally

```
pip install -r requirements.txt
python -m pipeline.dashboard      # then open http://127.0.0.1:8050
```

## Hosting

Deployed on Render from `render.yaml`: `app.py` wraps the dashboard in HTTP basic auth (user `examiner`, passphrase from the `DASH_PASSPHRASE` environment variable).
