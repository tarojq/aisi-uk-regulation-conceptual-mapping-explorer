# AISI Research To UK Regulatory Obligation Conceptual Mapping Exploration Dashboard

Interactive dashboard for the MSc dissertation *The UK AI Safety Ecosystem's Evidence Dilemma* authored by Taro Qureshi. This software prototype enables a user to browse the mapping from AISI evaluation recommendations to UK regulator obligations through shared evidence artefacts.

The hosted version is protected by a passphrase given in the dissertation. The datasets are published separately at https://github.com/tarojq/aisi-research-uk-regulation-datasets.

## Hosting

Deployed on Render from `render.yaml`: `app.py` wraps the dashboard in HTTP basic auth (user `user`, passphrase from the `DASH_PASSPHRASE` environment variable).
