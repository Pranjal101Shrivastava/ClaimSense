# 07 Deployment and serving

* **Packaging.** `Dockerfile` builds a CPU-only image (python 3.11-slim, CPU torch, `requirements-app.txt`),
  bakes in the MiniLM encoder, runs as a non-root user on port 7860 with a health check.
* **Serving.** Streamlit app (`app/streamlit_app.py`) on Streamlit Community Cloud (free; it builds from `app/requirements.txt` and redeploys automatically whenever `main` changes, so a commit of promoted models by the `train` workflow is the release). The same app is packaged as a Docker image (`Dockerfile`) for any container host; Hugging Face Docker Spaces were the original target but now need a paid plan, so `deploy.yml` only uploads there if the repository variable `HF_SPACE_PRO` is `true`.
  The Gemini key is optional and entered per browser session; without it agents fall back to rules.
* **Delivery.** `deploy.yml` uploads the serving files to the Space after a successful `train.yml` run (or
  manually). It needs the `HF_TOKEN` and `HF_SPACE` repository secrets and skips cleanly without them.
* **Gate.** `registry.py` registers a model and moves the MLflow `champion` alias only if it clears the floors in
  `params.gate` and is not worse than the current champion; `gate.json` records the decision.
* **Rollback.** Re-point the `champion` alias to the previous version (or `git revert` the CT commit) and re-run
  `deploy.yml`.
* **Local run.** `docker build -t claimsense . && docker run -p 7860:7860 claimsense`.
