# Guide de versioning — pipeline DVF Nièvre

## Ce qui est versionné, et où
- Code : `pipeline_maj.py` sous Git → tag MLflow `version_code` (commit)
- Données : CSV de `data/` sous Git → tags MLflow `empreinte_reference` / `empreinte_nouveau` (SHA-256)
- Paramètres : arguments de `pipeline_maj.py` → paramètres du run MLflow
- Modèles : registry MLflow `dvf_prix_nievre`, alias `champion` / `challenger`, tag `run_pipeline`
- Environnement : `requirements-ci.txt` + Python 3.12

## Retrouver ce qui a produit le champion actuel
1. `client.get_model_version_by_alias("dvf_prix_nievre", "champion")` → version
2. Tag `run_pipeline` → `client.get_run(run_id)`
3. Dans le run : `version_code` (commit), empreintes (données), paramètres, `mae`

## Rejouer le pipeline à l'identique
1. `git clone` le dépôt puis `git checkout <version_code>`
2. `pip install -r requirements-ci.txt` (Python 3.12)
3. `python pipeline_maj.py` avec les paramètres du run
4. Vérifier que la MAE est identique (graine 42)

## Règles de l'équipe
- Nommage des versions (tags Git) : `vMAJEUR.MINEUR.CORRECTIF`, tag annoté sur chaque commit qui produit un champion
- Qui peut promouvoir un modèle, et comment : seulement le pipeline lancé par la CI (pas de drift, gain ≥ 2 %). Un retour arrière est une décision humaine. Jamais un modèle produit depuis un notebook.
- Ce qui ne va jamais dans Git : `mlflow.db`, `mlruns/`, `sorties_kfp/`, secrets (`.env`, `*.key`), caches
