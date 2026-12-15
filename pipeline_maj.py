"""Pipeline DVF de mise à jour — module 3, J3 : Kubeflow Pipelines + MLflow."""
import os

from kfp import compiler, dsl, local
from kfp.dsl import Dataset, Input, Metrics, Model, Output

PAQUETS = ["pandas", "scikit-learn", "joblib"]
PAQUETS_SUIVI = PAQUETS + ["mlflow"]

@dsl.component(base_image="python:3.12", packages_to_install=PAQUETS_SUIVI)
def ouvrir_suivi(mlflow_uri: str, chemin_reference: str, chemin_nouveau: str, version_code: str,
                 seuil_psi: float, marge_min: float, nom_job: str) -> str:
    """Ouvre le run MLflow du pipeline : paramètres, empreintes des données, lien vers le run Kubeflow."""
    import hashlib
    import urllib.request

    import mlflow

    def empreinte(chemin):
        """Empreinte SHA-256 du fichier (16 premiers caractères) : change dès qu'un octet change."""
        if chemin.startswith("http"):
            contenu = urllib.request.urlopen(chemin).read()
        else:
            with open(chemin, "rb") as f:
                contenu = f.read()
        return hashlib.sha256(contenu).hexdigest()[:16]

    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("dvf_pipeline_m3")
    with mlflow.start_run(run_name=nom_job) as run:
        mlflow.log_params({"seuil_psi": seuil_psi, "marge_min": marge_min,
                           "reference": chemin_reference.split("/")[-1],
                           "nouveau": chemin_nouveau.split("/")[-1]})
        mlflow.set_tags({"kfp.job": nom_job, "version_code": version_code,
                         "empreinte_reference": empreinte(chemin_reference),
                         "empreinte_nouveau": empreinte(chemin_nouveau),
                         "decision": "en cours"})
        return run.info.run_id

@dsl.component(base_image="python:3.12", packages_to_install=PAQUETS)
def ingerer(chemin_brut: str, donnees_propres: Output[Dataset]):
    """Lit un fichier DVF brut, le nettoie et écrit un CSV propre."""
    import pandas as pd

    df = pd.read_csv(chemin_brut, dtype=str).drop_duplicates()
    df = df[(df["Nature mutation"] == "Vente") & (df["Type local"].isin(["Maison", "Appartement"]))].copy()
    df["prix"] = pd.to_numeric(df["Valeur fonciere"].str.replace(",", ".", regex=False), errors="coerce")
    for col in ["Surface reelle bati", "Nombre pieces principales", "Surface terrain"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Surface terrain"] = df["Surface terrain"].fillna(0)
    df = df.dropna(subset=["prix", "Surface reelle bati", "Nombre pieces principales"])
    df = df[df["Surface reelle bati"] > 0]
    df["prix_m2"] = df["prix"] / df["Surface reelle bati"]
    df = df[(df["prix_m2"] >= 200) & (df["prix_m2"] <= 5000)]
    colonnes = ["Commune", "Code postal", "Type local", "Surface reelle bati",
                "Nombre pieces principales", "Surface terrain", "prix", "prix_m2"]
    df[colonnes].to_csv(donnees_propres.path, index=False)
    donnees_propres.metadata["nb_lignes"] = len(df)

@dsl.component(base_image="python:3.12", packages_to_install=PAQUETS_SUIVI)
def valider(donnees_propres: Input[Dataset], rapport: Output[Metrics], mlflow_uri: str, run_id: str,
            min_lignes: int = 500) -> int:
    """Contrôle le nouveau lot. Trace le résultat dans MLflow, puis bloque si les données sont inutilisables."""
    import mlflow
    import pandas as pd

    df = pd.read_csv(donnees_propres.path)
    attendues = ["Type local", "Surface reelle bati", "Nombre pieces principales", "Surface terrain", "prix"]
    erreurs = [f"colonne absente : {c}" for c in attendues if c not in df.columns]
    if len(df) < min_lignes:
        erreurs.append(f"seulement {len(df)} lignes (minimum {min_lignes})")

    mlflow.set_tracking_uri(mlflow_uri)
    with mlflow.start_run(run_id=run_id):
        if erreurs:
            mlflow.set_tags({"decision": "données refusées", "erreurs_validation": " ; ".join(erreurs)})
            raise ValueError("Validation échouée : " + " ; ".join(erreurs))
        mesures = {"nb_lignes": len(df), "prix_median": float(df["prix"].median()),
                   "part_maisons": float((df["Type local"] == "Maison").mean())}
        mlflow.log_metrics({"nouveau_" + nom: valeur for nom, valeur in mesures.items()})

    for nom, valeur in mesures.items():
        rapport.log_metric(nom, valeur)
    return len(df)

@dsl.component(base_image="python:3.12", packages_to_install=PAQUETS_SUIVI)
def detecter_drift(reference: Input[Dataset], nouveau: Input[Dataset], rapport: Output[Metrics],
                   mlflow_uri: str, run_id: str) -> float:
    """Compare les distributions des deux lots (PSI et test de Kolmogorov-Smirnov). Renvoie le plus grand PSI."""
    import mlflow
    import numpy as np
    import pandas as pd
    from scipy.stats import ks_2samp

    def psi(attendu, observe, nb_classes=10):
        """Population Stability Index : 0 si les deux distributions sont identiques."""
        bornes = np.unique(np.quantile(attendu, np.linspace(0, 1, nb_classes + 1)))
        bornes[0], bornes[-1] = -np.inf, np.inf
        p = np.histogram(attendu, bornes)[0] / len(attendu)
        q = np.histogram(observe, bornes)[0] / len(observe)
        p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
        return float(np.sum((q - p) * np.log(q / p)))

    ref = pd.read_csv(reference.path)
    nouv = pd.read_csv(nouveau.path)
    mesures = {}
    for col in ["Surface reelle bati", "Nombre pieces principales", "Surface terrain", "prix", "prix_m2"]:
        cle = col.lower().replace(" ", "_")
        mesures["psi_" + cle] = psi(ref[col].to_numpy(), nouv[col].to_numpy())
        mesures["ks_pvalue_" + cle] = float(ks_2samp(ref[col], nouv[col]).pvalue)
    psi_max = max(v for k, v in mesures.items() if k.startswith("psi_"))
    mesures["psi_max"] = psi_max

    for nom, valeur in mesures.items():
        rapport.log_metric(nom, valeur)
    mlflow.set_tracking_uri(mlflow_uri)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({"drift_" + nom: valeur for nom, valeur in mesures.items()})
    return psi_max

@dsl.component(base_image="python:3.12", packages_to_install=PAQUETS)
def preparer(reference: Input[Dataset], nouveau: Input[Dataset], train: Output[Dataset], test: Output[Dataset],
             part_test: float = 0.3, graine: int = 42):
    """Train = tout le lot de référence + 70 % du nouveau lot. Test = les 30 % restants du nouveau lot."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    ref = pd.read_csv(reference.path)
    nouv = pd.read_csv(nouveau.path)
    for df in (ref, nouv):
        df["est_maison"] = (df["Type local"] == "Maison").astype(int)
    nouv_train, nouv_test = train_test_split(nouv, test_size=part_test, random_state=graine)
    df_train = pd.concat([ref, nouv_train], ignore_index=True)
    df_train.to_csv(train.path, index=False)
    nouv_test.to_csv(test.path, index=False)
    train.metadata["nb_lignes"] = len(df_train)
    test.metadata["nb_lignes"] = len(nouv_test)

@dsl.component(base_image="python:3.12", packages_to_install=PAQUETS_SUIVI)
def entrainer(train: Input[Dataset], modele: Output[Model], mlflow_uri: str, run_id: str,
              type_modele: str = "foret", max_depth: int = 10, n_estimators: int = 200, graine: int = 42):
    """Entraîne un arbre ou une forêt, sauvegarde le modèle et trace ses paramètres dans MLflow."""
    import joblib
    import mlflow
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.tree import DecisionTreeRegressor

    if type_modele not in ("arbre", "foret"):
        raise ValueError(f"type_modele inconnu : {type_modele!r} (attendu : 'arbre' ou 'foret')")
    features = ["Surface reelle bati", "Nombre pieces principales", "Surface terrain", "est_maison"]
    df = pd.read_csv(train.path)
    if type_modele == "arbre":
        m = DecisionTreeRegressor(max_depth=max_depth, random_state=graine)
    else:
        m = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=graine, n_jobs=-1)
    m.fit(df[features], df["prix"])
    joblib.dump(m, modele.path)
    modele.metadata["type_modele"] = type_modele
    modele.metadata["max_depth"] = max_depth

    mlflow.set_tracking_uri(mlflow_uri)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_params({"type_modele": type_modele, "max_depth": max_depth, "n_estimators": n_estimators,
                           "graine": graine, "nb_lignes_train": len(df)})

@dsl.component(base_image="python:3.12", packages_to_install=PAQUETS_SUIVI)
def comparer(modele: Input[Model], test: Input[Dataset], train: Input[Dataset], metriques: Output[Metrics],
             mlflow_uri: str, run_id: str, nom_modele: str = "dvf_prix_nievre") -> float:
    """Évalue le challenger et le champion sur le même jeu de test. Renvoie le gain relatif du challenger."""
    import joblib
    import mlflow
    import numpy as np
    import pandas as pd
    from sklearn.metrics import mean_absolute_error, r2_score

    features = ["Surface reelle bati", "Nombre pieces principales", "Surface terrain", "est_maison"]
    df_test = pd.read_csv(test.path)
    challenger = joblib.load(modele.path)
    pred = challenger.predict(df_test[features])
    mediane_train = pd.read_csv(train.path)["prix"].median()
    mesures = {"mae": float(mean_absolute_error(df_test["prix"], pred)),
               "r2": float(r2_score(df_test["prix"], pred)),
               "mae_naive": float(mean_absolute_error(df_test["prix"], np.full(len(df_test), mediane_train)))}
    for type_bien, groupe in df_test.groupby("Type local"):
        mesures["mae_" + type_bien.lower()] = float(
            mean_absolute_error(groupe["prix"], challenger.predict(groupe[features])))

    mlflow.set_tracking_uri(mlflow_uri)
    try:
        champion = mlflow.sklearn.load_model(f"models:/{nom_modele}@champion")
        mesures["mae_champion"] = float(mean_absolute_error(df_test["prix"], champion.predict(df_test[features])))
        reference = mesures["mae_champion"]
    except Exception:
        # Pas encore de champion (premier entraînement, ou registry vide en CI) : on compare à la référence naïve
        reference = mesures["mae_naive"]
    gain = (reference - mesures["mae"]) / reference
    mesures["gain_relatif"] = float(gain)

    for nom, valeur in mesures.items():
        metriques.log_metric(nom, valeur)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(mesures)
        mlflow.set_tag("comparaison", "champion" if "mae_champion" in mesures else "référence naïve (pas de champion)")
    return float(gain)

@dsl.component(base_image="python:3.12", packages_to_install=PAQUETS_SUIVI)
def enregistrer(modele: Input[Model], mlflow_uri: str, run_id: str, nom_modele: str = "dvf_prix_nievre") -> str:
    """Range le modèle dans le run du pipeline, l'inscrit au registry avec l'alias challenger. Renvoie sa version."""
    import joblib
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(mlflow_uri)
    m = joblib.load(modele.path)
    with mlflow.start_run(run_id=run_id):
        info = mlflow.sklearn.log_model(m, name="modele", registered_model_name=nom_modele,
                                        skops_trusted_types=["sklearn.tree._tree.Tree"])
        mlflow.set_tag("version_registry", info.registered_model_version)
    client = MlflowClient()
    client.set_registered_model_alias(nom_modele, "challenger", info.registered_model_version)
    client.set_model_version_tag(nom_modele, info.registered_model_version, "run_pipeline", run_id)
    return str(info.registered_model_version)

@dsl.component(base_image="python:3.12", packages_to_install=PAQUETS_SUIVI)
def promouvoir(version: str, gain: float, mlflow_uri: str, run_id: str, nom_modele: str = "dvf_prix_nievre"):
    """Fait du challenger le nouveau champion, et garde la trace de la version remplacée."""
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(mlflow_uri)
    client = MlflowClient()
    try:
        ancien = f"v{client.get_model_version_by_alias(nom_modele, 'champion').version}"
    except Exception:
        ancien = "aucun champion"
    client.set_registered_model_alias(nom_modele, "champion", version)
    client.set_model_version_tag(nom_modele, version, "remplace", ancien)
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tags({"decision": f"promotion : v{version} remplace {ancien}", "ancien_champion": ancien})

@dsl.component(base_image="python:3.12", packages_to_install=PAQUETS_SUIVI)
def consigner(decision: str, mlflow_uri: str, run_id: str):
    """Écrit la décision du pipeline dans le run MLflow, quand aucune promotion n'a lieu."""
    import mlflow

    mlflow.set_tracking_uri(mlflow_uri)
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("decision", decision)

@dsl.pipeline(name="pipeline-dvf-maj", description="Nouveau lot DVF : validation, drift, challenger, promotion")
def pipeline_maj(chemin_reference: str, chemin_nouveau: str, mlflow_uri: str, version_code: str = "inconnue",
                 seuil_psi: float = 0.25, marge_min: float = 0.02, type_modele: str = "foret",
                 max_depth: int = 10) -> float:
    t_suivi = ouvrir_suivi(mlflow_uri=mlflow_uri, chemin_reference=chemin_reference, chemin_nouveau=chemin_nouveau,
                           version_code=version_code, seuil_psi=seuil_psi, marge_min=marge_min,
                           nom_job=dsl.PIPELINE_JOB_NAME_PLACEHOLDER)
    run_id = t_suivi.output
    t_ref = ingerer(chemin_brut=chemin_reference)
    t_nouv = ingerer(chemin_brut=chemin_nouveau)
    t_valid = valider(donnees_propres=t_nouv.outputs["donnees_propres"], mlflow_uri=mlflow_uri, run_id=run_id)
    t_drift = detecter_drift(reference=t_ref.outputs["donnees_propres"], nouveau=t_nouv.outputs["donnees_propres"],
                             mlflow_uri=mlflow_uri, run_id=run_id).after(t_valid)

    with dsl.If(t_drift.outputs["Output"] < seuil_psi, name="lot-stable"):
        t_prep = preparer(reference=t_ref.outputs["donnees_propres"], nouveau=t_nouv.outputs["donnees_propres"])
        t_ent = entrainer(train=t_prep.outputs["train"], mlflow_uri=mlflow_uri, run_id=run_id,
                          type_modele=type_modele, max_depth=max_depth)
        t_cmp = comparer(modele=t_ent.outputs["modele"], test=t_prep.outputs["test"], train=t_prep.outputs["train"],
                         mlflow_uri=mlflow_uri, run_id=run_id)
        t_enr = enregistrer(modele=t_ent.outputs["modele"], mlflow_uri=mlflow_uri, run_id=run_id).after(t_cmp)
        with dsl.If(t_cmp.outputs["Output"] >= marge_min, name="meilleur-que-champion"):
            promouvoir(version=t_enr.output, gain=t_cmp.outputs["Output"], mlflow_uri=mlflow_uri, run_id=run_id)
        with dsl.Else(name="champion-conserve"):
            consigner(decision="champion conservé : gain insuffisant", mlflow_uri=mlflow_uri, run_id=run_id)
    with dsl.Else(name="drift-detecte"):
        consigner(decision="drift détecté : réentraînement suspendu, à examiner", mlflow_uri=mlflow_uri,
                  run_id=run_id)
    return t_drift.outputs["Output"]


def lire_dernier_run(mlflow_uri):
    """Résumé du dernier run du pipeline, lu dans MLflow."""
    import mlflow
    import pandas as pd

    mlflow.set_tracking_uri(mlflow_uri)
    runs = mlflow.search_runs(experiment_names=["dvf_pipeline_m3"], order_by=["start_time DESC"], max_results=1)
    ligne = runs.iloc[0]
    garder = ("tags.decision", "tags.comparaison", "tags.version_code", "tags.empreinte_reference", "tags.empreinte_nouveau",
              "tags.version_registry", "metrics.drift_psi_max", "metrics.mae", "metrics.mae_champion",
              "metrics.mae_naive", "metrics.gain_relatif")
    return {cle.split(".", 1)[1]: (None if pd.isna(ligne.get(cle)) else ligne.get(cle)) for cle in garder}


if __name__ == "__main__":
    import argparse
    import json
    import subprocess
    import sys

    import pandas as pd

    parser = argparse.ArgumentParser(description="Pipeline DVF de mise à jour (Kubeflow Pipelines, exécution locale)")
    parser.add_argument("--reference", default="data/dvf_nievre_2025.csv")
    parser.add_argument("--nouveau", default="data/dvf_nievre_2026_s1.csv")
    parser.add_argument("--mlflow-uri", default="sqlite:///" + os.path.abspath("mlflow.db"))
    parser.add_argument("--version-code", default=None, help="par défaut : le commit Git courant")
    parser.add_argument("--seuil-psi", type=float, default=0.25)
    parser.add_argument("--marge-min", type=float, default=0.02)
    parser.add_argument("--modele", choices=["arbre", "foret"], default="foret")
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--compiler-seulement", action="store_true")
    args = parser.parse_args()

    compiler.Compiler().compile(pipeline_maj, "pipeline_maj.yaml")
    print("Pipeline compilé : pipeline_maj.yaml")
    if args.compiler_seulement:
        sys.exit(0)

    version = args.version_code or subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                                  text=True).stdout.strip() or "inconnue"
    chemin = lambda p: p if p.startswith("http") else os.path.abspath(p)
    local.init(runner=local.SubprocessRunner(use_venv=False), pipeline_root="./sorties_kfp")
    run = pipeline_maj(chemin_reference=chemin(args.reference), chemin_nouveau=chemin(args.nouveau),
                       mlflow_uri=args.mlflow_uri, version_code=version, seuil_psi=args.seuil_psi,
                       marge_min=args.marge_min, type_modele=args.modele, max_depth=args.max_depth)

    resume = lire_dernier_run(args.mlflow_uri)
    with open("resultat_pipeline.json", "w", encoding="utf-8") as f:
        json.dump(resume, f, ensure_ascii=False, indent=2)
    print(json.dumps(resume, ensure_ascii=False, indent=2))
    if str(resume["decision"]).startswith("drift"):
        print("ALERTE : drift détecté, le modèle n'a pas été réentraîné.")
        sys.exit(1)
