import numpy as np
import pandas as pd
import pytest

from telco_churn.data import split_data
from telco_churn.evaluation import evaluation_repetee, lifts_bootstrap, vp_attendu
from telco_churn.reference import REGLES


def test_vp_attendu_sans_ex_aequo():
    assert vp_attendu([1, 0, 1, 0], [4, 3, 2, 1], k=2) == 1.0


def test_vp_attendu_tous_ex_aequo():
    # 2 places pour 4 clients égaux dont 2 partants : on en attend 1, ni 0 ni 2
    assert vp_attendu([1, 0, 1, 0], [5, 5, 5, 5], k=2) == 1.0


def test_vp_attendu_ne_depend_pas_de_l_ordre():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    score = rng.integers(0, 10, 500)  # beaucoup d'ex aequo
    ordre = rng.permutation(500)
    assert vp_attendu(y, score, 50) == pytest.approx(
        vp_attendu(y[ordre], score[ordre], 50)
    )


def test_vp_attendu_k_plus_grand_que_n():
    assert vp_attendu([1, 0, 1], [1, 2, 3], k=10) == 2.0


@pytest.mark.parametrize("nom", list(REGLES))
def test_regle_renvoie_un_score_par_client(df, nom):
    X = df.drop(columns=["Churn"])
    score = REGLES[nom](X)
    assert isinstance(score, pd.Series)
    assert score.index.equals(X.index)
    assert score.notna().all()


def test_regles_seed_42(df):
    """Chiffres de référence du test seed 42 (k = 200)."""
    *_, X_test, _, _, y_test = split_data(df, seed=42)
    y = y_test.eq("Yes").astype(int)
    attendus = {
        "mensuel": 85.1,
        "mensuel_anciennete": 125.0,
        "mensuel_fibre_anciennete": 134.4,
    }
    for nom, regle in REGLES.items():
        assert vp_attendu(y, regle(X_test), 200) == pytest.approx(
            attendus[nom], abs=0.1
        )


def test_bootstrap_intervalle_ordonne():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    proba = rng.random(300)
    ic = lifts_bootstrap(
        y, proba, {"a": rng.random(300), "b": rng.random(300)}, k=50, n=50
    )
    assert set(ic) == {"a", "b"}
    for bas, haut in ic.values():
        assert bas <= haut


def test_bootstrap_apparie():
    # Règle identique au modèle : sur les mêmes clients, le lift vaut 1 à chaque tirage
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300)
    proba = rng.random(300)
    ic = lifts_bootstrap(y, proba, {"copie": proba}, k=50, n=50)
    assert ic["copie"] == pytest.approx([1.0, 1.0])


def test_evaluation_repetee_forme(df):
    resultats = evaluation_repetee(df, n=3)
    assert len(resultats) == 3
    assert list(resultats.columns) == ["modele", *REGLES]
