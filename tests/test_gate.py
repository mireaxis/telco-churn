import pytest

from telco_churn.gate import verifier

SEUILS = {
    "lift_min_meilleure_regle": 1.0,
    "taux_victoire_min": 0.6,
    "roc_auc_min": 0.80,
    "perte_max_vs_production": 2,
}


def metriques(lift=1.08, victoire=0.83, auc=0.84, vp=145):
    return {
        "VP": vp,
        "ROC-AUC": auc,
        "meilleure_regle": "fibre",
        "regles": {
            "fibre": {
                "VP": 134.4,
                "lift": lift,
                "taux_victoire": victoire,
                "ic95": [1.0, 1.16],
            },
        },
    }


def test_modele_actuel_accepte():
    assert verifier(metriques(), SEUILS) == []


@pytest.mark.parametrize(
    ("kwargs", "mot"),
    [
        ({"lift": 0.95}, "lift"),
        ({"victoire": 0.5}, "victoires"),
        ({"auc": 0.7}, "ROC-AUC"),
    ],
)
def test_chaque_critere_peut_refuser(kwargs, mot):
    echecs = verifier(metriques(**kwargs), SEUILS)
    assert len(echecs) == 1
    assert mot in echecs[0]


def test_seuil_relevé_refuse():
    assert verifier(metriques(), {**SEUILS, "lift_min_meilleure_regle": 1.2})


def test_sans_production_pas_de_comparaison():
    assert verifier(metriques(vp=10), SEUILS, vp_production=None) == []


@pytest.mark.parametrize(("vp", "accepte"), [(145, True), (143, True), (142, False)])
def test_comparaison_production(vp, accepte):
    echecs = verifier(metriques(vp=vp), SEUILS, vp_production=145.0)
    assert (echecs == []) is accepte
    if not accepte:
        assert "production" in echecs[0]
