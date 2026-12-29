import pytest

from telco_churn.gate import verifier

SEUILS = {
    "lift_min_meilleure_regle": 1.0,
    "taux_victoire_min": 0.6,
    "roc_auc_min": 0.80,
}


def metriques(lift=1.08, victoire=0.83, auc=0.84):
    return {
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
