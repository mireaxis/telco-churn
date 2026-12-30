from telco_churn.derive import FenetreDerive, calculer_psi, profil_reference
from telco_churn.model import CATEGORIELLES, NUMERIQUES


def test_memes_donnees_psi_nul(df):
    profil = profil_reference(df)
    assert max(calculer_psi(profil, df).values()) < 1e-9


def test_derive_forte_detectee(df):
    profil = profil_reference(df)
    decale = df.copy()
    decale["MonthlyCharges"] = decale["MonthlyCharges"] * 2
    decale["Contract"] = "Month-to-month"
    psi = calculer_psi(profil, decale)
    assert psi["MonthlyCharges"] > 0.25
    assert psi["Contract"] > 0.25
    assert psi["gender"] < 0.1


def test_categorie_nouvelle_ne_plante_pas(df):
    profil = profil_reference(df)
    autre = df.head(200).copy()
    autre["PaymentMethod"] = "Crypto"
    assert calculer_psi(profil, autre)["PaymentMethod"] > 0.25


def test_fenetre_attend_le_minimum(df):
    fenetre = FenetreDerive(profil_reference(df), taille=1000, minimum=500)
    clients = df.drop(columns=["Churn"]).to_dict(orient="records")
    fenetre.ajouter(clients[:499])
    assert fenetre.psi() == {}
    fenetre.ajouter(clients[499:600])
    assert set(fenetre.psi()) == set(NUMERIQUES + CATEGORIELLES)


def test_fenetre_bornee_et_sans_identifiant(df):
    fenetre = FenetreDerive(profil_reference(df), taille=100, minimum=10)
    fenetre.ajouter(df.drop(columns=["Churn"]).head(300).to_dict(orient="records"))
    assert len(fenetre) == 100
    assert "customerID" not in fenetre._lignes[0]
