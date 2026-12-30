# Precap · Atelier XGBoost

Ouvrir Precap-Atelier.html dans un navigateur avec JavaScript activé pour une visite hors ligne. Les neuf expériences sont déjà calculées, sans données client. Le fichier atelier.html est un gabarit interne. Pour régénérer la visite, lancer `python atelier.py`.

Pour tester sur Streamlit, décompresser le ZIP dans un nouveau dossier, installer les dépendances avec `python -m pip install -r requirements.txt` sous Python 3.12, puis lancer `python -m streamlit run app.py`. Sur Streamlit Cloud, placer les fichiers à la racine du dépôt et sélectionner app.py. Conserver les secrets dans les réglages du service. Lire aussi README.md.

## Une démonstration en cinq minutes

1. Dans Atelier XGBoost, laisser Calcul intégral et le premier arbre. Lancer Visite guidée. Le 4 juillet appartient à la semaine de test. Son CA sert à vérifier la prévision. Il ne contribue à aucune feuille.
2. Dans Décisions, choisir un autre jour, puis une branche. L’encadré doré montre le calcul actif. Un changement de branche sélectionne un jour qui suit ce chemin. Lire les effectifs dans les nœuds. Sur un petit écran, faire glisser le schéma.
3. Dans Gain, sélectionner la racine, comparer deux seuils et lire les effectifs et les scores. La coche indique le choix du modèle. La comparaison ne remplace pas le seuil appris.
4. Dans Feuille, passer des résidus au poids, puis à la correction et au CA révisé. Dans Boosting, lancer Arbres pour voir les corrections s’additionner. La courbe donne toutes les itérations, le repère indique la position courante.
5. Dans Test, comparer les deux courbes d’erreur. Dans Réglages, isoler un changement par rapport à Precap, puis revenir à Décisions. Dans Streamlit, ouvrir le panneau de réentraînement pour combiner les réglages et calculer Mon essai.

## Périmètre

Le commerce fictif utilise la température, un événement local et le week-end. Calcul intégral fixe les deux fractions d’échantillonnage à 1. Precap reprend les sept valeurs par défaut de modeling.py. Les scénarios partagent le même jeu, la même graine et le moteur XGBoost. L’atelier vérifie les prévisions finales reconstruites sur les 35 observations à un demi-centime près. Le tableau des seuils explique le principe du gain et ne reproduit pas tout le moteur d’histogrammes. Les valeurs d’entraînement futures doivent être disponibles au moment de la prévision, par exemple une prévision météo au lieu d’une température réalisée.

Mes prévisions requiert un modèle et une prévision conservée. Le graphique cumule les arbres pour une journée, pas les ventes de plusieurs dates. Les valeurs des variables sont les entrées encodées. Le tableau suit les tests jusqu’à la feuille, vérifiée avec apply. Ce mode conserve les paramètres archivés et ne reconstitue pas les tirages de l’apprentissage. Il est distinct du parcours animé sur données fictives.
