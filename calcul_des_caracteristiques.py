import pandas as pd
import numpy as np
import re

def calcul_caracteristique(fichier_user: str, fichier_tweets: str) -> pd.DataFrame:
    mention_pattern = r'@\w+'

    hashtag_pattern = r'#(?=\w*[A-Za-z_])\w+' 
    # Vérifier s'il y a une adresse email
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'

    # Charger les fichiers
    column_names_user = ['UserID', 'CreatedAt', 'CollectedAt', 'NombreFollowing', 'NombreFollowers', 'NombreTotalTweets', 'LongeurNomUtilisateur', 'LongueurDescriptionProfil']
    content_users = pd.read_csv(f'./Datasets/{fichier_user}', sep='\t', names=column_names_user, header=None)
    
    column_names_tweets = ['UserID', 'TweetID', 'Tweet', 'CreatedAt']
    content_tweets = pd.read_csv(f'./Datasets/{fichier_tweets}', sep='\t', names=column_names_tweets, header=None, parse_dates=['CreatedAt'])
    
    # Calcul de la durée de vie du compte en jours
    content_users['DureeDeVieCompteEnJours'] = (pd.to_datetime(content_users['CollectedAt']) - pd.to_datetime(content_users['CreatedAt'])).dt.days

    # Calcul du Proportion entre le nombre de following et le nombre de followers
    content_users['ProportionFollowingFollowers'] = (
        content_users['NombreFollowing'] / (content_users['NombreFollowers'] + 1)
    )

    
    # ordonner les tweets par UserID et CreatedAt
    content_tweets = content_tweets.sort_values(by=['UserID', 'CreatedAt'])

    # Vérifier s'il y a une URL
    content_tweets['TweetURL'] = content_tweets['Tweet'].apply(lambda x: 1 if 'http' in str(x) else 0)

    # Vérifier s'il y a une mention dans le tweet et pas une adresse email
    content_tweets['TweetMention'] = (
        content_tweets['Tweet']
        .apply(lambda x: 1 if bool(re.search(mention_pattern, str(x))) and not bool(re.search(email_pattern, str(x))) else 0)
    )

    # Vérifier s'il y a un hashtag dans le tweet
    content_tweets['TweetHashtag'] = content_tweets['Tweet'].apply(lambda x: 1 if bool(re.search(hashtag_pattern, str(x))) else 0)

    # Date de création du tweet sans l'heure
    content_tweets['DateCreationTweet'] = content_tweets['CreatedAt'].dt.date

    # Temps écoulé entre deux tweets
    content_tweets['DurreeEntre2Tweet'] = (
        content_tweets.
        groupby(['UserID', 'DateCreationTweet'])['CreatedAt'].diff().dt.total_seconds() / 60
    ).fillna(0)
    
    # Calcul de la longueur des tweets
    content_tweets['LongueurTweet'] = content_tweets['Tweet'].apply(lambda x: len(str(x)))
    content_tweets['LongueurTweet'] = content_tweets['LongueurTweet'].fillna(0)

    # Grouper par UserID et DateCreationTweet pour calculer les agrégations souhaitées
    grouped_tweets = content_tweets.groupby(['UserID']).agg({
        'Tweet': 'count'
    })

    grouped_tweets.rename(columns={'Tweet': 'NombreTweets'}, inplace=True)

    # Calculer le nombre moyen de tweets par jour actif
    grouped_tweets['NombreJourActif'] = (
        content_tweets.groupby(['UserID'])['DateCreationTweet'].nunique()
    )
    
    grouped_tweets['NombreMoyenTweetParJourActif'] = (
        grouped_tweets['NombreTweets'] / grouped_tweets['NombreJourActif']
    )

    # Calculer le ratio de tweet URL par user
    grouped_tweets['ProportionTweetURL'] = content_tweets.groupby(['UserID'])['TweetURL'].sum() / grouped_tweets['NombreTweets']

    # Calculer le ratio de mention de tweet par user
    grouped_tweets['ProportionTweetMention'] = content_tweets.groupby(['UserID'])['TweetMention'].sum() / grouped_tweets['NombreTweets']

    # Calculer le ratio de mention de tweet par user
    grouped_tweets['ProportionTweetHashtag'] = content_tweets.groupby(['UserID'])['TweetHashtag'].sum() / grouped_tweets['NombreTweets']

    # Calculer le temps moyen entre deux tweets
    grouped_tweets['TempsMoyenEntre2Tweet'] = content_tweets.groupby('UserID')['DurreeEntre2Tweet'].mean()

    # Calculer le temps maximal entre deux tweets
    grouped_tweets['TempsMaxEntre2Tweet'] = content_tweets.groupby('UserID')['DurreeEntre2Tweet'].max()
    
    # Calculer la longueur moyenne des tweets
    grouped_tweets['LongueurMoyenneTweet'] = content_tweets.groupby('UserID')['LongueurTweet'].mean()


    # Fusionner les DataFrames pour obtenir les caractéristiques finales
    grouped_tweets = grouped_tweets.reset_index()
    final_df = pd.merge(content_users, grouped_tweets, on='UserID', how='left')
    final_df.drop(columns=['CreatedAt', 'CollectedAt', 'NombreTweets', 'NombreTotalTweets', 'NombreJourActif', 'UserID'], inplace=True)
    final_df = final_df.round(2)

    # Remplacer les champs vides par NaN pour pouvoir utiliser fillna
    final_df.replace('', np.nan, inplace=True)

    # Remplacer les valeurs manquantes par la médiane pour chaque colonne
    final_df = final_df.apply(lambda x: x.fillna(x.median()), axis=0)

    final_df = final_df.drop_duplicates()

    return final_df


if __name__ == '__main__':
    polluter_stats =  calcul_caracteristique('content_polluters.txt', 'content_polluters_tweets.txt')
    polluter_stats['Classe'] = 1
    legitimate_stats = calcul_caracteristique('legitimate_users.txt', 'legitimate_users_tweets.txt')
    legitimate_stats['Classe'] = 0

    # Union des deux DataFrames
    final_df = pd.concat([polluter_stats, legitimate_stats], axis=0)
    final_df.to_csv('./Outputs/caracteristiques.csv', index=False)

    print('Les caractéristiques ont été calculées avec succès')