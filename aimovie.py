import numpy as np
import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset (make sure movies.csv is in the same folder or give full path)
movie_data = pd.read_csv("movies.csv")

# Reset index to ensure we have a numeric 'index' column
movie_data = movie_data.reset_index()

# Selected features for combining
selected_features = ['genres', 'keywords', 'tagline', 'cast', 'director']

# Fill missing values with empty string
for feature in selected_features:
    movie_data[feature] = movie_data[feature].fillna('')

# Combine all selected features into a single string
combined_features = (
    movie_data['genres'] + ' ' +
    movie_data['keywords'] + ' ' +
    movie_data['tagline'] + ' ' +
    movie_data['cast'] + ' ' +
    movie_data['director']
)

# Convert text data into feature vectors using TF-IDF
vectorizer = TfidfVectorizer()
feature_vectors = vectorizer.fit_transform(combined_features)

# Compute cosine similarity matrix
similarity = cosine_similarity(feature_vectors)

list_of_all_titles = movie_data['title'].tolist()
movie_name = input(" Enter movie name: ")
find_close_match = difflib.get_close_matches(movie_name, list_of_all_titles)
print (find_close_match)  # Debugging line to check close matches
close_match= find_close_match[0]
index_of_the_movie = movie_data[movie_data.title == close_match]['index'].values[0]

similarity_score = list(enumerate(similarity[index_of_the_movie]))

sorted_similar_movies = sorted(similarity_score, key = lambda x:x[1], reverse = True)

print ("Recommendations for you: \n")
i=1
for movie in sorted_similar_movies:
    index = movie[0]
    title_from_index = movie_data[movie_data.index==index]['title'].values[0]
    if (i<30):
        print (i, "- ", title_from_index)
        i+=1