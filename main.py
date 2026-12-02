import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 

from utils.debug import pd_info

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 130)

movies = pd.read_csv("assets/movies.csv", sep=",")
tags = pd.read_csv("assets/tags.csv", sep=",")
ratings = pd.read_csv(
    "assets/ratings.csv",
    sep=",",
)
ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], unit="s")

''' 
Data Merge (step 1):
* Join each file inside a unique dataframe
'''

rating_agg = (
    ratings.groupby("movieId", as_index=False)
    .agg(
        rating_mean=("rating", "mean"),
        rating_median=("rating", "median"),
        rating_count=("rating", "count"),
        first_rated=("timestamp", "min"),
        last_rated=("timestamp", "max")
    )
)

tags_agg = (
    tags.dropna(subset=["tag"])
    .groupby("movieId")["tag"]
    .agg(lambda s: "|".join(sorted(set(s.astype(str).str.lower()))))
    .rename("tags")
    .reset_index()
)

merged = (
  movies
  .merge(rating_agg, on="movieId", how="left")
  .merge(tags_agg, on="movieId", how="left")
)

movie_title = (
    merged["title"]
    .str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True)
    .str.strip()
)
year = merged["title"].str.extract(r"\((\d{4})\)")[0].astype("Int64")

cleaned_movies = pd.DataFrame({
    "movie": movie_title,
    "date": year,
    "genres": merged["genres"],
    "tags": merged["tags"].fillna(""),
    "rating_median": merged["rating_median"].round(2),
    "rating_count": merged["rating_count"].fillna(0).astype(int),
    "first_rated": merged["first_rated"],
    "last_rated": merged["last_rated"]
}, index=pd.Index(merged["movieId"], name="movieId"))

print(cleaned_movies.head())

''' 
Data Process (step 2):
'''

# 10 best movies of the last 10 years
last_registred_year = cleaned_movies["date"].max()
best_movies = (cleaned_movies[(cleaned_movies["rating_count"] >= 50) & (cleaned_movies["date"] > last_registred_year - 10)].nlargest(10, ["rating_median", "rating_count"]))
print(f"10 best movies ( until {last_registred_year}):")
print(best_movies[["movie", "date", "rating_median"]].sort_values("rating_median", ascending=False))

''' 
Data Visualization (step 3):
'''

# 5 best genres
best_genres = (
  best_movies["genres"]
  .str.split("|")
  .explode()
  .value_counts()
  .head(5)
)
print("5 best genres :")
print(best_genres)

fig, ax = plt.subplots()
bars = ax.barh(best_genres.index, best_genres.values, color="#4C72B0", height=0.6)
ax.bar_label(bars, padding=4) 
ax.invert_yaxis()
ax.set_title(f"Top 5 genres among the best movies between {last_registred_year - 10} and {last_registred_year}.")
plt.show()


''' 
Output (step 4):
'''
os.makedirs("output", exist_ok=True)

cleaned_movies.to_csv(f"output/movies_clean_export.csv")
print(open("output/movies_clean_export.csv", encoding="utf-8").read()[:150])


