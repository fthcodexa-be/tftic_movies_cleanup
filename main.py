import os
from colorama import Fore, Style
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

''' 
Data Process (step 2):
'''

# Top 10 movies of the last 30 years, by decade
last_year = cleaned_movies["date"].max()

def get_by_decade(start_years: list[int]) -> list[dict]:
    results = []
    for start in start_years:
        end = start + 10
        items = (
            cleaned_movies[
                (cleaned_movies["rating_count"] >= 50)
                & cleaned_movies["date"].between(start, end, inclusive="right")
            ]
            .nlargest(10, ["rating_median", "rating_count"])
        )
        results.append({
            "decade": f"{start + 1} - {end}",
            "items": items[["rating_median", "movie", "date", "genres"]],
        })
    return results

best_movies = get_by_decade([last_year - 10, last_year - 20, last_year - 30])

for decade in best_movies:
    print(f"{Fore.YELLOW}{Style.BRIGHT}Best movies {decade['decade']}:{Style.RESET_ALL}")
    print(decade["items"], end="\n\n")

''' 
Data Visualization (step 3):
'''

# 5 best genres by decade
def get_best_genres(decades: list[dict]) -> list[dict]:
    results = []
    for decade in decades:
        genres = (
            decade["items"]["genres"]
            .str.split("|")
            .explode()
            .value_counts()
            .head(5)
        )
        results.append({"decade": decade["decade"], "genres": genres})
    return results


best_genres = get_best_genres(best_movies)

for decade in best_genres:
    print(f"Top 5 genres {decade['decade']}:")
    print(decade["genres"], end="\n\n")

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)

for ax, decade in zip(axes, reversed(best_genres)):
    genres = decade["genres"]
    bars = ax.barh(genres.index, genres.values, color="#4C72B0", height=0.6)
    ax.bar_label(bars, padding=4)
    ax.invert_yaxis()
    ax.set_title(decade["decade"], loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.get_major_locator().set_params(integer=True)

fig.suptitle("Top 5 genres among the best movies, by decade")
fig.supxlabel("Number of movies")
fig.tight_layout()
fig.savefig("output/best_genres_by_decade.png", dpi=150, bbox_inches="tight")
plt.show()


''' 
Output (step 4):
'''
os.makedirs("output", exist_ok=True)

for period in best_movies:
    label = period["decade"].replace(" - ", "_")
    path = f"output/best_10_movies_{label}.csv"
    period["items"].to_csv(path)
    print(f"{Fore.GREEN}Exported {path}{Style.RESET_ALL}")
    print(pd.read_csv(path).head(3), end="\n\n")


