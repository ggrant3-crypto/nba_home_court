# Is NBA Home-Court Advantage Disappearing?
Griffin Grant

# Introduction

Every sports fan has heard that home-court advantage matters. The home
team sleeps in its own bed, doesn’t travel, and has 18,000 people
yelling for it. But how big is that advantage in the NBA, and is it
still as big as it used to be?

The 2019-20 season handed us a natural experiment. After COVID shut the
league down in March 2020, the season finished in the “bubble” at Disney
World in Orlando. Nobody traveled and there were no fans, but one team
was still listed as the “home” team. If home-court advantage is mostly
about the crowd and travel, it should mostly disappear in the bubble.

The second half of this project looks at the other side of travel:
**back-to-backs**, which are games played the day after another game. If
being rested matters, teams on the second night of a back-to-back should
win less often.

So this project asks two questions:

1.  **Is home-court advantage shrinking, and what happened when the fans
    went away?**
2.  **How much does playing on a back-to-back hurt a team, and has the
    NBA been scheduling fewer of them?**

# The Data

The data comes from the [NBA games
data](https://www.kaggle.com/datasets/nathanlauga/nba-games) set on
Kaggle by Nathan Lauga, which was collected from the NBA stats website.
The Kaggle page says it covers 2004 to 2020, but the current version
runs from October 2003 through December 2022. I use three of its files:

| File | What’s in it |
|----|----|
| `games.csv` | One row per game: date, home and away team IDs, points, shooting stats, and whether the home team won |
| `teams.csv` | One row per team: team ID, abbreviation, city, nickname, arena |
| `ranking.csv` | Daily standings for every team, including home and road records stored as text like `"25-16"` |

To run this yourself, download the dataset from Kaggle and put those
three CSV files in a `data/` folder next to this file.

``` python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 30)
```

I’m using relative paths (`data/...`), so the code works on any computer
as long as the data folder is next to this file.

``` python
games = pd.read_csv("data/games.csv")
teams = pd.read_csv("data/teams.csv")
ranking = pd.read_csv("data/ranking.csv")

print("games:", games.shape)
print("teams:", teams.shape)
print("ranking:", ranking.shape)
```

    games: (26651, 21)
    teams: (30, 14)
    ranking: (210342, 13)

``` python
games.head()
```

|  | GAME_DATE_EST | GAME_ID | GAME_STATUS_TEXT | HOME_TEAM_ID | VISITOR_TEAM_ID | SEASON | TEAM_ID_home | PTS_home | FG_PCT_home | FT_PCT_home | FG3_PCT_home | AST_home | REB_home | TEAM_ID_away | PTS_away | FG_PCT_away | FT_PCT_away | FG3_PCT_away | AST_away | REB_away | HOME_TEAM_WINS |
|---:|:---|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2022-12-22 | 22200477 | Final | 1610612740 | 1610612759 | 2022 | 1610612740 | 126 | 0.484 | 0.926 | 0.382 | 25 | 46 | 1610612759 | 117 | 0.478 | 0.815 | 0.321 | 23 | 44 | 1 |
| 1 | 2022-12-22 | 22200478 | Final | 1610612762 | 1610612764 | 2022 | 1610612762 | 120 | 0.488 | 0.952 | 0.457 | 16 | 40 | 1610612764 | 112 | 0.561 | 0.765 | 0.333 | 20 | 37 | 1 |
| 2 | 2022-12-21 | 22200466 | Final | 1610612739 | 1610612749 | 2022 | 1610612739 | 114 | 0.482 | 0.786 | 0.313 | 22 | 37 | 1610612749 | 106 | 0.47 | 0.682 | 0.433 | 20 | 46 | 1 |
| 3 | 2022-12-21 | 22200467 | Final | 1610612755 | 1610612765 | 2022 | 1610612755 | 113 | 0.441 | 0.909 | 0.297 | 27 | 49 | 1610612765 | 93 | 0.392 | 0.735 | 0.261 | 15 | 46 | 1 |
| 4 | 2022-12-21 | 22200468 | Final | 1610612737 | 1610612741 | 2022 | 1610612737 | 108 | 0.429 | 1 | 0.378 | 22 | 47 | 1610612741 | 110 | 0.5 | 0.773 | 0.292 | 20 | 47 | 0 |

Each row is a game, with the home team’s stats in the `_home` columns
and the visiting team’s stats in the `_away` columns. `HOME_TEAM_WINS`
is 1 if the home team won and 0 if it lost.

## Cleaning the games

First, some housekeeping. The file has a few games listed twice and a
few games with no score, so I drop those. Then I turn the date column,
which is read in as text, into a real date.

``` python
print("Rows before cleaning:", len(games))

games = games.drop_duplicates(subset="GAME_ID")
games = games.dropna(subset=["PTS_home", "PTS_away"])
games["GAME_DATE_EST"] = pd.to_datetime(games["GAME_DATE_EST"])

print("Rows after cleaning:", len(games))
print("Dates run from", games["GAME_DATE_EST"].min().date(), "to", games["GAME_DATE_EST"].max().date())
```

    Rows before cleaning: 26651
    Rows after cleaning: 26523
    Dates run from 2003-10-05 to 2022-12-22

### Using strings to find the type of game

The file mixes preseason, regular season, and playoff games together,
and there’s no column that says which is which. The game type is hidden
inside the `GAME_ID`, though: the NBA starts every game ID with a digit
for the type of game (1 = preseason, 2 = regular season, 4 = playoffs, 5
= play-in). I turn the ID into a string and grab its first character.

``` python
games["game_type_code"] = games["GAME_ID"].astype("int64").astype(str).str[0]

game_type_names = {
    "1": "Preseason",
    "2": "Regular Season",
    "3": "All-Star",
    "4": "Playoffs",
    "5": "Play-In",
}
games["game_type"] = games["game_type_code"].map(game_type_names)

games["game_type"].value_counts()
```

    game_type
    Regular Season    23244
    Preseason          1675
    Playoffs           1591
    Play-In              13
    Name: count, dtype: int64

I’ll keep regular season and playoff games only. Preseason games don’t
count, and teams often rest their best players in them.

I also build a season label that’s easier to read. `SEASON` is the year
the season started, so 2019 means the 2019-20 season.

``` python
games = games[games["game_type"].isin(["Regular Season", "Playoffs"])].copy()

games["season_label"] = (
    games["SEASON"].astype(str) + "-" + (games["SEASON"] + 1).astype(str).str[-2:]
)
games[["SEASON", "season_label"]].drop_duplicates().head()
```

|      | SEASON | season_label |
|-----:|-------:|:-------------|
|    0 |   2022 | 2022-23      |
|  542 |   2021 | 2021-22      |
| 1931 |   2020 | 2020-21      |
| 3180 |   2019 | 2019-20      |
| 4058 |   2013 | 2013-14      |

### Dropping seasons that aren’t finished

A normal NBA regular season has 1,230 games. Three seasons were shorter
(the 2011-12 lockout and the two COVID seasons), but they still had
close to 1,000 games. A season with far fewer games than that hasn’t
finished in the data, so I drop it rather than compare half a season to
full ones.

``` python
games_per_season = (
    games[games["game_type"] == "Regular Season"]
    .groupby("SEASON")
    .size()
)
games_per_season
```

    SEASON
    2003    1189
    2004    1230
    2005    1230
    2006    1230
    2007    1230
    2008    1230
    2009    1230
    2010    1230
    2011     990
    2012    1229
    2013    1230
    2014    1230
    2015    1230
    2016    1230
    2017    1230
    2018    1230
    2019    1059
    2020    1080
    2021    1230
    2022     477
    dtype: int64

``` python
full_seasons = games_per_season[games_per_season >= 900].index
dropped = [int(s) for s in games["SEASON"].unique() if s not in full_seasons]
print("Seasons dropped as incomplete:", sorted(dropped))

games = games[games["SEASON"].isin(full_seasons)].copy()
```

    Seasons dropped as incomplete: [2022]

### Merging in team names

`games.csv` only has team ID numbers, which are hard to read.
`teams.csv` has the abbreviation for each ID, so I merge it in twice:
once for the home team and once for the visitors. This is a **left
join**, because I want to keep every game even if a team ID didn’t
match.

``` python
team_names = teams[["TEAM_ID", "ABBREVIATION", "CITY", "NICKNAME"]].copy()
team_names["team_name"] = team_names["CITY"] + " " + team_names["NICKNAME"]

games = pd.merge(
    left=games,
    right=team_names[["TEAM_ID", "ABBREVIATION"]].rename(
        columns={"TEAM_ID": "HOME_TEAM_ID", "ABBREVIATION": "home_team"}
    ),
    on="HOME_TEAM_ID",
    how="left",
)

games = pd.merge(
    left=games,
    right=team_names[["TEAM_ID", "ABBREVIATION"]].rename(
        columns={"TEAM_ID": "VISITOR_TEAM_ID", "ABBREVIATION": "away_team"}
    ),
    on="VISITOR_TEAM_ID",
    how="left",
)

print("Games missing a home team name:", games["home_team"].isna().sum())
print("Games missing an away team name:", games["away_team"].isna().sum())
games[["GAME_DATE_EST", "season_label", "game_type", "away_team", "home_team", "PTS_away", "PTS_home"]].head()
```

    Games missing a home team name: 0
    Games missing an away team name: 0

|  | GAME_DATE_EST | season_label | game_type | away_team | home_team | PTS_away | PTS_home |
|---:|:---|:---|:---|:---|:---|---:|---:|
| 0 | 2022-06-16 00:00:00 | 2021-22 | Playoffs | GSW | BOS | 103 | 90 |
| 1 | 2022-06-13 00:00:00 | 2021-22 | Playoffs | BOS | GSW | 94 | 104 |
| 2 | 2022-06-10 00:00:00 | 2021-22 | Playoffs | GSW | BOS | 107 | 97 |
| 3 | 2022-06-08 00:00:00 | 2021-22 | Playoffs | GSW | BOS | 100 | 116 |
| 4 | 2022-06-05 00:00:00 | 2021-22 | Playoffs | BOS | GSW | 88 | 107 |

`teams.csv` uses each franchise’s current abbreviation, so the New
Jersey Nets show up as `BKN` and the Seattle SuperSonics show up as
`OKC`. That’s fine here because a franchise keeps the same team ID when
it moves.

Finally, I add the home team’s point margin and split out the regular
season, which is what most of the analysis uses.

``` python
games["home_margin"] = games["PTS_home"] - games["PTS_away"]
regular = games[games["game_type"] == "Regular Season"].copy()

print("Regular season games:", len(regular))
print("Playoff games:", (games["game_type"] == "Playoffs").sum())
```

    Regular season games: 22767
    Playoff games: 1591

# Part 1: Is Home-Court Advantage Shrinking?

## Home win percentage by season

With `groupby()` I can get the home team’s winning percentage and
average margin for every season. If there were no home-court advantage
at all, home teams would win 50% of the time.

``` python
home_by_season = (
    regular
    .groupby(["SEASON", "season_label"])
    .agg(
        games=("GAME_ID", "count"),
        home_wins=("HOME_TEAM_WINS", "sum"),
        home_win_pct=("HOME_TEAM_WINS", "mean"),
        avg_home_margin=("home_margin", "mean"),
    )
    .reset_index()
)
home_by_season.round(3)
```

|     | SEASON | season_label | games | home_wins | home_win_pct | avg_home_margin |
|----:|-------:|:-------------|------:|----------:|-------------:|----------------:|
|   0 |   2003 | 2003-04      |  1189 |       730 |        0.614 |           3.599 |
|   1 |   2004 | 2004-05      |  1230 |       744 |        0.605 |           3.126 |
|   2 |   2005 | 2005-06      |  1230 |       742 |        0.603 |           3.368 |
|   3 |   2006 | 2006-07      |  1230 |       727 |        0.591 |           2.986 |
|   4 |   2007 | 2007-08      |  1230 |       739 |        0.601 |           3.406 |
|   5 |   2008 | 2008-09      |  1230 |       748 |        0.608 |           3.251 |
|   6 |   2009 | 2009-10      |  1230 |       731 |        0.594 |           2.732 |
|   7 |   2010 | 2010-11      |  1230 |       743 |        0.604 |           3.167 |
|   8 |   2011 | 2011-12      |   990 |       580 |        0.586 |            2.82 |
|   9 |   2012 | 2012-13      |  1229 |       752 |        0.612 |           3.226 |
|  10 |   2013 | 2013-14      |  1230 |       714 |         0.58 |           2.597 |
|  11 |   2014 | 2014-15      |  1230 |       707 |        0.575 |           2.407 |
|  12 |   2015 | 2015-16      |  1230 |       724 |        0.589 |           2.675 |
|  13 |   2016 | 2016-17      |  1230 |       718 |        0.584 |           3.149 |
|  14 |   2017 | 2017-18      |  1230 |       712 |        0.579 |           2.106 |
|  15 |   2018 | 2018-19      |  1230 |       729 |        0.593 |           2.724 |
|  16 |   2019 | 2019-20      |  1059 |       584 |        0.551 |            2.13 |
|  17 |   2020 | 2020-21      |  1080 |       587 |        0.544 |           0.944 |
|  18 |   2021 | 2021-22      |  1230 |       669 |        0.544 |           1.723 |

Any one season is a sample, so I want a margin of error for each
season’s home win percentage. I pre-allocate two columns and then loop
over the seasons to fill in a 95% confidence interval for each one,
using the normal approximation for a proportion.

``` python
home_by_season["ci_low"] = None
home_by_season["ci_high"] = None

for i, row in home_by_season.iterrows():
    p = row["home_win_pct"]
    n = row["games"]
    standard_error = np.sqrt(p * (1 - p) / n)
    home_by_season.loc[i, "ci_low"] = p - 1.96 * standard_error
    home_by_season.loc[i, "ci_high"] = p + 1.96 * standard_error

home_by_season[["ci_low", "ci_high"]] = home_by_season[["ci_low", "ci_high"]].astype(float)
home_by_season[["season_label", "games", "home_win_pct", "ci_low", "ci_high"]].round(3)
```

|     | season_label | games | home_win_pct | ci_low | ci_high |
|----:|:-------------|------:|-------------:|-------:|--------:|
|   0 | 2003-04      |  1189 |        0.614 |  0.586 |   0.642 |
|   1 | 2004-05      |  1230 |        0.605 |  0.578 |   0.632 |
|   2 | 2005-06      |  1230 |        0.603 |  0.576 |   0.631 |
|   3 | 2006-07      |  1230 |        0.591 |  0.564 |   0.619 |
|   4 | 2007-08      |  1230 |        0.601 |  0.573 |   0.628 |
|   5 | 2008-09      |  1230 |        0.608 |  0.581 |   0.635 |
|   6 | 2009-10      |  1230 |        0.594 |  0.567 |   0.622 |
|   7 | 2010-11      |  1230 |        0.604 |  0.577 |   0.631 |
|   8 | 2011-12      |   990 |        0.586 |  0.555 |   0.617 |
|   9 | 2012-13      |  1229 |        0.612 |  0.585 |   0.639 |
|  10 | 2013-14      |  1230 |         0.58 |  0.553 |   0.608 |
|  11 | 2014-15      |  1230 |        0.575 |  0.547 |   0.602 |
|  12 | 2015-16      |  1230 |        0.589 |  0.561 |   0.616 |
|  13 | 2016-17      |  1230 |        0.584 |  0.556 |   0.611 |
|  14 | 2017-18      |  1230 |        0.579 |  0.551 |   0.606 |
|  15 | 2018-19      |  1230 |        0.593 |  0.565 |    0.62 |
|  16 | 2019-20      |  1059 |        0.551 |  0.522 |   0.581 |
|  17 | 2020-21      |  1080 |        0.544 |  0.514 |   0.573 |
|  18 | 2021-22      |  1230 |        0.544 |  0.516 |   0.572 |

``` python
fig, ax = plt.subplots(figsize=(11, 5))

ax.fill_between(
    home_by_season["season_label"],
    home_by_season["ci_low"],
    home_by_season["ci_high"],
    alpha=0.2,
    label="95% confidence interval",
)
ax.plot(
    home_by_season["season_label"],
    home_by_season["home_win_pct"],
    marker="o",
    linewidth=2,
    label="Home win %",
)
ax.axhline(0.5, color="gray", linestyle="--", label="No advantage (50%)")

ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.set_title("Home Team Win Percentage by Season (Regular Season)")
ax.set_xlabel("Season")
ax.set_ylabel("Home win %")
ax.tick_params(axis="x", rotation=45)
ax.legend(loc="lower left")
plt.tight_layout()
plt.show()
```

![](readme_files/figure-commonmark/cell-15-output-1.png)

Home teams won about 60% of their games in almost every season through
2012-13. After that, the number slipped into the high 50s, and in the
last three seasons it fell to about 54-55%. For most of the early
seasons, the confidence interval doesn’t overlap the confidence
intervals of the last three seasons, so the drop is bigger than normal
year-to-year noise.

## Home and away scoring

Another way to see the advantage is points. The table below is wide,
with one column for home points and one for away points. To plot both
lines with seaborn, I **melt** it into a long format with one row per
season per side.

``` python
points_wide = (
    regular
    .groupby("season_label")[["PTS_home", "PTS_away"]]
    .mean()
    .reset_index()
)

points_long = points_wide.melt(
    id_vars="season_label",
    var_name="side",
    value_name="avg_points",
)
points_long["side"] = points_long["side"].str.replace("PTS_", "").str.title()

points_long.head().round(1)
```

|     | season_label | side | avg_points |
|----:|:-------------|:-----|-----------:|
|   0 | 2003-04      | Home |       95.2 |
|   1 | 2004-05      | Home |       98.8 |
|   2 | 2005-06      | Home |       98.7 |
|   3 | 2006-07      | Home |      100.2 |
|   4 | 2007-08      | Home |      101.6 |

``` python
fig, ax = plt.subplots(figsize=(11, 5))
sns.lineplot(data=points_long, x="season_label", y="avg_points", hue="side", marker="o", ax=ax)
ax.set_title("Average Points Scored by Home and Away Teams")
ax.set_xlabel("Season")
ax.set_ylabel("Average points per game")
ax.tick_params(axis="x", rotation=45)
ax.legend(title="")
plt.tight_layout()
plt.show()
```

![](readme_files/figure-commonmark/cell-17-output-1.png)

Both lines climb over time because the league as a whole scores a lot
more than it used to. The gap between them is what matters for home
court. Home teams outscored visitors by about 3 to 3.5 points a game in
the 2000s, but by only about 2 points in 2019-20, under 1 point in
2020-21, and 1.7 points in 2021-22.

## Regular season vs. playoffs

Is home court worth more in the playoffs, when the crowds are loudest? A
**pivot table** puts seasons on the rows and the type of game on the
columns.

``` python
type_table = games.pivot_table(
    index="season_label",
    columns="game_type",
    values="HOME_TEAM_WINS",
    aggfunc="mean",
).round(3)

type_table.columns.name = None
type_table
```

| season_label | Playoffs | Regular Season |
|:-------------|---------:|---------------:|
| 2003-04      |     0.72 |          0.614 |
| 2004-05      |     0.56 |          0.605 |
| 2005-06      |    0.674 |          0.603 |
| 2006-07      |    0.658 |          0.591 |
| 2007-08      |    0.744 |          0.601 |
| 2008-09      |    0.671 |          0.608 |
| 2009-10      |    0.671 |          0.594 |
| 2010-11      |    0.667 |          0.604 |
| 2011-12      |    0.679 |          0.586 |
| 2012-13      |    0.635 |          0.612 |
| 2013-14      |    0.562 |           0.58 |
| 2014-15      |    0.593 |          0.575 |
| 2015-16      |    0.674 |          0.589 |
| 2016-17      |     0.57 |          0.584 |
| 2017-18      |    0.707 |          0.579 |
| 2018-19      |    0.561 |          0.593 |
| 2019-20      |    0.482 |          0.551 |
| 2020-21      |    0.565 |          0.544 |
| 2021-22      |    0.598 |          0.544 |

``` python
print("All seasons combined:")
games.groupby("game_type")["HOME_TEAM_WINS"].agg(["mean", "count"]).round(3)
```

    All seasons combined:

| game_type      |  mean | count |
|:---------------|------:|------:|
| Playoffs       | 0.631 |  1591 |
| Regular Season | 0.588 | 22767 |

Home teams win more often in the playoffs (63% vs. 59%), but some of
that isn’t the crowd. In a playoff series, the better team gets the
extra home games, so the home team is usually the stronger team. The
2019-20 playoffs are the exception: they were all played in the bubble,
and the “home” team won less than half the time.

## The bubble: what happens with no fans?

The 2019-20 season restarted on July 30, 2020, inside the Orlando
bubble. Every game from that date on was played on a neutral court with
no fans. I use that date to split the season, and compare both halves to
every other season in the data.

``` python
bubble_start = pd.Timestamp("2020-07-30")

def label_setting(row):
    if row["SEASON"] == 2019 and row["GAME_DATE_EST"] >= bubble_start:
        return "2020 bubble (no fans)"
    elif row["SEASON"] == 2019:
        return "2019-20 before shutdown"
    else:
        return "All other seasons"

games["setting"] = games.apply(label_setting, axis=1)

bubble_compare = (
    games
    .groupby("setting")
    .agg(
        games=("GAME_ID", "count"),
        home_win_pct=("HOME_TEAM_WINS", "mean"),
        avg_home_margin=("home_margin", "mean"),
    )
    .reindex(["All other seasons", "2019-20 before shutdown", "2020 bubble (no fans)"])
)
bubble_compare.round(3)
```

| setting                 | games | home_win_pct | avg_home_margin |
|:------------------------|------:|-------------:|----------------:|
| All other seasons       | 23216 |        0.593 |           2.903 |
| 2019-20 before shutdown |   971 |        0.551 |           2.174 |
| 2020 bubble (no fans)   |   171 |         0.52 |           1.333 |

``` python
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(bubble_compare.index, bubble_compare["home_win_pct"], color=["#4C72B0", "#4C72B0", "#C44E52"])
ax.axhline(0.5, color="gray", linestyle="--")

for bar, pct, n in zip(bars, bubble_compare["home_win_pct"], bubble_compare["games"]):
    ax.annotate(
        f"{pct:.1%}\n({n} games)",
        xy=(bar.get_x() + bar.get_width() / 2, pct),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        fontweight="bold",
    )

ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.set_ylim(0.4, 0.68)
ax.set_title("Home Win % With and Without Fans")
ax.set_ylabel("Home win %")
plt.tight_layout()
plt.show()
```

![](readme_files/figure-commonmark/cell-21-output-1.png)

The bubble only had a couple hundred games, so its margin of error is
wide. I check it with the same confidence interval formula as before.

``` python
p = bubble_compare.loc["2020 bubble (no fans)", "home_win_pct"]
n = bubble_compare.loc["2020 bubble (no fans)", "games"]
margin = 1.96 * np.sqrt(p * (1 - p) / n)
print(f"Bubble home win %: {p:.1%}, 95% CI from {p - margin:.1%} to {p + margin:.1%}")
```

    Bubble home win %: 52.0%, 95% CI from 44.6% to 59.5%

With no fans and no travel, the “home” team won 52% of the time and its
average margin was cut by more than half. The confidence interval
includes 50%, so the bubble looks like no home-court advantage at all.
That fits the idea that fans and travel are what create it.

The surprise is what came after. In 2020-21, most arenas had few or no
fans, and the home win rate stayed low (54.4%). In 2021-22, the crowds
were back, but home teams still won only 54.4%. The decline also started
before COVID: the 2019-20 season was already at 55.1% before the
shutdown. So the bubble shows what happens without fans, but it doesn’t
explain the long-term drop on its own.

## Which teams have the biggest home-court edge?

`ranking.csv` has every team’s home and road record, but they’re stored
as text like `"25-16"`. To do math with them, I **split the strings** on
the dash into separate win and loss columns.

The file has one row per team per day, so first I keep only each team’s
last row of each regular season, which is its final record. `SEASON_ID`
puts the type of season in front of the year (`22019` is the 2019-20
regular season), so I use strings again to pull those apart.

``` python
ranking["STANDINGSDATE"] = pd.to_datetime(ranking["STANDINGSDATE"])
ranking["season_type"] = ranking["SEASON_ID"].astype(str).str[0]
ranking["SEASON"] = ranking["SEASON_ID"].astype(str).str[1:].astype(int)

final_standings = (
    ranking[(ranking["season_type"] == "2") & (ranking["SEASON"].isin(full_seasons))]
    .sort_values("STANDINGSDATE")
    .drop_duplicates(subset=["TEAM_ID", "SEASON"], keep="last")
    .copy()
)

final_standings[["home_w", "home_l"]] = final_standings["HOME_RECORD"].str.split("-", expand=True).astype(int)
final_standings[["road_w", "road_l"]] = final_standings["ROAD_RECORD"].str.split("-", expand=True).astype(int)

final_standings["home_pct"] = final_standings["home_w"] / (final_standings["home_w"] + final_standings["home_l"])
final_standings["road_pct"] = final_standings["road_w"] / (final_standings["road_w"] + final_standings["road_l"])
final_standings["home_road_gap"] = final_standings["home_pct"] - final_standings["road_pct"]

final_standings[["SEASON", "TEAM", "HOME_RECORD", "home_w", "home_l", "ROAD_RECORD", "home_road_gap"]].head()
```

|        | SEASON | TEAM         | HOME_RECORD | home_w | home_l | ROAD_RECORD | home_road_gap |
|-------:|-------:|:-------------|:------------|-------:|-------:|:------------|--------------:|
| 175912 |   2003 | Toronto      | 18-23       |     18 |     23 | 15-26       |     0.0731707 |
| 175915 |   2003 | Chicago      | 14-27       |     14 |     27 | 9-32        |      0.121951 |
| 175914 |   2003 | Washington   | 17-24       |     17 |     24 | 8-33        |      0.219512 |
| 175913 |   2003 | Atlanta      | 18-23       |     18 |     23 | 10-31       |      0.195122 |
| 175911 |   2003 | Philadelphia | 21-20       |     21 |     20 | 12-29       |      0.219512 |

As a check on my cleaning, the league-wide home win percentage from the
standings should match what I calculated from `games.csv`.

``` python
check = (
    final_standings
    .groupby("SEASON")[["home_w", "home_l"]]
    .sum()
    .assign(standings_home_pct=lambda d: d["home_w"] / (d["home_w"] + d["home_l"]))
    .reset_index()
    .merge(home_by_season[["SEASON", "home_win_pct"]], on="SEASON", how="inner")
)
check["difference"] = (check["standings_home_pct"] - check["home_win_pct"]).abs()
print("Largest difference between the two sources:", round(check["difference"].max(), 4))
```

    Largest difference between the two sources: 0.0

Now I average each franchise’s home-minus-road gap across all seasons.
Team names in the standings change when a team moves (New Jersey became
Brooklyn), so I group by `TEAM_ID` and merge in the current name from
`teams.csv`.

``` python
team_gap = (
    final_standings
    .groupby("TEAM_ID")
    .agg(
        seasons=("SEASON", "count"),
        avg_home_pct=("home_pct", "mean"),
        avg_road_pct=("road_pct", "mean"),
        avg_gap=("home_road_gap", "mean"),
    )
    .reset_index()
    .merge(team_names[["TEAM_ID", "team_name"]], on="TEAM_ID", how="left")
    .sort_values("avg_gap", ascending=False)
)

team_gap.head(10).round(3)
```

|  | TEAM_ID | seasons | avg_home_pct | avg_road_pct | avg_gap | team_name |
|---:|---:|---:|---:|---:|---:|:---|
| 25 | 1610612762 | 19 | 0.669 | 0.425 | 0.244 | Utah Jazz |
| 6 | 1610612743 | 19 | 0.682 | 0.453 | 0.228 | Denver Nuggets |
| 20 | 1610612757 | 19 | 0.617 | 0.394 | 0.223 | Portland Trail Blazers |
| 0 | 1610612737 | 19 | 0.571 | 0.363 | 0.208 | Atlanta Hawks |
| 17 | 1610612754 | 19 | 0.626 | 0.42 | 0.206 | Indiana Pacers |
| 27 | 1610612764 | 19 | 0.535 | 0.332 | 0.203 | Washington Wizards |
| 7 | 1610612744 | 19 | 0.644 | 0.448 | 0.197 | Golden State Warriors |
| 12 | 1610612749 | 19 | 0.584 | 0.389 | 0.195 | Milwaukee Bucks |
| 22 | 1610612759 | 19 | 0.756 | 0.563 | 0.193 | San Antonio Spurs |
| 2 | 1610612739 | 19 | 0.593 | 0.4 | 0.193 | Cleveland Cavaliers |

``` python
fig, ax = plt.subplots(figsize=(8, 9))
sns.barplot(data=team_gap, y="team_name", x="avg_gap", color="#4C72B0", ax=ax)
ax.axvline(team_gap["avg_gap"].mean(), color="#C44E52", linestyle="--", label="League average")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax.set_title("Home Win % Minus Road Win %, Averaged Across Seasons")
ax.set_xlabel("Home-road gap")
ax.set_ylabel("")
ax.legend()
plt.tight_layout()
plt.show()
```

![](readme_files/figure-commonmark/cell-26-output-1.png)

Utah and Denver have the biggest home-court edge in the league. They’re
also the two teams that play at high altitude (Salt Lake City and Denver
are both over 4,000 feet), where visiting players get tired faster.
Every team does better at home than on the road, though. Phoenix has the
smallest gap, and it still wins about 12 percentage points more often at
home.

# Part 2: Back-to-Backs and Rest

## Building a game log for each team

To know how much rest a team had, I need each team’s games in order.
Right now each row is a game with two teams in it. I build one table of
games from the home team’s point of view and one from the visitor’s
point of view, then **concatenate** them into a single game log with one
row per team per game.

``` python
keep_cols = ["GAME_ID", "GAME_DATE_EST", "SEASON", "HOME_TEAM_ID", "VISITOR_TEAM_ID", "PTS_home", "PTS_away", "HOME_TEAM_WINS"]

home_rows = regular[keep_cols].rename(columns={
    "HOME_TEAM_ID": "team_id", "VISITOR_TEAM_ID": "opp_id",
    "PTS_home": "pts", "PTS_away": "opp_pts",
})
home_rows["home"] = 1
home_rows["win"] = home_rows["HOME_TEAM_WINS"]

away_rows = regular[keep_cols].rename(columns={
    "VISITOR_TEAM_ID": "team_id", "HOME_TEAM_ID": "opp_id",
    "PTS_away": "pts", "PTS_home": "opp_pts",
})
away_rows["home"] = 0
away_rows["win"] = 1 - away_rows["HOME_TEAM_WINS"]

team_games = pd.concat([home_rows, away_rows], axis=0, ignore_index=True).drop(columns="HOME_TEAM_WINS")

print("Games:", len(regular), "-> team-games:", len(team_games))
team_games.head()
```

    Games: 22767 -> team-games: 45534

|  | GAME_ID | GAME_DATE_EST | SEASON | team_id | opp_id | pts | opp_pts | home | win |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22101216 | 2022-04-10 00:00:00 | 2021 | 1610612751 | 1610612754 | 134 | 126 | 1 | 1 |
| 1 | 22101217 | 2022-04-10 00:00:00 | 2021 | 1610612766 | 1610612764 | 124 | 108 | 1 | 1 |
| 2 | 22101218 | 2022-04-10 00:00:00 | 2021 | 1610612739 | 1610612749 | 133 | 115 | 1 | 1 |
| 3 | 22101221 | 2022-04-10 00:00:00 | 2021 | 1610612745 | 1610612737 | 114 | 130 | 1 | 0 |
| 4 | 22101223 | 2022-04-10 00:00:00 | 2021 | 1610612763 | 1610612738 | 110 | 139 | 1 | 0 |

## Counting days of rest

Now the date work. I sort each team’s games by date, and `diff()` gives
the time since that team’s previous game. A difference of 1 day means
the team played yesterday, so that game is the second night of a
back-to-back (0 days of rest). The first game of each season has no
previous game, so it gets no rest value.

``` python
team_games = team_games.sort_values(["team_id", "GAME_DATE_EST"])

team_games["days_since_last"] = (
    team_games
    .groupby(["team_id", "SEASON"])["GAME_DATE_EST"]
    .diff()
    .dt.days
)
team_games["rest_days"] = team_games["days_since_last"] - 1

team_games["rest_group"] = pd.cut(
    team_games["rest_days"],
    bins=[-1, 0, 1, 2, np.inf],
    labels=["0 (back-to-back)", "1 day", "2 days", "3+ days"],
)

team_games["rest_group"].value_counts().sort_index()
```

    rest_group
    0 (back-to-back)    10146
    1 day               25733
    2 days               6670
    3+ days              2416
    Name: count, dtype: int64

## Win percentage by rest

``` python
team_games["margin"] = team_games["pts"] - team_games["opp_pts"]

rest_summary = (
    team_games
    .dropna(subset=["rest_group"])
    .groupby("rest_group", observed=True)
    .agg(team_games=("win", "count"), win_pct=("win", "mean"), avg_margin=("margin", "mean"))
)
rest_summary.round(3)
```

| rest_group       | team_games | win_pct | avg_margin |
|:-----------------|-----------:|--------:|-----------:|
| 0 (back-to-back) |      10146 |   0.441 |     -2.002 |
| 1 day            |      25733 |   0.516 |      0.529 |
| 2 days           |       6670 |   0.524 |      0.701 |
| 3+ days          |       2416 |   0.515 |      0.764 |

Teams on the second night of a back-to-back win only 44% of the time and
lose by 2 points on average. One day of rest brings them back to
slightly above 50%, and extra days beyond that barely add anything.

Every game has a winner and a loser, so the overall win percentage is
exactly 50%. What matters is how a tired team does **against** its
opponent, and that depends on the opponent’s rest too. I **merge** the
game log with itself on `GAME_ID` to bring in the opponent’s rest, then
**pivot** it into a grid of my rest vs. their rest.

``` python
opp_rest = team_games[["GAME_ID", "team_id", "rest_group", "rest_days"]].rename(columns={
    "team_id": "opp_id", "rest_group": "opp_rest_group", "rest_days": "opp_rest_days",
})

team_games = pd.merge(
    left=team_games,
    right=opp_rest,
    on=["GAME_ID", "opp_id"],
    how="left",
)

rest_grid = team_games.pivot_table(
    index="rest_group",
    columns="opp_rest_group",
    values="win",
    aggfunc="mean",
    observed=True,
)
rest_grid.index.name = "Team's rest"
rest_grid.columns.name = "Opponent's rest"
rest_grid.round(3)
```

| Team’s rest      | 0 (back-to-back) | 1 day | 2 days | 3+ days |
|:-----------------|-----------------:|------:|-------:|--------:|
| 0 (back-to-back) |              0.5 | 0.412 |  0.399 |   0.434 |
| 1 day            |            0.588 |   0.5 |  0.498 |   0.496 |
| 2 days           |            0.601 | 0.502 |    0.5 |   0.507 |
| 3+ days          |            0.566 | 0.504 |  0.493 |     0.5 |

``` python
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    rest_grid, annot=True, fmt=".1%", cmap="RdBu", center=0.5,
    cbar_kws={"label": "Win %"}, ax=ax,
)
ax.set_title("Win % by Team's Rest vs. Opponent's Rest")
plt.tight_layout()
plt.show()
```

![](readme_files/figure-commonmark/cell-31-output-1.png)

The diagonal is exactly 50%, which is a good check: when both teams have
the same rest, one wins and the other loses. The real story is the top
row. A team on a back-to-back facing a rested opponent wins only about
40-43% of the time. When both teams are tired, it’s an even game again.

## The back-to-back penalty for home and away teams

Being on a back-to-back and playing on the road often go together, since
the second game of a back-to-back is frequently in a different city. To
separate the two, I go back to one row per game and attach each team’s
rest with two more merges: one for the home team and one for the
visitors.

``` python
rest_lookup = team_games[["GAME_ID", "team_id", "rest_days"]]

game_level = pd.merge(
    left=regular,
    right=rest_lookup.rename(columns={"team_id": "HOME_TEAM_ID", "rest_days": "home_rest"}),
    on=["GAME_ID", "HOME_TEAM_ID"],
    how="left",
)
game_level = pd.merge(
    left=game_level,
    right=rest_lookup.rename(columns={"team_id": "VISITOR_TEAM_ID", "rest_days": "away_rest"}),
    on=["GAME_ID", "VISITOR_TEAM_ID"],
    how="left",
)
game_level = game_level.dropna(subset=["home_rest", "away_rest"]).copy()

game_level["home_b2b"] = (game_level["home_rest"] == 0).astype(int)
game_level["away_b2b"] = (game_level["away_rest"] == 0).astype(int)

b2b_table = (
    game_level
    .groupby(["home_b2b", "away_b2b"])
    .agg(games=("GAME_ID", "count"), home_win_pct=("HOME_TEAM_WINS", "mean"))
    .reset_index()
)
b2b_table["home_b2b"] = b2b_table["home_b2b"].map({0: "Rested", 1: "Back-to-back"})
b2b_table["away_b2b"] = b2b_table["away_b2b"].map({0: "Rested", 1: "Back-to-back"})
b2b_table.columns = ["Home team", "Visitors", "Games", "Home win %"]
b2b_table.round(3)
```

|     | Home team    | Visitors     | Games | Home win % |
|----:|:-------------|:-------------|------:|-----------:|
|   0 | Rested       | Rested       | 14053 |      0.579 |
|   1 | Rested       | Back-to-back |  4969 |      0.629 |
|   2 | Back-to-back | Rested       |  1720 |      0.527 |
|   3 | Back-to-back | Back-to-back |  1699 |      0.591 |

Visitors are on the second night of a back-to-back about twice as often
as home teams (count the games in each row). That’s because the second
game often means a flight to a new city.

To put numbers on it, I fit a logistic regression with `statsmodels`:
the outcome is whether the home team won, and the predictors are whether
each team was on a back-to-back.

``` python
X = sm.add_constant(game_level[["home_b2b", "away_b2b"]])
y = game_level["HOME_TEAM_WINS"]

b2b_model = sm.Logit(y, X).fit(disp=False)
print(b2b_model.summary2().tables[1].round(3))
```

              Coef.  Std.Err.       z  P>|z|  [0.025  0.975]
    const     0.317     0.017  19.028    0.0   0.284   0.350
    home_b2b -0.188     0.038  -4.929    0.0  -0.263  -0.113
    away_b2b  0.219     0.030   7.192    0.0   0.160   0.279

Logistic regression coefficients are in log-odds, which are hard to
read, so I turn the model’s predictions into win probabilities for each
situation.

``` python
scenarios = pd.DataFrame({
    "const": 1.0,
    "home_b2b": [0, 1, 0, 1],
    "away_b2b": [0, 0, 1, 1],
})
scenarios["predicted_home_win_pct"] = b2b_model.predict(scenarios[["const", "home_b2b", "away_b2b"]])
scenarios["situation"] = [
    "Neither team on a back-to-back",
    "Only the home team on a back-to-back",
    "Only the visitors on a back-to-back",
    "Both teams on a back-to-back",
]
scenarios[["situation", "predicted_home_win_pct"]].round(3)
```

|     | situation                            | predicted_home_win_pct |
|----:|:-------------------------------------|-----------------------:|
|   0 | Neither team on a back-to-back       |                  0.579 |
|   1 | Only the home team on a back-to-back |                  0.532 |
|   2 | Only the visitors on a back-to-back  |                  0.631 |
|   3 | Both teams on a back-to-back         |                  0.586 |

When nobody is on a back-to-back, home teams win about 58% of the time.
A back-to-back for the home team drops that to 53%, which wipes out most
of its home-court advantage. A back-to-back for the visitors pushes the
home team up to 63%. Both effects are statistically significant (p \<
0.001), and they’re about the same size, roughly 5 percentage points
each way.

## Has the penalty changed, and is the NBA scheduling fewer back-to-backs?

To see how this changes over time, I loop over the seasons, fit the same
model to each one, and store the results in a pre-allocated data frame.
For each season I save the predicted home win percentage when nobody is
on a back-to-back (the “pure” home-court advantage) and how many
percentage points a back-to-back costs the home team.

``` python
seasons = sorted(game_level["SEASON"].unique())

season_models = pd.DataFrame({
    "SEASON": seasons,
    "base_home_win_pct": [None] * len(seasons),
    "home_b2b_cost": [None] * len(seasons),
})

for season in seasons:
    season_data = game_level[game_level["SEASON"] == season]
    X_s = sm.add_constant(season_data[["home_b2b", "away_b2b"]])
    model = sm.Logit(season_data["HOME_TEAM_WINS"], X_s).fit(disp=False)

    rested = model.predict(pd.DataFrame({"const": [1.0], "home_b2b": [0], "away_b2b": [0]}))[0]
    tired = model.predict(pd.DataFrame({"const": [1.0], "home_b2b": [1], "away_b2b": [0]}))[0]

    season_models.loc[season_models["SEASON"] == season, "base_home_win_pct"] = rested
    season_models.loc[season_models["SEASON"] == season, "home_b2b_cost"] = rested - tired

season_models[["base_home_win_pct", "home_b2b_cost"]] = season_models[["base_home_win_pct", "home_b2b_cost"]].astype(float)
season_models.round(3)
```

|     | SEASON | base_home_win_pct | home_b2b_cost |
|----:|-------:|------------------:|--------------:|
|   0 |   2003 |             0.614 |         0.027 |
|   1 |   2004 |             0.593 |         0.015 |
|   2 |   2005 |             0.603 |         0.106 |
|   3 |   2006 |             0.587 |         0.064 |
|   4 |   2007 |             0.585 |         0.003 |
|   5 |   2008 |             0.611 |         0.075 |
|   6 |   2009 |             0.579 |         0.101 |
|   7 |   2010 |             0.599 |         0.025 |
|   8 |   2011 |              0.57 |          0.04 |
|   9 |   2012 |             0.615 |         0.035 |
|  10 |   2013 |             0.559 |         0.091 |
|  11 |   2014 |             0.582 |         0.045 |
|  12 |   2015 |              0.58 |         0.018 |
|  13 |   2016 |             0.578 |         0.094 |
|  14 |   2017 |             0.557 |        -0.022 |
|  15 |   2018 |             0.569 |         0.001 |
|  16 |   2019 |             0.548 |         0.028 |
|  17 |   2020 |             0.519 |         -0.02 |
|  18 |   2021 |             0.551 |         0.127 |

Two things stand out. First, the home win percentage with **nobody** on
a back-to-back also falls over time, from around 60% in the 2000s to
around 55% recently. So the decline in home-court advantage isn’t only
about schedules. Second, the cost of a back-to-back bounces around a lot
from season to season, because each season has only a couple hundred
games where the home team is on a back-to-back. The pooled model above
is the more reliable number.

Next, how many back-to-backs does a team play per season? A list
comprehension gets the average for each season. Three seasons were
shortened, so I scale every season to 82 games to compare them fairly.

``` python
team_games["is_b2b"] = (team_games["rest_days"] == 0).astype(int)

b2b_per_82 = [
    team_games.loc[team_games["SEASON"] == s, "is_b2b"].mean() * 82
    for s in seasons
]

b2b_trend = pd.DataFrame({"SEASON": seasons, "b2b_per_82_games": b2b_per_82})
b2b_trend = b2b_trend.merge(home_by_season[["SEASON", "season_label"]], on="SEASON", how="left")
b2b_trend.round(1)
```

|     | SEASON | b2b_per_82_games | season_label |
|----:|-------:|-----------------:|:-------------|
|   0 |   2003 |             20.4 | 2003-04      |
|   1 |   2004 |             20.3 | 2004-05      |
|   2 |   2005 |             19.2 | 2005-06      |
|   3 |   2006 |             20.3 | 2006-07      |
|   4 |   2007 |             19.9 | 2007-08      |
|   5 |   2008 |             19.3 | 2008-09      |
|   6 |   2009 |             20.1 | 2009-10      |
|   7 |   2010 |               20 | 2010-11      |
|   8 |   2011 |             25.4 | 2011-12      |
|   9 |   2012 |             19.1 | 2012-13      |
|  10 |   2013 |             18.7 | 2013-14      |
|  11 |   2014 |             19.3 | 2014-15      |
|  12 |   2015 |             17.8 | 2015-16      |
|  13 |   2016 |             16.4 | 2016-17      |
|  14 |   2017 |             14.4 | 2017-18      |
|  15 |   2018 |             13.3 | 2018-19      |
|  16 |   2019 |             12.2 | 2019-20      |
|  17 |   2020 |             17.3 | 2020-21      |
|  18 |   2021 |             14.1 | 2021-22      |

``` python
fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(b2b_trend["season_label"], b2b_trend["b2b_per_82_games"], color="#4C72B0")
ax.set_title("Back-to-Backs per Team per 82 Games")
ax.set_xlabel("Season")
ax.set_ylabel("Back-to-back games")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.show()
```

![](readme_files/figure-commonmark/cell-37-output-1.png)

For most of the 2000s, teams played about 20 back-to-backs per 82 games.
The 2011-12 lockout season jumps to 25 because the league squeezed 66
games into four months. Starting around 2015-16, the number falls
steadily, to about 12 by 2019-20, as the league changed its schedule to
cut back-to-backs. The COVID-shortened 2020-21 season pushed it back up
for a year.

## Day of the week

One last date question: does the home team do better on certain days? I
use `.dt.day_name()` to get the day of each game.

``` python
regular["day_of_week"] = regular["GAME_DATE_EST"].dt.day_name()
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

day_summary = (
    regular
    .groupby("day_of_week")
    .agg(games=("GAME_ID", "count"), home_win_pct=("HOME_TEAM_WINS", "mean"))
    .reindex(day_order)
)
day_summary.round(3)
```

| day_of_week | games | home_win_pct |
|:------------|------:|-------------:|
| Monday      |  2949 |        0.583 |
| Tuesday     |  2850 |        0.594 |
| Wednesday   |  4779 |        0.586 |
| Thursday    |  1551 |        0.595 |
| Friday      |  4423 |        0.587 |
| Saturday    |  3388 |        0.596 |
| Sunday      |  2827 |        0.576 |

Wednesday and Friday are the busiest nights, but the home win percentage
barely changes by day: everything falls between about 58% and 60%. The
day of the week doesn’t matter for home court.

# Conclusion

**Is home-court advantage shrinking?** Yes. Home teams won about 60% of
regular season games through the early 2010s, and only about 54-55% in
the last three full seasons in the data. Their average margin shrank
from more than 3 points to under 2.

**What happened when the fans went away?** In the 2020 bubble, with no
fans and no travel, the “home” team won 52% of the time, which is
statistically the same as a coin flip. That’s strong evidence that the
crowd and travel are what create home-court advantage. But the advantage
was already falling before COVID, and it didn’t come back when fans
returned in 2021-22. So something besides the crowd has changed too.

**How much do back-to-backs hurt?** A lot. A team on the second night of
a back-to-back wins only 44% of the time, and only about 40% against a
rested opponent. In the logistic regression, a back-to-back moves the
home team’s chances by about 5 percentage points in either direction,
which is almost as big as home-court advantage itself.

**Is the NBA scheduling fewer back-to-backs?** Yes. Teams went from
about 20 back-to-backs per 82 games to about 12-14. Visitors are more
likely to be on a back-to-back than home teams, so fewer back-to-backs
means fewer tired road teams, which could be part of why home teams win
less often now. But it can’t be the whole story, because the home win
percentage with nobody on a back-to-back fell too.

**Limitations.** This only looks at wins and points, not why players
perform differently at home. The 2020-21 season had a mix of empty and
partly full arenas, and this data doesn’t say which games had fans.
Other things changed over these years too, like the rise of the
three-pointer, which makes games more random and could shrink any team’s
edge. A next step would be to add attendance data for each game to see
exactly how much a crowd is worth.

# How to Run This Project

1.  Download the [NBA games
    data](https://www.kaggle.com/datasets/nathanlauga/nba-games) from
    Kaggle and put `games.csv`, `teams.csv`, and `ranking.csv` in a
    `data/` folder.
2.  Install the packages: `pip install -r requirements.txt`
3.  Open the folder in VS Code with the Python, Jupyter, and Quarto
    extensions installed. You can run each code cell with **Run Cell**.
4.  To rebuild this README, install [Quarto](https://quarto.org) and run
    `quarto render readme.qmd` in the terminal.
