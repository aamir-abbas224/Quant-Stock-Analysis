# %%
import sys

sys.path.append("../src")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import norm

from data_validation import (
    convert_date,
    duplicate_date_check,
    get_dataset,
)
from quantitative_analysis import (
    avg_down_volume,
    avg_up_volume,
    cagr,
    calculate_adv,
    calculate_mdd,
    calculate_moving_average,
    calculate_moving_std,
    calculate_returns,
    calculate_rolling_volatility,
    convert_date,
    correlation_matrix,
    cumulative_return,
    daily_cumulative_return,
    down_days,
    drawdown_series,
    duplicate_date_check,
    log_returns,
    mean_daily_return,
    recovery_time,
    rvol,
    up_days,
    volatility,
    volume_spike,
)


# %%
class MissingColumnsError(Exception):
    pass


# %%
PROJECT_ROOT = Path.cwd().parent

first_20_path: Path = (
    PROJECT_ROOT / "data" / "processed" / "yahoo_finance" / "first_20_companies"
)

Save_Image_path: Path = PROJECT_ROOT / "outputs" / "visualization"

# %%
master_df = get_dataset(first_20_path, 0)
df = get_dataset(first_20_path, 0)


# %%
(calculate_moving_average(df).head())

# %%
convert_date(df).head()

# %% [markdown]
# # Short-Term Trends
#
# **Time Horizon:** Intraday (minutes/hours) to several weeks or months.
#
# **Key Indicators:**
# - MA20 (20-period moving average)
# - Daily returns
# - Volatility
# - Trading volume spikes
# - News sentiment
#
# **Financial Significance:** Helps identify recent momentum and potential trading opportunities.

# %%
duplicate_date_check(master_df)
duplicate_date_check(df)

# %%
calculate_adv(df).head()

# %%
calculate_moving_average(df).head()

# %%
convert_date(df).head()

# %% [markdown]
# Short term analysis (MA20) helps identify recent momentum potential opportunity whereas long term analysis (MA200) is widely used and respected trend indicator.

# %% [markdown]
# A new data frame containing the selected features was createdpost calculation using “Featured used” columns. TheClose price, MA20, MA50, and MA200were plotted on a single line chart usingDate as the x-axis. Plotting all series on the same graph enables direct comparison of price movements and moving-average relationships, making bullish periods, bearish periods, and crossover signals easier to identify.
#
#

# %%
plt.figure(figsize=(12, 8))
plt.plot(df["Date"], df["Close"], label="Close")
plt.plot(df["Date"], df["MA20"], label="MA20")
plt.plot(df["Date"], df["MA50"], label="MA50")
plt.plot(df["Date"], df["MA200"], label="MA200")
plt.grid(True)
plt.xlabel("Timeline")
plt.ylabel("Stock Price")
plt.title("Stock Price with 20, 50 and 200-Day Moving Averages")
plt.legend()
plt.show()


# %% [markdown]
# # Definitions and interpretations
#
# *Bearish Period*: Price < MA20 < MA50 < MA200
# -   *coordinates (approx)* = (2026,181.5)
# -  *Financial Interpretation*:  This structure suggests persistent weak and negative sentiment.
#
# *Bullish Period*: Price > MA20 > MA50 > MA200
# - *coordinates (approx)*= (2023,99)
# - *Financial Interpretation*: Investors generally interpret this alignment as strong upward momentum and positive market sentiment

# %%
plt.figure(figsize=(10, 8))
plt.plot(df["Date"], df["MA50"], label="MA50")
plt.plot(df["Date"], df["MA200"], label="MA200")
plt.grid(True)
plt.xlabel("Timeline")
plt.ylabel("Stock Price")
plt.title("Death & Golden Cross")
plt.legend()
plt.show()


# %% [markdown]
# # Definitions and interpretations
#
# *Golden Cross*: This occurs when MA50 and MA200 intersect (MA50 crosses above MA200).
# - *Financial Interpretation*:The medium-term trend has become stronger than the long-term trend, often signaling the beginning of a bullish market.
#
# *Death Cross*: This occurs when MA50 crosses below the MA200.
# - *Financial Interpretation*: The medium-term trend has weakened relative to the long-term trend, often signaling a bearish market phase..
#
# **Note**: ***Golden Cross(Bullish)*** always occurs when MA50 is above MA200 and ***Death Cross (Bearish)*** always occurs when MA50 is below MA200

# %% [markdown]
# To check relationship between Open,High,Low,Close and Volume , a correlation matrix measures the strength and direction of the linear relationship between variables.
#
# *Financial Interpretation*: Highly correlated price variables often contain similar information, whereas volume may provide additional insight into market participation and liquidity.

# %%
round(correlation_matrix(df), 3)

# %% [markdown]
# A *heatmap* is used to visually represent the correlation matrix. Different colors indicate the strength and direction of correlations between Open, High, Low, Close, and Volume
#
# *Purpose*: The heatmap enables rapid identification of strongly and weakly correlated variable pairs and helps detect potential multi-collinearity among price-related features.

# %%
corr = correlation_matrix(df)
round(corr, 5)  # kept 5 decimal points

# %%
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="RdBu", vmin=-1, vmax=1, center=0, linewidths=1.5)
plt.show()

# %% [markdown]
# *Interpretation*:
#  - +1: perfect positive relationship
# -   0: no linear relationship
# -  -1: perfect negative relationship
#
# *Financial Interpretation*: Highly correlated price variables often contain similar information, whereas volume may provide additional insight into market participation and liquidity.

# %%
scaled_volume = df["Volume"] / 1_000_000

plt.figure(figsize=(10, 8))
plt.plot(df["Date"], scaled_volume, label="Volume")
plt.title("Volume Trade")
plt.ylabel("Volume (in millions)")
plt.xlabel("Time Period")
plt.grid(True)
plt.legend()
plt.show()

# %% [markdown]
# The trading volume values were scaled down to millions to improve readability and make visualization easier.
#
# This transformation does not result in information loss because it is reversible:
#
# *Original Volume= Displayed Volume \ 1,000,000*
#
# The original dataset remains unchanged; scaling is applied only during visualization.

# %%
plt.figure(figsize=(10, 8))

# ...........1st figure........
plt.subplot(2, 1, 1)
plt.plot(df["Date"], df["Close"], label="Close", alpha=0.5)
plt.plot(df["Date"], df["MA20"], label="MA20")
plt.plot(df["Date"], df["MA50"], label="MA50")
plt.plot(df["Date"], df["MA200"], label="MA200")
plt.xlabel("Year")
plt.ylabel("Stock Price")
plt.grid(True)
plt.legend()

# .....2nd figure....
plt.subplot(2, 1, 2)
plt.plot(df["Date"], scaled_volume, label="Volume")
plt.grid(True)
plt.xlabel("Year")
plt.ylabel("Volume (in millions)")
plt.legend()

plt.suptitle("Stock Price Trends and Trading Volume ")
plt.tight_layout()
plt.show()

# %% [markdown]
# Trading volume experienced significant spikes during mid-2024, coinciding with periods of relatively low stock prices.Several other can also be observed during other peak trading whenever the price dipped post-mid 2024.
#
# This indicates increased trading activity during periods of price weakness. Such behavior may reflect heightened market interest, selling pressure, or potential accumulation.
#
# However, volume alone cannot establish the direction of investor positioning or determine which investor groups benefited from these movements.

# %%
round(calculate_adv(master_df).head(), 3)

# %%
calculate_adv(df, 20)
calculate_adv(df, 200)
calculate_adv(df, 100)
calculate_adv(df, 50)

df.groupby(
    ["Date", "Volume", "ADV20", "ADV200", "ADV100", "ADV50"], dropna=False
).size().reset_index().head()

# %%
scaled_adv20 = df["ADV20"] / 1_000_000
scaled_adv200 = df["ADV200"] / 1_000_000
scaled_adv50 = df["ADV50"] / 1_000_000
scaled_adv100 = df["ADV100"] / 1_000_000


plt.figure(figsize=(10, 8))
# plt.plot(df['Date'],scaled_volume, label= 'Volume')
plt.plot(df["Date"], scaled_adv20, label="ADV20")
plt.plot(df["Date"], scaled_adv50, label="ADV50")
plt.plot(df["Date"], scaled_adv200, label="ADV200")
plt.plot(df["Date"], scaled_adv100, label="ADV100")
plt.grid(True)
plt.xlabel("Time Period")
plt.ylabel("Volume (in millions)")
plt.title("Average Volume Trading")
# plt.savefig(r'C:\Users\Aamir Bin Abbas\Desktop\Research & Thesis\Quantitative Stock Market Analysis\outputs\visualization\avg_volume_trading')
plt.legend()
plt.show()


# %% [markdown]
# *Average Volume Trading*
#
# The below observations can be made from the chart:
#
# `ADV20`:
# - it is the most volatile as it responds quickly to daily trading volume.
# - Short-Term volume spikes are reflected more prominently.
# - It is more sensitive due to market change
#
# `ADV50`:
# - It captures medium-term changes.
# - Individual volume spikes have less influence.
# - It responds more slowly than ADV20.
#
# `ADV100 and ADV200`:.
# - They incorporate more historical observations.
# - They are considerably smoother
# - Short-term fluctuations have less influence.
# - They provide a broader picture of historical trading activity.
#
# `Financial Interpretation`:
#
# - Short-term fluctuations in ADV20 indicate that trading activity is sensitive to changes in market participation and noise.
# - ADV50 provides a more balanced view of trading activity by reducing the influence of individual volume spikes.
# - ADV100 and ADV200 provide a broader perspective on historical trading activity and help identify longer-term volume trends.
# - A decline in shorter-term ADV relative to longer-term ADV may indicate reduced recent trading activity compared to its historical average.
# - High ADV: Generally indicates greater liquidity and trading activity compared with stocks having lower ADV.
# - Low ADV: Generally indicates lower liquidity and trading activity, potentially making it harder to execute large
#
# However, these indicators alone cannot establish whether a stock has high or low liquidity, as liquidity also depends on other factors.

# %%
ratio = df["ADV20"] / df["ADV200"]

# %%
plt.figure(figsize=(10, 8))

# plt.plot(df['Date'],scaled_volume, label= 'Volume')
# plt.plot(df['Date'],scaled_adv20,label = 'ADV20')
plt.plot(df["Date"], scaled_adv200, label="ADV200")
plt.plot(df["Date"], ratio, label="RATIO")
plt.grid(True)
plt.xlabel("Time Period")
plt.ylabel("Volume (in millions)")
plt.title("Average Volume Trading")
plt.legend()
plt.show()

# %%
plt.figure(figsize=(12, 6))

plt.bar(df["Date"], scaled_volume, width=1)

plt.xlabel("Date")
plt.ylabel("Trading Volume")
plt.title("Daily Trading Volume(in millions)")
# plt.savefig(r'C:\Users\Aamir Bin Abbas\Desktop\Research & Thesis\Quantitative Stock Market Analysis\outputs\visualization\daily_volume_trading')
plt.grid(axis="y")
plt.show()

# %% [markdown]
# *Daily Trading Volume Analysis*
#
# The daily trading volume bar chart appears visually dense due to the high frequency of observations across the selected period. However, some patterns can still be identified.
#
# Trading volume appears relatively elevated during early and late 2023, followed by a decline toward the end of the observed period.
#
# Although the chart does not reveal a particularly distinct or consistent pattern, it provides a basic overview of changes in daily trading activity over time.

# %%
volume_spike(df).tail()

# %%
scaled_volume_spike = df["Volume_Spike"] / 1_000_000

plt.figure(figsize=(14, 6))

plt.bar(
    df["Date"], scaled_volume_spike, label="Volume Spikes", width=20, color="CRIMSON"
)
plt.plot(df["Date"], scaled_volume, label="Volume")
plt.plot(df["Date"], scaled_adv20, label="ADV20")

plt.xlabel("Year")
plt.ylabel("Volume (Millions)")
plt.title("Volume Spikes")
plt.legend()
plt.grid(
    True,
)
# plt.savefig(r'C:\Users\Aamir Bin Abbas\Desktop\Research & Thesis\Quantitative Stock Market Analysis\outputs\visualization\volume_spike')
plt.show()

# %% [markdown]
# The purpose of this visualization helps identify abnormal trading activity and provides insight into whether significant market events were accompanied by unusually high investor participation.

# %%
(rvol(df)).head()

# %%
df.loc[df["RVOL"] > 1, ["Date", "RVOL"]].head()

# %%
df.loc[df["RVOL"] > 3, ["Date", "RVOL"]].head()

# %%
(df.loc[df["RVOL"] > 2, ["Date", "RVOL"]]).head()

# %%
plt.figure(figsize=(14, 6))

plt.plot(df["Date"], df["RVOL"], label="RVOL")

plt.axhline(1, color="blue", linestyle="--", label="Normal (1x)")
plt.axhline(2, color="orange", linestyle="--", label="Spike Threshold (2x)")
plt.axhline(3, color="red", linestyle="--", label="Extreme Activity (3x)")

plt.xlabel("Date")
plt.ylabel("Relative Volume")
plt.title("Relative Volume Analysis")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# %% [markdown]
# `Relative Volume Analysis:`
#
# The Relative Volume Analysis indicates that extreme trading activity (RVOL > 3) was observed on 4 occasions, while trading volume exceeded the defined spike threshold (RVOL > 2) on 28 occasions for the selected stock.
#
# These observations suggest that periods of unusually high trading activity occurred throughout the study period, although their frequency and intensity varied.
#
#
# *Financial Interpretation*:
#
# The observed volume spikes indicate periods of significantly elevated trading activity, suggesting increased market participation and investor interest in the selected stock.
#
# The 28 occurrences above the 2× ADV20 threshold indicate that trading activity substantially exceeded its recent average on multiple occasions. Furthermore, the 4 extreme occurrences above 3× ADV20 suggest isolated periods of particularly intense trading activity.
#
# Such increases in trading volume may be associated with:
#
# - Earnings announcements and corporate disclosures.
# - Significant economic or financial news.
# - Changes in investor sentiment.
# - Institutional trading activity.
# - Market uncertainty or unexpected events.
#
# These observations highlight periods of unusual market activity that may warrant further investigation alongside price movements and relevant market events.
#
# However, elevated trading volume alone does not establish whether market sentiment was bullish or bearish, nor does it confirm the presence of institutional activity or specific news events.

# %%
(calculate_returns(df)).head()

# %%
df.loc[:, ["Date", "Close", "Daily_Return", "Monthly Return", "Yearly Return"]].head()

# %%
plt.figure(figsize=(14, 7))

plt.plot(df["Date"], df["Daily_Return"], label="Daily Return (%)", linewidth=0.8)

plt.plot(df["Date"], scaled_volume, label="Scaled Volume", alpha=0.7)

plt.axhline(0, color="magenta", linestyle="--", label="0% Return")
plt.axhline(5, color="red", linestyle="--", label="+5% Return")
plt.axhline(-5, color="black", linestyle="--", label="-5% Return")

plt.title("Daily Returns vs Scaled Trading Volume")
plt.xlabel("Date")
plt.ylabel("Value")
plt.legend()
plt.grid(alpha=0.3)
# plt.savefig(r'C:\Users\Aamir Bin Abbas\Desktop\Research & Thesis\Quantitative Stock Market Analysis\outputs\visualization\Daily_Returns_vs_Scaled_Trading Volume')
plt.show()

# %% [markdown]
# ### Key Observations
#
# 1. **Volatility Regimes:** Early–mid 2024 shows relatively concentrated daily returns, while 2025–2026 exhibits more frequent price spikes and elevated trading activity.
#
# 2. **Price-Volume Confirmation:** Positive or negative return spikes accompanied by elevated relative volume indicate increased market participation during significant price movements.
#
# 3. **Unusual Volume Events:** A notable ~10x relative-volume spike in mid-2024 occurred with limited price movement, potentially indicating opposing buying and selling pressure or large transactions.
#
# **Financial Interpretation:** Price movements combined with relative volume provide better insight into market activity than either indicator independently. These observations warrant further investigation rather than establishing definitive market behaviour.

# %%
(df["Daily_Return"] < 0).head()

# %%
up_days(df).head()

# %%
down_days(df).head()

# %%
avg_up_volume(df, 5)

# %%
avg_down_volume(df, 5)

# %%
scaled_up_avg_volume = avg_up_volume(df) / 1_000_000
scaled_down_avg_volume = avg_down_volume(df) / 1_000_000

categories = ["Up Days", "Down Days"]
average_volumes = [scaled_up_avg_volume, scaled_down_avg_volume]

plt.figure(figsize=(12, 8))

plt.bar(categories, average_volumes, color=["crimson", "blue"])

plt.legend(["Average Volume"])
plt.grid(axis="y")
plt.xlabel("Day Category")
plt.ylabel("Average Volume (Millions)")
plt.title("Average Trading Volume: Up Days vs Down Days")
# plt.savefig(Save_Image_path / "Average_Trading_Volume.png", format="png")
plt.show()

# %% [markdown]
# Average trading volume on up days (approximately 2.0 million shares) is slightly higher than on down days (approximately 1.9 million shares) over the observed historical period. This indicates a modest difference in average trading activity between positive and negative return days.
#
# *Purpose*: The visualization helps determine whether market participants were more active during price increases or price decreases, providing insight into the dominant market pressure throughout the analysis period.

# %%
calculate_returns(df).head()

# %% [markdown]
# - Positive cumulative return indicates overall growth during the analysis period.
# - Negative cumulative return indicates an overall decline during the analysis period.
# - A value of zero indicates no net change in investment value.

# %% [markdown]
# Return metrics evaluate stock performance across different investment horizons. Together, these metrics help assess profitability and investment performance through time. `cumulative return` measures the total growth achieved over the entire investment period.

# %%
cumulative_return(df)

# %% [markdown]
# The stock recorded a cumulative price return of 15.34% over the observed historical period, indicating an overall appreciation in its closing price from the beginning to the end of the dataset.

# %% [markdown]
# *Mean Daily Return*: Mean return measures the average daily return and represents the central tendency of the return distribution.

# %%
mean_daily_return(df)

# %% [markdown]
# *Financial Interpretation*: The mean return provides an estimate of the stock's average daily performance. However, the means alone does not indicate the variability or risk associated with those returns.

# %% [markdown]
# Standard deviation measures how dispersed returns are around the mean return.
#
# *Interpretation*
#
# - Higher standard deviation indicates greater volatility in daily returns.
# - Lower standard deviation indicates more stable returns.
# - A value close to zero suggests returns remain close to their average value.

# %%
(calculate_moving_std(df)).head()

# %% [markdown]
# *Financial Interpretation*
#
# Higher standard deviation indicates greater uncertainty and risk, while lower standard deviation suggests more predictable stock performance.

# %%
plt.figure(figsize=(12, 8))

plt.plot(df["Date"], df["SD20"], label="SD20")
plt.plot(df["Date"], df["SD50"], label="SD50")
plt.plot(df["Date"], df["SD200"], label="SD200")
# plt.plot(df['Date'],df['Daily_Return'],label = 'Daily Return')

plt.xlabel("Timeline")
plt.ylabel("Standard Deviation of Daily Returns")
plt.title("Rolling Standard Deviation of Daily Returns")

plt.grid(True)
plt.legend()
# plt.savefig(Save_Image_path/'Rolling_Standard_Deviation_of_Daily_Returns.png',format = 'png')
plt.show()

# %% [markdown]
# *Observation from the graph*:
#
# The rolling standard deviation reveals changes in the stock's volatility across different time horizons.
#
# - *Short-term volatility (SD20)*: Exhibits considerable fluctuations, with sharp volatility(noise) spikes in mid-2025 and mid-2026. It also falls below 1.0 in late 2024, indicating a period of relatively low short-term volatility.
#
# - *Medium-term volatility (SD50)*: Displays smoother movements, capturing more sustained changes in volatility. Its increase to approximately 3.1 in mid-2026 suggests that elevated volatility extended beyond a short-lived fluctuation.
#
# - *Long-term volatility (SD200)*: Remains comparatively stable between approximately 1.6 and 2.3, providing a broader perspective on historical volatility.
#
# *Overall finding*: Short-term volatility experienced substantially greater fluctuations than long-term volatility, particularly in mid-2026. The divergence between SD20 and SD200 suggests a period of elevated recent risk relative to the stock's longer-term volatility baseline.

# %% [markdown]
# A histogram with a Kernel Density Estimation (KDE) curve is used to visualize the distribution of daily returns.
#
# - The histogram shows how frequently different return values occur.
# - The KDE curve provides a smooth approximation of the underlying distribution shape.

# %%
df["Daily_Return"].head()

# %% [markdown]
# Both Log and Percentage return calculate identically but the purposes are different such as:
#
# - *Additivity*: Log returns across consecutive periods can be added to calculate the total log return.
# - *Mathematical convenience*: They work particularly well in statistical and financial modelling.
# - *Comparability*: They express price changes proportionally rather than in absolute currency amounts.
#
# Please note that `Log Return` does not tell whether a stock is fundamentally good or bad investment.It measures the proportional change in its price.

# %%
log_returns(df).head().tail()

# %%
plt.rc("font", family="Tahoma")
plt.figure(figsize=(12, 8))


sns.kdeplot(
    data=df,
    x=df["Daily Log Return"],
    y=df["RVOL"],
    fill=True,
    color="crimson",
)

plt.axvline(0, color="black", linestyle="--", linewidth=1)

plt.axhline(1, color="black", linestyle="--", linewidth=1)

plt.title("Daily Log Return vs. Relative Volume (RVOL)")
plt.ylabel("Relative Volume")
plt.xlabel("Daily Log Return")
plt.grid(zorder=0, alpha=0.5)
# plt.savefig(Save_Image_path / "Daily_Log_Return_vs_Relative_Volume_(KDE).png")
plt.show()

# %% [markdown]
# KDE estimates where some observations will be concentrated around particular combinations of returns and RVOL (Relative Volume Analysis).
# - Darker or more concentrated regions indicate higher estimated density.
# - Lighter outer regions indicate lower estimated density.
#
# *Graph Explanation (Bivariate KDE)*:
#
# The darker the color the higher the density.
#
# The dashed lines divide the graph into 4 different quadrants:
# - I (right top) = High RVOL. price increased while trading activity was above average.
# - II (left top) = High RVOL. price decreased while trading activity was above average.
# - III (left bottom) = Low RVOL. price declines while trading activity was below average.
# - IV (right bottom) = Low RVOL. price increased while trading activity was below average.
#
# These regions helps to investigate whether price movements coincide with unusually high or low trading activity.
#
# 1. Y-axis (RVOL):
# - 0.5 = half the average volume
# - 1.0 = average volume
# - 2.0 = twice the average volume
#
# The dashed horizontal line at 1 separates below average and above average trading activity.
#
# 2. X-axis (Daily Log Return):
# - 0.00 = no price change.
# - +0.02 = approximately 2.02% gain.
# - -0.02 = approximately 1.98% loss.
#
# *Interpretation of the above graph*:
#
# 1. The highest density is near zero daily log return as the darkest region can be observed around coordinated `(x = 0.00, y = 0.7-0.9)`. Its financial interpretation can be many trading days can be observed with relatively modest price changes without unusual high trading activity.
# 2. Most of the density is below RVOL = 1 as it can be observed with darker regions sitting below the horizontal dashed line at RVOL = 1 which suggest that below average trading volume is common. However please note that the darkest represents highest density not necessarily it covers every observation.
# 3. High-volume observations are less concentrated as can be observed in the graph with lighter regions site above 1. It can be interpreted as high trading activity are less common than days with ordinary or below average activity.
# 4. The density is concentrated around zero returns on both sides as can be seen in the intersection of the dashes line. It cna be interpreted as there is no obvious directional relationship visible between higher RVOL and positive and negative returns.

# %%
plt.rc("font", family="Tahoma")
plt.figure(figsize=(12, 8))


sns.kdeplot(
    data=df,
    x=df["Monthly Log Return"],
    y=df["RVOL"],
    fill=True,
    color="crimson",
    legend=True,
)

plt.axvline(0, color="black", linestyle="--", linewidth=1)

plt.axhline(1, color="black", linestyle="--", linewidth=1)

plt.title("Monthly Log Return vs. Relative Volume (RVOL)")
plt.ylabel("Relative Volume")
plt.xlabel("Monthly Log Return")
plt.grid(zorder=0, alpha=0.5)
# plt.savefig(Save_Image_path / "Monthly_Log_Return_vs_Relative_Volume_(KDE).png")
plt.show()

# %% [markdown]
# Interesting observation can be seen between `Monthly KDE` and `Daily KDE`. Monthly KDE extends and more spread out because monthly returns measures price change across a month whereas daily returns measure changes across one trading day.Please note that this does not mean the stock has become volatile.

# %% [markdown]
# 1. *Graphical Interpretation*:
#    1. Broader Central Tendency can be observed as darker regions are more spread compared to `daily returns`. This suggests that most concentrations are assosiated with relatively modest monthly returns and RVOL around above its average reference level.(same as daily return with less spread)
#    2. The distribution extends considerably in both direction which suggests larger price movements become more visible over a month horizon.(same with daily return).
#    3. Isolated region around RVOL = 3: it represents a separate around negative monthly return around negative return. It is reflecting one or more unusual observation

# %%
df.query("`Monthly Log Return` > -0.1").head()

# %%
plt.figure(figsize=(12, 8))

plt.hist(df["Daily Log Return"], edgecolor="black", label="Daily log")

plt.xlabel("Return value")
plt.ylabel("Number of observation")
plt.title("Distribution of Daily Log Returns")
plt.legend()
plt.grid(axis="y")

plt.show()

# %% [markdown]
# *Graphical Interpretation*
#
# 1. Central Peak around 0.00: majority of `daily log returns` are concentrated around zero. This can be interpreted as The stock typical daily price is relatively small and large daily gain and losses occur less frequently.
# 2. Main Spread around -0.05 and +0.05: it represents daily returns between approximately -5% and +5% in log-return terms.It main concentration of observed returns that most observed daily movements occur within this range.
# 3. Extreme Tails (around -0.1 to +0.15): it represents extreme daily movements

# %%
plt.figure(figsize=(12, 8))

plt.hist(df["Daily Log Return"], edgecolor="black", label="Daily log")

sns.kdeplot(
    data=df,
    x=df["Daily Log Return"],
    y=df["RVOL"],
    fill=True,
    color="crimson",
)

plt.axvline(0, color="black", linestyle="--", linewidth=1)

plt.axhline(1, color="black", linestyle="--", linewidth=1)

plt.xlabel("Return value")
plt.ylabel("Number of observation")
plt.title("Histogram and KDE Plot")
plt.legend()
plt.grid(axis="y")

plt.show()

# %%
plt.figure(figsize=(12, 8))

sns.histplot(
    x=df["Daily Log Return"],
    bins=50,
    stat="density",
    element="step",
    fill=False,
)

sns.kdeplot(x=df["Daily Log Return"], color="red", linewidth=2)

plt.xlabel("Daily Log Return")
plt.ylabel("Probability Density")
plt.title("Distribution of Daily Log Returns")
plt.grid(axis="y", alpha=0.5)
# plt.savefig(Save_Image_path/'Distribution_of_Daily_return_KDEandHist.png')
plt.show()

# %% [markdown]
# A histogram with a Kernel Density Estimation (KDE) curve is used to visualize the distribution of daily returns.
#
# - The histogram shows how frequently different return values occur.
# - The KDE curve provides a smooth approximation of the underlying distribution shape.
#
# The histogram and KDE curve help evaluate:
#
# - The center of the distribution (Mean Return)
# - The spread of returns (Standard Deviation)
# - Distribution asymmetry (Skewness)
# - Presence of heavy tails and extreme observations (Kurtosis)
#
#
# *Interpretation*:
#
# - A narrow distribution indicates lower volatility.
# - A wide distribution indicates higher volatility.
# - A symmetric shape suggests low skewness.
# - A longer right tail suggests positive skewness.
# - A longer left tail suggests negative skewness.
# - Thick tails indicate a greater likelihood of extreme returns.
#
# *Financial Interpretation*
#
# The histogram and KDE curve provide insight into the risk and behavior of stock returns. Investors can assess whether returns are stable, highly volatile, symmetric, or prone to extreme gains and losses.

# %% [markdown]
# *Sample quantiles*: Your actual daily log returns, sorted from smallest to largest.They represent the actual sorted values observed in your collected dataset and usually sits at 'y axis' of the plot.

# %%
sorted_daily_log: pd.Series = (
    df["Daily Log Return"].dropna().sort_values(ascending=True)
)  # sample quantiles

sorted_daily_log.head()

# %% [markdown]
# *Theoretical Quantiles*: Expected values predicted by a mathematical distribution, which usually sit on the **x-axis** of a Q–Q plot.
#
# For $n$ observations, you first find the plotting probability for each rank using:
# $$p_i = \frac{i - 0.5}{n}$$
#
# Where:
# - $n$ = total number of observations
# - $i$ = rank of the observation, starting at 1
# - $p_i$ = cumulative probability associated with that rank
#
# Finally, plug $p_i$ into the inverse CDF ($F^{-1}(p_i)$) of your reference distribution to get the actual theoretical quantile.

# %%
"""plotting_probabilities = pd.Series()

for rank,value in enumerate(sorted_daily_log,start = 1):
    plotting_probabilities.loc[rank] = (rank-0.5)/ len(sorted_daily_log) # type: ignore
    
print(plotting_probabilities.head())
print(len(plotting_probabilities))"""

# updated with vectorization
rank = np.arange(1, len(sorted_daily_log) + 1)  # excludes the end value

plotting_probabilities = (rank - 0.5) / len(sorted_daily_log)

print(pd.Series(plotting_probabilities))
print(len(plotting_probabilities))

# %%
theoretical_quantiles = norm.ppf(plotting_probabilities)

# %% [markdown]
# Finally, plug $p_i$ into the inverse CDF ($F^{-1}(p_i)$) of your reference distribution to convert each probability into a theoretical quantile (e.g., a standard normal z-score).

# %% [markdown]
# | X-axis | Y-axis |
# | :--- | :--- |
# | Theoretical normal quantiles | Observed sample quantiles |

# %%
plt.figure(figsize=(12, 8))


plt.scatter(
    x=theoretical_quantiles,
    y=sorted_daily_log,  # sample quantiles
    c=sorted_daily_log,
    cmap="viridis",
    alpha=1,
)

plt.title("Q-Q Plot for Daily Log Return")

plt.xlabel("Theoretical Normal Quantiles")
plt.ylabel("Observed Sample Quantile")

plt.grid()
# plt.savefig(Save_Image_path/'QQ_Plot_for_Daily_Log_Return.png')

plt.show()

# %% [markdown]
# The Q-Q Plot is used to determine whether stock returns follow a normal distribution, which is a common assumption in many financial and risk models.
#
# *Graphical Interpretation*:
#
# - Most of the point in the middle follow a relatively straight pattern which suggests the central portion of daily log return of the current stock is approximately normal.
# - No noticeable deviation at the lower end including an observation around -0.1 which suggests unusually large negative returns compared with what a normal distribution would predict
# - The upper tail also deviates considerably, particularly the observation around +0.156 which suggests unusually large positive returns.
#
# Daily log returns appear approximately normal in the center of the distribution but exhibit noticeable tail deviations, indicating heavier tails than a normal distribution.
# Financially the stock carries significant tail and gap risk meaning violent single day price swings happen far more often than standard risk model prediction.

# %%
(daily_cumulative_return(df).head())

# %% [markdown]
# *The visualization of Cumulative Return against Close helps:*
#
# - Assess long-term stock performance.
# - Identify growth and decline periods.
# - Observe the effect of compounding.
# - Measure total wealth creation over time.

# %%
mean_close = df["Close"].mean()

plt.figure(figsize=(12, 8))


plt.subplot(2, 1, 1)
plt.plot(df["Date"], df["Close"], label="Close Price")
plt.title("Close Price Over Time")
plt.xlabel("TimeLine")
plt.ylabel("Close Price")
plt.axhline(mean_close, color="red", linestyle="--", alpha=0.6)

plt.legend()
plt.grid(alpha=1)

plt.subplot(2, 1, 2)
plt.plot(df["Date"], df["Cumulative_Return"], label="Cumulative Return")
plt.title("Cumulative Return Over Time")
plt.xlabel("TimeLine")
plt.ylabel("Cumulative Return")
plt.legend()
plt.grid(alpha=1)
plt.axhline(0, color="red", linestyle="--", alpha=0.6)

plt.subplots_adjust(hspace=0.3, top=0.90)
plt.suptitle("Close Price and Cumulative Return Comparison")
# plt.savefig(Save_Image_path / 'Close Price and Cumulative Return Comparison.png')
plt.show()


# %% [markdown]
# *Interpretation*:
#
# - Positive cumulative return indicates overall growth during the analysis period.
# - Negative cumulative return indicates an overall decline during the analysis period.
# - An upward trend indicates positive cumulative growth.
# - A downward trend indicates overall losses.
#
# *Financial Interpretation*:
#
# Cumulative return represents the total gain or loss achieved by an investor over the entire holding period and demonstrates how much an initial investment would have grown or declined.

# %%
cumulative_return(df)

# %% [markdown]
# **Compound Annual Growth Rate (CAGR)**: is the mean annual growth rate of an investment over a specified period longer than one year. It represents one of the smoothest ways to calculate and determine returns for anything that can rise or fall in value over time, assuming profits are reinvested at the end of each period.

# %% [markdown]
# CAGR considers only the beginning and ending values. It ignores volatility and the path taken between them.

# %%
cagr(df) * 100

# %% [markdown]
# *Interpretation*
#
# - Higher CAGR indicates stronger long-term growth than a chosen benchmark.
# - Lower CAGR indicates slower growth than a chosen benchmark.
# - Negative CAGR indicates annualized decline than a chosen benchmark.
#
# *Financial* *Interpretation*
#
# Unlike cumulative return, which measures total growth, CAGR provides an annualized growth rate, allowing performance comparisons across investments with different holding periods.

# %%
volatility(df)

# %%
calculate_rolling_volatility(df).head()

# %%
df[["Date", "Close", "VOL30", "VOL60", "VOL365"]].tail()

# %%
plt.figure(figsize=(12, 8))


plt.plot(df["Date"], df["VOL30"], label="Volatility 30")
plt.plot(df["Date"], df["VOL60"], label="Volatility 60")
plt.plot(df["Date"], df["VOL365"], label="Volatility 365")


plt.axhline(
    df["VOL60"].mean(), color="black", linestyle="--", label="Average Volatility"
)

plt.grid(True)
plt.xlabel("Timeline")
plt.ylabel("Daily Standard Deviation")
plt.title("Volatility Analysis")
# plt.savefig(Save_Image_path / 'Volatility_analysis_full.png')

plt.legend()
plt.show()


# %% [markdown]
# *Financial* *Interpretation*
# - Annualized volatility allows risk comparison across stocks and investment horizons.
#
# - Periods of high rolling volatility often correspond to uncertainty, market shocks, or earnings announcements.
#
# Graphical Interpretation of Chart:
# - Smoothing & Lag: Volatility smoothens as the rolling period increases (30d → 60d → 365d). The 365d line starts in 2023 due to its one-year data warm-up period.
# - Timeline & Peak: After a calm 2023–2024, fluctuations peaked in mid-2026 (~0.0375) due to sharp single-day outliers before dropping and stabilizing near the 0.019 average by late 2026.
# - Mean Reversion: Short-term spikes and dips consistently pull back toward the dashed historical average.
#
# Takeaway: High volatility means larger daily return swings (higher risk), while low volatility means calmer price action—neither indicates whether the stock will move up or down.
#
# Purpose : The chart highlights periods of elevated and reduced risk over time.

# %%
calculate_mdd(df) * 100

# %%
drawdown_series(df).head()

# %% [markdown]
# Drawdown analysis measures the decline of a stock from its previous peak.
#
# *Financial Interpretation*: Drawdown measures realized downside risk experienced by investors

plt.figure(figsize=(12, 8))

plt.plot(df["Date"], df["Drawdown"], label="Drawdown")

plt.axhline(0, color="black", linestyle="--", linewidth=1)
# plt.axhline(df['VOL60'].mean(),color='black', linestyle='--', label='Average Volatility')

plt.grid(True)
plt.xlabel("Timeline")
plt.ylabel("Drawdown")
plt.title("Drawdown Analysis")
# plt.savefig(Save_Image_path / 'Drawdown_analysis_full.png')
plt.legend()
plt.show()


# %% [markdown]
# *Graphical Interpretation*:
# - 2021–2022: The stock experienced a substantial decline, reaching roughly -31%.
# - 2023: Another major drawdown, reaching approximately -37%.
# - 2024: Several recoveries and renewed declines, with drawdowns reaching around -22%.
# - 2025: A major drawdown again, reaching approximately -38%.
# - 2026: The stock recovered substantially, approaching its previous peak, although the final observation appears to remain below it.

# %%
recovery_time(df)
