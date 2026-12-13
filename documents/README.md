# Quantitative Stock Analysis

A Python-based exploration of historical stock prices, trading activity, return distributions, and downside risk using OHLCV (Open, High, Low, Close, Volume) data.

This repository began as **Stock Price Prediction - LSTM** and evolved into a broader quantitative stock analysis project. Its focus is on understanding historical market behavior through reusable calculations, statistical analysis, and visualizations rather than making investment recommendations.

## At a glance

- **Data:** 32 historical OHLCV datasets collected (12 sector-based selections and 20 additional tickers).
- **Analysis completed:** **Only the first selected stock** has been analyzed in depth so far. All charts and findings below relate to that one stock, **not all 32 datasets**.
- **Methods:** Moving averages, RVOL, return distributions, rolling volatility, and drawdown analysis.
- **Tools:** Python, pandas, NumPy, Matplotlib, Seaborn, and yfinance.
- **Design:** Reusable quantitative calculations separated from exploratory visualizations and interpretation.

## Project objectives

- Examine short-, medium-, and long-term price trends.
- Identify unusually high trading activity and compare it with daily returns.
- Measure historical performance using returns, cumulative returns, and CAGR.
- Investigate the distribution of returns and departures from normality.
- Assess historical risk using rolling volatility, maximum drawdown, and recovery time.
- Develop reusable calculations that can be applied to OHLCV datasets with the required columns.

## Data sources and workflow

Company symbols were obtained from a **Nasdaq screener CSV** (`nasdaq_screener_1793773127340.csv`). Historical OHLCV data was downloaded with **yfinance**. The project collected **32 datasets**: 12 sector-based selections and 20 additional ticker datasets from the screener. The sector-based selection used random sampling; the 20-ticker selection should not be assumed to represent the overall market.

The workflow follows four stages:

1. **Data understanding and collection:** Inspect screener data, extract symbols and company names, and download OHLCV histories.
2. **Data validation and standardization:** Profile datasets, check required columns and data types, inspect missing and duplicate values, validate dates, and save processed data.
3. **Quantitative calculations:** Compute price, volume, performance, and risk metrics using reusable functions.
4. **Exploratory data analysis (EDA):** Visualize the metrics and interpret historical patterns and limitations.

## Selected analytical findings

**Scope:** The EDA and figures below cover only the first selected stock. The other collected datasets have not yet been fully analyzed.

The following figures illustrate analyses performed on that stock. Findings describe the **historical sample**, not future forecasts. Exact values should be checked against the notebook outputs when updating the data.

### 1. Price trends and moving averages

![Closing price and 20-, 50-, and 200-day moving averages](assets/moving_averages.png)

The closing price fluctuated considerably during the study period, including notable declines around late 2023 and early 2025. It subsequently climbed sharply in late 2026. At the end of the displayed period, the closing price was above MA20, MA50, and MA200, with **MA20 > MA50 > MA200**.

**Business relevance:** Moving averages help analysts compare recent prices with longer-term trends and investigate potential changes in trend direction. They are lagging indicators and do not independently predict future prices.

### 2. Golden Cross and Death Cross

![50-day and 200-day moving averages](assets/crossovers.png)

A **Golden Cross** occurs when MA50 crosses *above* MA200; a **Death Cross** occurs when MA50 crosses *below* MA200. By late 2026, MA50 remained above MA200, indicating that the shorter-term average was stronger than the longer-term average.

**Business relevance:** Crossovers can draw attention to changes in historical trend conditions. They should be interpreted alongside price action and other evidence, because frequent or delayed signals can be misleading.

### 3. Relative volume (RVOL)

![Relative volume with reference thresholds](assets/relative_volume.png)

RVOL compares daily volume with its 20-observation rolling average (ADV20). In the analyzed sample, **28 observations exceeded RVOL 2**, including **4 that exceeded RVOL 3**. These extreme observations are a subset of the 28, not additional days.

**Business relevance:** Unusual volume can help identify dates worth investigating alongside returns, earnings announcements, or market events. Volume alone cannot reveal whether sentiment was bullish or bearish or identify who traded.

### 4. Daily log returns versus RVOL: bivariate KDE

![Bivariate kernel density estimate of daily log returns and relative volume](assets/returns_rvol_kde.png)

The highest estimated density is near **zero daily log return** and **RVOL of approximately 0.7–0.9**. The denser region spans small positive and negative returns, while combinations involving much higher RVOL are less concentrated.

**Business relevance:** This plot provides an exploratory view of which combinations of return and trading activity are typical. Density contours do not establish causation, correlation strength, or the direction of future returns.

### 5. Maximum drawdown

![Historical drawdown from prior closing-price peaks](assets/drawdown.png)

The stock experienced several substantial declines from earlier closing-price peaks. The deepest displayed drawdown occurred around **early 2025**, at approximately **38%** below the previous peak. Drawdown returned close to zero on some dates toward late 2026, indicating recovery to or near prior closing-price highs.

**Business relevance:** Drawdown quantifies historical downside exposure and helps compare how severe past declines were. Recovery time adds context about the duration of a decline, but neither measure predicts future losses.

### 6. Q-Q plot of daily log returns

![Q-Q plot comparing observed daily log returns with normal theoretical quantiles](assets/qq_plot.png)

The central observations follow an approximately straight pattern, while both tails show deviations, including unusually large positive and negative returns. This suggests that a normal distribution may not adequately capture the sample's extreme observations.

**Business relevance:** Examining return distributions helps assess assumptions used in statistical risk models. A Q-Q plot offers visual evidence of departures from normality, but does not quantify tail-event probabilities by itself.

### 7. Rolling volatility

![Rolling standard deviation over 30, 60, and 365 observations](assets/rolling_volatility.png)

The analysis compares **30-, 60-, and 365-observation rolling standard deviations of daily returns**. The 30-observation estimate peaked at approximately **3.75% in mid-2026**, compared with a historical reference level near **1.9%**. Longer windows produced smoother, slower-moving estimates. Short-term volatility subsequently declined toward the reference level.

**Business relevance:** Rolling volatility helps monitor changes in historical return variability and compare recent conditions with longer-term patterns. The chart shows **daily** volatility, not annualized volatility, and does not indicate the direction of price movement.

## Project structure

| Location | Purpose |
| --- | --- |
| `documents/` | Project planning, business questions, and methodology. |
| `notebooks/` | Interactive data understanding, validation, quantitative analysis, and EDA notebooks. |
| `src/` | Reusable Python calculation and validation modules. |
| `outputs/visualization/` | Exported charts and visualizations. |
| `requirements.txt` | Project Python dependencies. |
| `LICENSE` | Repository license. |
| `.gitignore` / `.gitattributes` | Git configuration. |

The data collection and processing workflow also uses raw and processed data locations. These may be local and are not necessarily committed to the repository.

## Notebooks and reusable calculations

- **Data Understanding:** Reads the Nasdaq screener, inspects ticker information, and retrieves historical OHLCV data using yfinance.
- **Data Validation:** Provides profiling, required-column and type checks, date handling, missing-value inspection, and a standardization workflow.
- **Quantitative Analysis:** Implements reusable moving averages, ADV/RVOL, returns, correlation, rolling standard deviation, volatility, cumulative returns, CAGR, drawdown, and recovery-time calculations.
- **Exploratory Data Analysis:** Uses these calculations to produce visualizations and interpret price behavior, trading activity, return distributions, and historical risk.

The quantitative functions are intended to work across OHLCV datasets when their expected columns and data structures are available. The project separates metric computation from charting and interpretation, with more detailed methodology and observations retained in the notebooks. **Black** and **Ruff** were used for code formatting and linting.

## Getting started

### 1. Clone the repository

Open a terminal and run:

```bash
git clone https://github.com/aamir-abbas224/Quant-Stock-Analysis.git
cd Quant-Stock-Analysis
```

Alternatively, use **Code → Download ZIP** on GitHub and extract the downloaded archive.

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

This installs the Python packages specified in `requirements.txt`. Use a Python version compatible with those dependencies.

### 4. Explore the notebooks

Launch Jupyter if it is installed in your environment:

```bash
jupyter lab
```

Open the notebooks in `notebooks/`, beginning with data understanding and validation, followed by quantitative calculations and EDA. The EDA uses the reusable functions in `src/`.

**Note:** Historical downloads require an internet connection and are subject to yfinance availability and rate limits. If raw or processed datasets are not included in the repository, you may need to obtain them and adjust local file paths before running the notebooks. The current EDA covers one selected stock, not all 32 collected datasets.

## Future work

These are potential extensions, **not implemented features**:

- **Testing:** Add focused pytest tests for key calculations and validation behavior.
- **Interactive dashboard:** Explore a Streamlit interface for selecting stocks, displaying metrics, and viewing EDA charts.
- **Machine learning:** Experiment with predictive models using historical data and engineered financial features, with careful time-series validation.
- **AI-assisted summaries (exploratory):** Investigate generating plain-language summaries from computed metrics and chart data. A more autonomous AI agent would be considered only if a clear need emerges.

## Limitations and disclaimer

The analysis is based on historical observations and a selected set of datasets. Technical indicators, distributional assumptions, and risk measures have limitations and should not be interpreted as forecasts. Some conclusions require confirmation using additional data, statistical tests, or external event information.

**This repository is for educational and research purposes only.** It does not provide financial or investment advice or guarantee financial outcomes. Past performance does not guarantee future results.
