# SentinX: data, methods and results

Draft material for the report. All numbers come from `model/artifacts/metrics.json` and `data/processed/`.

## 1. What the system predicts

For each country, SentinX estimates the chance of an economic disruption **in the following year**, from public data.
The current forecasts use 2025 data and are for 2026. There are 168 countries with a forecast, 29 of them on alert.

We use macroeconomic disruption as a **proxy** for supply-chain disruption. There is no public worldwide record of
supply-chain failures by country and year, while growth collapses and high inflation are measured everywhere and
directly affect production, prices and trade.

## 2. Datasets

| Dataset | What we use | How we got it | Years |
|---|---|---|---|
| World Bank WDI | GDP growth, inflation, trade, exports, manufacturing, FDI, GDP per capita, unemployment, population | DataBank export + World Bank API | 2010-2025 |
| ACLED | Demonstrations, political violence, fatalities | UN Humanitarian Data Exchange (monthly, worldwide) | 2010-2025, coverage grows over time |
| World Bank WGI | Political stability, government effectiveness, rule of law | World Bank API | 2009-2025 |
| FAO | Food production index, undernourishment | World Bank API | 2009-2024 |
| UN trade data (via WDI) | Food share of imports | World Bank API | 2009-2025 |
| IMF World Economic Outlook / World Bank | Government debt, current account; fills gaps in inflation and growth | MetricsHour compilation | 2009-2025 |

**Check on the ACLED source.** We compared the worldwide file with the Asia-Pacific file downloaded directly from ACLED,
over 257 country-years. Rank correlations are 0.99 (demonstrations), 0.98 (violence) and 0.995 (fatalities).

### Cleaning rules

1. Everything is joined on ISO-3 country code and year. Regional totals such as "World" are removed.
2. Countries under 500,000 people are removed, because their statistics swing too much.
3. A country-year needs both GDP growth and inflation. Blank World Bank values are filled with the IMF figure
   (117 inflation and 32 growth values out of 2,702 rows). If neither source has it, the country gets no score.
4. Years before ACLED covered a country stay blank. They are not counted as zero events.
5. Governance and food data are published late, so each row uses the previous year's value.

Result: 170 countries, 2,702 country-years, 2,362 with a known outcome.

## 3. How each number is calculated

**Disruption label (what the model learns).** Year *t+1* counts as a disruption if at least one is true:

- GDP growth in *t+1* is more than **3 percentage points below** the average of years *t-2, t-1, t*
- inflation in *t+1* is above **10%**

*Example, Sri Lanka 2022.* Growth in 2019-2021 was -0.22, -4.62 and 4.21, an average of -0.21. Growth in 2022 was -7.35,
so the shortfall is -0.21 - (-7.35) = **7.14 points**, above 3. Inflation was 49.7%, above 10%. Label = 1.

The 3-point and 10% cut-offs are our design choices, not official definitions.

**Features (28).** Main formulas:

| Feature | Formula |
|---|---|
| Events per million | events / population x 1,000,000 |
| Year-over-year change | (this year - last year) / (last year + 1) |
| 3-year volatility | standard deviation of the last 3 years |
| Previous-year value (lag) | the same indicator one year earlier |
| Log GDP per capita | natural log of GDP per capita |

**Fragility score** = 100 x the model's probability of a disruption next year.

**Alert** = score of 34.9 or higher. This cut-off gave the best F1 on the validation years.

## 4. Algorithms

- **Naive rule (benchmark):** rank countries by current inflation. A useful model has to add something to this.
- **Logistic regression:** a weighted sum of the features turned into a probability. Simple linear baseline.
- **Random forest:** the average of 300 decision trees, each built on a random sample of the data.
- **XGBoost (used by the system):** 200 small trees (depth 3) built one after another, each correcting the errors of the
  ones before it. It captures combinations of factors and handles blank values. It was our planned model from the start.
  On validation the three trained models were close (averages: logistic 0.783, XGBoost 0.775, random forest 0.759).
- **SHAP (explanations):** splits each prediction into the contribution of each feature. The contributions add up exactly.

*Example, Bolivia's forecast for 2026.* Starting point -1.19, plus all feature contributions +3.12, gives 1.93. Converting
log-odds to a probability: 1 / (1 + e^-1.93) = 0.87, a score of **87**. Inflation of 19.5% contributes +2.43 of that.

## 5. How we tested it

Splits follow time, never random, so the model is not tested on a year it learned from.

| Set | Feature years | Rows | Purpose |
|---|---|---|---|
| Train | 2011-2018 | 1,354 | Learn |
| Excluded | 2019 | 168 | The outcome year is 2020. COVID made 90% of countries a "disruption" |
| Validation | 2020-2021 | 336 | Choose the alert cut-off |
| Test | 2022-2024 | 504 | Final evaluation, after refitting on train + validation |

**Why COVID is excluded.** Our first prototype (Asia-Pacific only) kept it: 18 of its 26 training disruptions were the 2020
shock, so it mostly learned "COVID happened", and its validation ROC-AUC was 0.41, worse than a coin flip. With COVID kept
in the current model, test ROC-AUC drops from 0.838 to 0.812 and precision from 0.44 to 0.33.

## 6. Results (test years)

ROC-AUC is the chance that a disrupted country is ranked above a non-disrupted one: 0.5 is a coin flip, 1.0 is perfect.

| Model | ROC-AUC (95% interval) | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Naive: current inflation | 0.800 (0.730-0.856) | 0.731 | 0.42 | 0.76 | 0.54 |
| Logistic regression | 0.833 (0.783-0.872) | 0.677 | 0.37 | 0.95 | 0.53 |
| Random forest | 0.850 (0.798-0.892) | 0.735 | 0.51 | 0.80 | 0.62 |
| **XGBoost (used)** | **0.838 (0.788-0.877)** | 0.700 | 0.44 | 0.80 | 0.57 |

In plain words: XGBoost caught 106 of 132 disruptions (80%), and 44% of its alerts were correct.

**Stability.** XGBoost uses some randomness, so we repeated it with 20 random seeds. Test ROC-AUC stayed between 0.830 and
0.846 (average 0.839). Precision (0.37-0.53) and recall (0.72-0.96) vary more, because the alert cut-off moves.

**Where the model adds value** (ROC-AUC on the same test rows):

| Question | Naive | XGBoost | Difference (95% interval) |
|---|---|---|---|
| All disruptions | 0.800 | 0.838 | +0.037 (-0.001 to +0.083) |
| Countries with inflation still at or below 10% | 0.546 | 0.713 | **+0.167 (+0.069 to +0.261)** |
| Growth collapses only | 0.536 | 0.666 | **+0.131 (+0.071 to +0.200)** |
| High inflation only | 0.953 | 0.912 | -0.041 (-0.064 to -0.019) |

High inflation tends to continue, so a simple rule predicts it very well. The model is useful for the harder case:
spotting trouble in countries that still look stable.

**Does each dataset help?** (XGBoost, datasets added one at a time, average of 20 seeds)

| Data used | Validation ROC-AUC | Test ROC-AUC |
|---|---|---|
| Economy | 0.768 | 0.834 |
| + debt and current account | 0.788 | 0.832 |
| + governance | 0.789 | 0.845 |
| + food | 0.782 | 0.844 |
| + unrest (full model) | 0.775 | 0.839 |

Economic data does most of the work. Debt and governance add a little. Food and unrest data did not improve the result.
One likely reason for unrest is that ACLED covered only about 60-75 countries before 2018.

**Tried and not adopted: foreign reserves, import cover and external debt.** We decided in advance to keep them only if they
helped in both 2014-2018 and 2020-2021. They helped in 2020-2021 (ROC-AUC +0.016) but not in 2014-2018 (-0.001). Import
cover is also missing for about half of the countries in 2025.

## 7. Limitations

- **Proxy target:** we predict macroeconomic disruption, not observed supply-chain failures.
- **More than half of alerts are false alarms.** An alert means "look closer", not "a crisis is coming".
- **Mid-range scores run high.** In the year-by-year backtest for 2022-2024, countries scored 50-70 were disrupted 22% of
  the time. Low scores (under 30) and very high ones (over 90) matched reality well.
- **Sudden crises are missed.** Sri Lanka scored only 8 for 2022, the year its economy collapsed.
- **Revised data:** we use today's revised statistics, not what was published at the time, so real-time accuracy would be
  somewhat lower. Full 2025 data only became available during 2026.
- **The test set was run more than once.** An early run gave the USA an 86% risk because its 2025 inflation was blank. We
  fixed the gap-filling, made the logistic baseline robust to hyperinflation, and re-ran. Tree-model settings were not
  changed in response to test results.
- **One-year forecasts only.** The two-year forecast is not built yet.

## 8. Questions to be ready for

- **Why XGBoost if random forest scored higher on the test?** XGBoost was our planned model, chosen before testing.
  Switching afterwards would be picking a winner with the answers in hand. The gap (0.850 vs 0.838) is small next to the uncertainty.
- **Why not a random train/test split?** It would let the model learn from 2023 to "predict" 2022.
- **Isn't it just predicting inflation?** Partly, and we measured it (section 6). Where inflation is still low, the naive
  rule is near a coin flip (0.55) and the model reaches 0.71.
- **Why is North Korea missing?** It has no published growth or inflation data, so any score would be invented.

## Sources

- World Bank, World Development Indicators and Worldwide Governance Indicators: https://data.worldbank.org
- ACLED, https://acleddata.com, via HDX: https://data.humdata.org/dataset/hdx-hapi-conflict-event (ACLED terms of use and attribution apply)
- FAO food series, via World Development Indicators
- IMF World Economic Outlook, via MetricsHour: https://metricshour.com
