# Data sources

Every dataset SentinX uses, where it came from, and a reference ready to paste into the report.
How the data is cleaned and combined is in [METHODS.md](METHODS.md).

## Summary

| # | Dataset | Used for | Retrieved | License | File in repo (`data/processed/`) |
|---|---|---|---|---|---|
| 1 | World Development Indicators (World Bank) | Economy, population, food | Export 15 Oct 2026; API 7 Dec 2026 | CC BY 4.0 | `wdi_country_year.csv`, `extra_country_year.csv` |
| 2 | Worldwide Governance Indicators (World Bank) | Governance | API 7 Dec 2026 | CC BY 4.0 | `extra_country_year.csv` |
| 3 | MetricsHour compilation (IMF and World Bank figures) | Debt, current account, filling gaps in growth and inflation | Downloaded 15 Oct 2026 | CC BY 4.0 | `extra_country_year.csv` |
| 4 | ACLED, via the UN Humanitarian Data Exchange | Demonstrations, political violence, fatalities | 7 Dec 2026 | **ACLED terms, see the warning below** | `acled_global_country_year.csv` |
| 5 | ACLED Asia-Pacific file | First prototype; cross-check of #4 | 15 Oct 2026 | **ACLED terms** | `acled_country_year.csv` |

## References (APA style)

1. World Bank. (2026). *World Development Indicators* [Data set]. Retrieved December 7, 2026, from https://databank.worldbank.org/source/world-development-indicators
2. World Bank. (2026). *Worldwide Governance Indicators, 2026 Update* [Data set]. Retrieved December 7, 2026, from https://www.govindicators.org
3. MetricsHour. (2026). *Global country economic & demographic indicators (2000-2031F), 236 countries* [Data set]. Compiled from World Bank, IMF and other sources. Retrieved October 15, 2026, from https://metricshour.com
4. Raleigh, C., Kishi, R., & Linke, A. (2023). Political instability patterns are obscured by conflict dataset scope conditions, sources, and coding choices. *Humanities and Social Sciences Communications*. https://doi.org/10.1057/s41599-023-01559-4
5. Armed Conflict Location & Event Data (ACLED). (2026). *HDX HAPI - Coordination & context: Conflict events* [Data set]. Humanitarian Data Exchange. Retrieved December 7, 2026, from https://data.humdata.org/dataset/hdx-hapi-conflict-event

ACLED requires reference 4 whenever its data is used in a paper. It also wants the access date and how the data was changed:
"ACLED monthly counts, accessed 7 December 2026, summed to country-year totals and divided by population."

In-text: (World Bank, 2026), (MetricsHour, 2026), (Raleigh et al., 2023).

## Every indicator

World Bank series can be opened at `https://data.worldbank.org/indicator/<code>`.

| Indicator | Series code | Original producer |
|---|---|---|
| GDP growth | NY.GDP.MKTP.KD.ZG | National statistics offices, OECD, World Bank |
| Inflation | FP.CPI.TOTL.ZG | IMF International Financial Statistics |
| Trade, % of GDP | NE.TRD.GNFS.ZS | National statistics offices, OECD, World Bank |
| Export growth | NE.EXP.GNFS.KD.ZG | National statistics offices, OECD, World Bank |
| Manufacturing, % of GDP | NV.IND.MANF.ZS | National statistics offices, World Bank |
| Foreign direct investment, % of GDP | BX.KLT.DINV.WD.GD.ZS | IMF, World Bank, OECD |
| GDP per capita, US$ | NY.GDP.PCAP.CD | National statistics offices, OECD, World Bank |
| Population | SP.POP.TOTL | UN Population Division, national statistics offices |
| Unemployment | SL.UEM.TOTL.ZS | International Labour Organization (modelled estimate) |
| Food production index | AG.PRD.FOOD.XD | FAO |
| Undernourishment | SN.ITK.DEFC.ZS | FAO |
| Food share of imports | TM.VAL.FOOD.ZS.UN | UN Comtrade |
| Political stability | GOV_WGI_PV.EST (WGI database) | World Bank WGI |
| Government effectiveness | GOV_WGI_GE.EST (WGI database) | World Bank WGI |
| Rule of law | GOV_WGI_RL.EST (WGI database) | World Bank WGI |
| Government debt, % of GDP | `government_debt_gdp_pct` (MetricsHour) | IMF World Economic Outlook, World Bank |
| Current account, % of GDP | `current_account_gdp_pct` (MetricsHour) | IMF World Economic Outlook, World Bank |
| Gap-fills for inflation and growth | `inflation_pct`, `gdp_growth_pct` (MetricsHour) | IMF World Economic Outlook, World Bank |
| Demonstrations, political violence, fatalities | `demonstration`, `political_violence` (HDX) | ACLED |

Foreign reserves, imports, GDP in US$ and external debt (also MetricsHour) were tested but are not in the model.

## Warning: ACLED terms of use

Read on 7 December 2026 at https://acleddata.com/eula and https://acleddata.com/contentusage:

- Using ACLED data to train or test **any machine learning model** needs ACLED's written consent. The terms say this applies
  "regardless of whether such use is commercial, academic, or experimental in nature."
- Published material must be "transformative", so the original data cannot be recreated from it. The terms do not say
  whether country-year totals qualify.
- Charts that use ACLED data must credit ACLED on the chart itself.

**Status: unresolved.** The current model is trained on ACLED features.
