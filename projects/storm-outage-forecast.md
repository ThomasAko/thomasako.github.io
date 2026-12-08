# Storm outage forecasting and crew allocation

[![Repository](https://img.shields.io/badge/GitHub-Repository-181717?logo=github&logoColor=white&style=for-the-badge)](https://github.com/ThomasAko/grid-storm-outage-forecast)

**Tomorrow's storm: how bad will it be in each county, and where should a limited pool of repair crews go today?**

```{image} ../_static/figs/storm/pipeline.png
:alt: Pipeline from outage records and weather forecasts, through cleaning and features, to a severity forecast and a crew allocation
:width: 720px
:align: center
```

## Why it matters

When a hurricane or a derecho is on the way, utilities and their mutual-assistance partners decide the afternoon before where to pre-stage line crews. Crews are expensive, there are only so many of them, and a crew staged in the wrong county is a crew missing from the right one. Utilities make that call with meteorologists, vendor forecasts and experience; the simplest version is a rule of thumb: send crews where the forecast wind is strongest. That rule is the baseline here.

I framed this the way a consulting engagement would. The client is a regional mutual-assistance group sharing a fixed pool of crews. The business question is how many crews to send to each county tomorrow, and what a better forecast is worth in dollars compared with a simple wind-threshold rule.

## The data science problem

The business question becomes three linked models:

- **Severity:** for every county and every day, the probability that peak customers out reach 1,000, 5,000, 25,000 or 100,000. I built this from four binary gradient-boosted classifiers, forced to be consistent with each other (P(≥ 25k) can never exceed P(≥ 5k)).
- **Size:** the expected customer-hours of interruption, from a hurdle model: will there be an event, and if so how large, with a smearing correction for the log scale.
- **Decision:** an optimiser that spreads each region's daily crew budget across its counties to maximise the customer-hours avoided, minus crew cost. Returns per crew diminish within a county, so a greedy allocation is exactly optimal.

Everything is forecast **the day before**, using only what a planner would have at that time.

## Data: the real day-ahead forecasts, not hindsight weather

- **Outages:** DOE/ORNL EAGLE-I, customers out in every monitored US county every 15 minutes. I cleaned collection gaps and implausible readings, then aggregated to county-days.
- **Weather forecasts:** NOAA's archived **HRRR** model runs, stored on AWS Open Data as GRIB2 files. I read only the fields I need (gusts, wind, rain, freezing rain, snow, storm rotation) with HTTP byte-range requests, using each file's index. Each 3 km grid point is then mapped to its county. Using the forecast a planner actually had, rather than the weather that happened, is what makes the evaluation honest.
- **Supporting data:** NOAA GHCN-Daily station observations (lagged, so nothing leaks from the forecast day) and Census county boundaries.

All of it is processed in **PySpark**, stored as **Delta** tables in bronze, silver and gold layers, and analysed in **SQL**.

## Engineering: built the way a client would run it

The same codebase deploys two ways:

- **Databricks:** an Asset Bundle defines a nine-step serverless job. Tables live in Unity Catalog, and the models are registered in the Unity Catalog model registry through MLflow. The headline analyses are published as Databricks SQL views, and a what-if notebook re-runs the allocation with a client's own costs.
- **AWS:** Terraform provisions Glue jobs, Step Functions, Athena, and a small Lambda API that returns tomorrow's ranked watch list.

Both runs below are on Databricks Free Edition, so the forecast uses every third forecast hour to stay within its compute limits.

## Results

I ran it twice. Version 1 was a quick demo: one year of training (2023), tested on the second half of 2024. It ranked risk well but badly underestimated the size of hurricanes, which made sense once I saw that 2023 had no storm of that scale to learn from. Version 2 trains on **2020-2022** (including Hurricanes Laura, Ida and Ian), validates on 2023 and is tested once on **all of 2024**.

### The forecast ranks risk far better than simple rules

```{image} ../_static/figs/storm/pr_auc_v2.png
:alt: PR-AUC by severity level for the model, county history and forecast peak gust, with the base rate
:width: 620px
:align: center
```

| Method | Minor+ (≥ 1k out) | Moderate+ (≥ 5k) | Major+ (≥ 25k) | Severe (≥ 100k) |
|---|---|---|---|---|
| **Model (HRRR forecast + history)** | **0.384** | **0.200** | **0.148** | **0.185** |
| County history | 0.185 | 0.053 | 0.014 | 0.004 |
| Forecast peak gust | 0.079 | 0.022 | 0.009 | 0.005 |
| Base rate (random ranking) | 0.045 | 0.0065 | 0.0007 | 0.0001 |

The model beats both rules of thumb at every severity level, and the gap is widest for the rare, damaging events that matter most for staging crews. The 1% of county-days the model rates riskiest hold **46%** of all customer-hours of interruption in 2024, against 21% for county history and 14% for the gust ranking. Severe county-days are rare, about one in ten thousand, so the last column rests on few events.

### What is the forecast worth?

```{image} ../_static/figs/storm/allocation_value_v2.png
:alt: Net value of crew pre-staging in 2024 for perfect foresight, the model, no pre-staging, the gust rule and county history
:width: 620px
:align: center
```

With 100 crews per Census division per day:

- The model's allocation is the **only policy that beats staging nothing** over the year (+\$14.4 M). The gust rule, with its threshold tuned on 2023, loses \$266 M, because it sends crews to many windy counties that never lose power.
- The model beats the gust rule in **all 72** cost scenarios I tested, varying the crew budget, crew cost, value per customer-hour and achievable speed-up. That claim does not hinge on my assumptions; whether staging pays at all does. The model beats staging nothing in 40 of the 72 scenarios, mostly where an hour without power is worth a lot relative to a crew-day.
- It still captures only **2%** of the \$604 M that perfect foresight shows is available. False alarms on ordinary days cancel most of what it earns during storms.

### Hurricane replays

```{image} ../_static/figs/storm/storm_replays_v2.png
:alt: Net value of crew pre-staging during Ida, Ian, Beryl, Helene and Milton for perfect foresight, the model and the gust rule
:width: 620px
:align: center
```

All five replays are out of sample. Ida and Ian fall in the training years, so for those I retrained the model without the storm's year. On four of the five storms the model's allocation is worth more than the gust rule's, and on Beryl they are level. It captures from 23% (Ida) to 81% (Milton) of the perfect-foresight value.

The gust rule often names more of the twenty worst-hit counties (Ida, Ian, Milton), but it spreads crews across many counties that stay up, while the model sends crews in proportion to expected damage. Helene is the hard case: its worst damage was far inland, and every method missed most of those counties.

### From version 1 to version 2

| Measure | Version 1 | Version 2 |
|---|---|---|
| Training data | 2023 | 2020-2022 |
| PR-AUC, Major+ / Severe | 0.037 / 0.014 | 0.148 / 0.185 |
| Customer-hours in the model's riskiest 1% of county-days | 34% | 46% |
| Predicted / actual customer-hours over the test period | 0.31 | 0.51 |
| Model's net value, share of perfect foresight | −3% | +2% |

More storm years in training mainly improved the rare, high-severity end, which is where the money is. The test periods differ (half a year against a full year), so compare the shares rather than the dollar totals.

## Limitations and next steps

- **Illustrative costs.** The dollar values assume \$15,000 per crew-day, \$10 per customer-hour avoided, up to 5,000 customer-hours avoided per staged crew, and at most 30% of a county's customer-hours avoidable. They are plausible, not utility data. The what-if notebook re-runs everything with a client's own figures.
- **False alarms.** The next step is to stage crews only above a minimum forecast probability, tuned on validation, so ordinary windy days stop costing money.
- **Storm size.** Totals are still underestimated by about half. A separate model for tropical-storm days, with features from the National Hurricane Center's forecast track, is the obvious next model.
- **Inland flooding.** Helene shows the gap: multi-day rainfall totals and terrain should help.
- **Scale.** Both runs use every third forecast hour on a free workspace. The pipeline is built for the full August 2018-2024 window with every hour.
- **County level.** A utility would run this at service-centre or feeder level, with vegetation and asset-age data I don't have.

**Tools:** PySpark, Spark ML, SQL, Delta Lake, MLflow, Databricks (Asset Bundles, Unity Catalog, serverless jobs), AWS (Glue, Athena, Step Functions, Lambda, S3), Terraform, pygrib, shapely

**Code:** [github.com/ThomasAko/grid-storm-outage-forecast](https://github.com/ThomasAko/grid-storm-outage-forecast)

**Data credits:** EAGLE-I (US DOE / Oak Ridge National Laboratory), NOAA HRRR via the NOAA Open Data Dissemination program on AWS, NOAA GHCN-Daily, US Census Bureau.
