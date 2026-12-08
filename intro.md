# Thomas Ako, Ph.D.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/thomas8ako5/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?logo=github&logoColor=white)](https://github.com/ThomasAko)
[![Google Scholar](https://img.shields.io/badge/Google%20Scholar-4285F4?logo=googlescholar&logoColor=white)](https://scholar.google.com/citations?user=1bh6tdIAAAAJ&hl=en&authuser=1)
[![CV](https://img.shields.io/badge/CV-PDF-555555)](cv.md)

```{image} profile_pic.jpeg
:alt: Thomas Ako
:width: 200px
:align: right
```

**Physics-informed machine learning for batteries and other physical systems**

Welcome! I am a physicist and electrical engineer turned data scientist. If it produces a signal, I can model it: battery cycling, sensor telemetry, weather forecasts, outage records, patent filings or transactions. I take messy data, find what in it actually carries information, turn it into models and decisions a business can act on. Most recently I spent a year in the Data Science and Learning division at [Argonne National Laboratory](https://www.anl.gov), building AI/ML models for lithium-ion battery diagnostics and prognostics. I hold a Ph.D. in Electrical Engineering from [Ghent University](https://www.ugent.be/en), an M.Sc. in Electrical Engineering from [KTH Royal Institute of Technology](https://www.kth.se/en) in Stockholm and an M.S. in Data Science from [Lewis University](https://www.lewisu.edu)(2026).

My path after the Ph.D. has been a bit unusual. After a stint as a photonics test engineer at [imec](https://www.imec-int.com/en), I spent several years as a technical applications and business development lead at Dennemeyer, Sofics and Keysight Technologies, working directly with clients on their technical problems. I then worked as a patent examiner at the [European Patent Office](https://www.epo.org/en), where I examined more than 100 patent applications in electrical test and measurement from companies including Airbus, Texas Instruments, Siemens and LG Energy Solution. Through all of it, the common thread has been measurement: the physics behind a signal, and turning noisy data into decisions that someone has to defend in front of a client, a customer or a regulator.

Going forward, I want to end-to-end data science for clients in any sector where data drives decisions, from energy and manufacturing to banking and insurance: framing the business question, building the data pipeline and the model, and showing what the answer is worth in money. My projects so far range from battery health and remaining-life prediction to grid and utility analytics (such as forecasting  storm outages and deciding where to send repair crews). The same methods carry over to risk, forecasting and anomaly detection anywhere. I care about models that respect how the underlying system works, are honest about uncertainty, and hold up to real-world data. I already work with the same tools clients already use (Python, PySpark, SQL, Databricks, AWS). Alongside this, I work on patent analytics: search and ranking models that find the prior art and technology trends that matter in batteries and photonics.

## What I work on

- **Forecasting and decision-making under uncertainty:** turning predictions into actions with a dollar value attached, and testing them honestly against simple baselines
- **Energy and utility analytics:** outage forecasting, crew allocation and the dollar value of a forecast, built at scale with PySpark, SQL, Databricks and AWS
- **Battery diagnostics and prognostics:** physics-informed ML, state estimation and early-life prediction of degradation
- **Physics-informed ML more broadly:** building physical constraints into models, and testing honestly whether they help
- **Agentic tools for science:** LLM agents that automate repetitive analysis steps
- **Patent and technology analytics:** search, ranking and technical analysis of patents in batteries and photonics

## Featured projects

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Storm outage forecasting and crew allocation
:link: projects/storm-outage-forecast
:link-type: doc
:img-top: _static/figs/storm/storm_replays_v2.png
Day-ahead outage forecasts for every US county from NOAA's HRRR model, turned into a crew allocation. PySpark, Databricks and AWS.
:::

:::{grid-item-card} Predicting battery life from 100 cycles
:link: projects/fastcharge-classification
:link-type: doc
:img-top: _static/figs/battery/deltaq_vs_life.png
27 GB of cycling data → 32 physics features → ROC-AUC 0.954, with every early degrader in the test set caught.
:::

:::{grid-item-card} Physics-constrained molecular energy classification
:link: projects/qm7-energy-classification
:link-type: doc
:img-top: _static/figs/qm7/coulomb_matrix.png
Coulomb matrices, neural networks and a virial-theorem loss on 7,165 molecules.
:::

:::{grid-item-card} Battery curve-fitting agent
:link: projects/battery-fit-agent
:link-type: doc
:img-top: _static/figs/battery-agent/ambiguous_fit_CH40.png
LangGraph + local Llama agent that fits capacity-fade curves and flags outlier cells.
:::

::::

## Get in touch

I'm open to full-time roles and project-based work wherever there is real data science to do: banks and financial services, consulting, energy and utilities, manufacturing, or patent analytics. I'm happy to work with clients on site. The fastest way to reach me is [email](mailto:tom.ako@outlook.com) or [LinkedIn](https://www.linkedin.com/in/thomas8ako5/).
