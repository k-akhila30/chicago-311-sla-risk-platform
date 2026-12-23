# This project in plain English (interview sheet)

**30-second story:** "Chicago gets thousands of 311 requests a day. Some are
fixed in a day, some sit for weeks, and by the time one is obviously stuck it
has already broken the service promise. I built a system that, the moment a
request arrives, predicts whether it will still be open after 7 days, using
only what is known at intake — request type, ward, channel, time, and how
backlogged that type of work already is. On four future months the model had
never seen, if crews expedited just the riskiest 20% of requests, they would
have caught about 48% of all eventual breaches. I also found the system
itself shifted mid-2026 — rodent complaints went from 19% breaching to 80% —
so I built in recalibration and drift monitoring, because a model that
cannot notice the world changed is a liability."

**Terms:**
- **SLA (service-level agreement):** the promised maximum time to close a
  request. Here I chose 7 days as the promise to test against.
- **Breach:** a request that closed after the SLA — here, after 7 days.
- **Backlog pressure:** how many similar requests arrived in the prior 7/28
  days. A surge today predicts slow closures tomorrow.
- **Leakage:** cheating by using information you would not have at
  prediction time (e.g. the closing date). Every feature here is knowable
  at intake; a unit test proves backlog uses only prior days.
- **Time-based split:** train on the past, test on the future — the honest
  way to judge a forecasting/triage model, unlike a random split.
- **Calibration:** whether "70% risk" actually happens ~70% of the time.
  Ranking can be great while probabilities are wrong; recalibration fixes
  the probabilities without changing the ranking.
- **Drift:** the real-world process changes (rodent breach 19% → 80%), so
  yesterday's model slowly becomes wrong. Monitoring drift is part of the
  product, not an afterthought.
- **Capacity-constrained lift:** with limited crews, what fraction of
  breaches do you catch by expediting the riskiest X%? That is the number
  an operations manager actually decides with.

**Likely questions:**
- *Why LightGBM over logistic?* It captures interactions (type × backlog ×
  ward) the linear model cannot: ROC-AUC 0.875 vs 0.803 on future data.
- *Why not just work oldest-first?* Oldest-first reacts after the breach.
  Intake triage prevents breaches, and catches 2.39× more of them than
  random flagging at 20% capacity.
- *What would break in production?* Drift (handled with monthly retraining
  + recalibration triggers), right-censoring of still-open requests
  (next step: survival analysis), and ward equity — flag rates vary
  2.3%–41.8% by ward, so outcomes must be audited by ward.
