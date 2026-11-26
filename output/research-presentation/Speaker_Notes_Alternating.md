# The Real-Time Paradox in Streaming Anti-Money Laundering

**Recorded video script · About 9 minutes · 4:30 per presenter**

| Video time | Slides | Presenter |
| --- | --- | --- |
| 0:00–1:28 | 1–2 | Saif Shahzad |
| 1:28–3:42 | 3–4 | Shahoud Shahid |
| 3:42–5:15 | 5–6 | Saif Shahzad |
| 5:15–7:31 | 7–8 | Shahoud Shahid |
| 7:31–9:00 | 9–10 | Saif Shahzad |

Use full-screen slides while explaining diagrams and charts. If you use a webcam overlay, keep it clear of the slide labels and figures. The italic lines are recording cues. Read the narration and handoffs aloud. At each handoff, finish the sentence, leave a brief beat, then cut to the next slide and speaker together. If recording separately, leave a second of silence at both ends of each block for editing.

## Slide 01 — Title
**Saif Shahzad · 0:43**

*Start on the title slide. Look into the camera for the first question, if it’s on. Pause briefly, then bring the cursor to the two figures.*

Imagine you’re watching a bank’s alert screen. A suspicious payment is flagged. The model got it right, but the money has already left. What can the bank still do?

I’m Saif Shahzad, and I’m presenting with Shahoud Shahid from FAST-NUCES Islamabad. On the HI-Small benchmark, Multi-GIN+EU scored **64.79% F1** when it could read the full test window. Our study asked how much money could still be stopped at the end of that window. The answer was **zero percent**.

Let’s follow one payment to see how both numbers can be true.

## Slide 02 — Background & Motivation
**Saif Shahzad · 0:45**

*Move the cursor along the top account flow once. When comparing the two timelines, pause at the “Funds exit” marker on each.*

Start with the accounts across the top. The money enters one account, moves through others, and eventually reaches the exit. Beyond that point, the bank can no longer stop it in this example.

On the upper timeline, an offline test can use later transfers to recognize that the first payment was suspicious. The lower timeline shows what live screening has to do. It makes an earlier decision with less evidence, while some of the money is still within reach. Our research asks how much evidence is worth waiting for.

**Handoff:** Shahoud will show two ways a benchmark can hide that trade-off.

## Slide 03 — Research Problem
**Shahoud Shahid · 1:08**

*Begin on the left panel. Hold the cursor near the cutoff while saying the two percentages, then move to the dashed links on the right.*

There are two ways this benchmark can make the job look easier. The first is in the last few days of the dataset. HI-Small documents ten days. The released file goes through day seventeen. At the cutoff, new background traffic stops, but existing laundering chains continue to settle. So the share of illicit transfers goes from **0.111%** in the documented test core to **59.1%** in the tail. A rule that flags payments based only on the date gets **48.18% test F1**.

The second is lookahead. Those dashed links show how a whole-window graph lets a model use transfers that arrived after the payment being scored. The **64.79%** is the published whole-window test score. The **40.27%** is our unrestricted replication scored on core transfers. The test periods differ. Later, we’ll compare the models using the same one-hour delay.

## Slide 04 — Contributions
**Shahoud Shahid · 1:06**

*Use the panel numbers to guide the cursor. Pause between the second and third panels.*

So what would a more realistic test look like? We brought four pieces together.

First, we audited the benchmark to see which results were driven by the simulator’s ending and which evaluations gave models access to future data. Second, we defined a decision horizon. If the system waits an hour, that horizon sets exactly which transfers it can use when it scores a payment.

Third, we tested two different ways of scoring under that same rule. One looks directly at the account graph. The other uses boosted trees and features from the transaction history. Fourth, we measured **Stoppable Value**, the share of illicit transfer value still interceptable under a daily alert limit. That lets us test whether it pays to recheck uncertain payments.

**Handoff:** Saif will show how those four pieces work together.

## Slide 05 — Methodology Overview
**Saif Shahzad · 0:47**

*Follow the numbered stages clockwise. Stop at the causal cutoff long enough for viewers to find the blocked transfers.*

Start at the upper left. We put transfers in time order and audit the tail so we can report the documented core separately. At the upper right, the decision time sets the cutoff. Binary search finds the last eligible transfer in the sorted index. Anything after that cutoff stays out of both detectors.

In the lower half, the detectors turn the permitted history into risk scores. The adaptive policy we tested uses LightGBM. At each checkpoint, it can alert if the score reaches the threshold within the daily budget, or wait and recheck. The timing of the first alert determines what can still be stopped.

## Slide 06 — Technical Methodology
**Saif Shahzad · 0:46**

*Hold on the two central accounts in the left diagram. Move across to the feature strip only when switching to LightGBM.*

On the left, TD-GNN starts with the two accounts in the transfer and looks up to two hops away. It keeps incoming and outgoing messages separate. It summarizes them using the mean, the maximum, and the log-count, then turns those summaries into a risk score. The median for a single transfer was **7.13 milliseconds** on an RTX 3080.

On the right, LightGBM summarizes the permitted history in **126 features**. Seventeen describe the transfer itself. The other 109 describe recent activity, past transfers between the two accounts, and recurring transaction patterns. Boosted trees turn those features into a score.

**Handoff:** Shahoud will take us through the experiments and the matched comparison.

## Slide 07 — Implementation & Experimental Setup
**Shahoud Shahid · 1:07**

*Start at the dataset counts. Then move down to the two rows of time settings and hold on each as you explain it.*

We used **84.7 million transfers** across five synthetic benchmarks. Four come from IBM AMLworld, in small and medium versions with higher and lower illicit prevalence. The fifth, SAML-D, is a multi-agent simulation. We process payments chronologically and train on earlier data. HI-Small is where we report the confirmatory test results. The other four benchmarks contribute validation results.

Look at the two rows at the bottom. The upper row lists **nine evaluation horizons**, from strict past through the full-window reference. This sweep tells us how results change with the decision delay. The lower row lists **five checkpoints** where the adaptive policy can actually recheck a payment. Those start at one second and end at 24 hours. We tested three analyst capacities: **100, 500, and 2,000 alerts per day**.

## Slide 08 — Model Performance
**Shahoud Shahid · 1:09**

*Pause on the top bar before moving to the three one-hour bars. Then move the cursor between the two points on the right.*

The top bar shows the published **64.79% test F1** for Multi-GIN+EU using the full window. Now look below the divider. These three models all have a **one-hour** decision delay. The Multi-GIN replay scored **56.41%**. Our streaming graph model reached **66.67%**, and LightGBM reached **73.5%**. The replay uses two seeds and the streaming results use three.

The right-hand chart looks at a different measure: how well LightGBM ranks suspicious transfers on the documented core. Its precision–recall area rises from **0.364** using strict past to **0.575** after one hour. In other words, the extra context can help the model. The question is how much value remains to act on once that context arrives.

**Handoff:** Saif will show what happens to the money as we wait longer.

## Slide 09 — Operational Results
**Saif Shahzad · 0:49**

*Hold on the first two bars, then move to the full-window result. Pause briefly on zero before pointing to the adaptive-policy result.*

Here we’re measuring the share of illicit value that can still be stopped. These are three-seed LightGBM results on released HI-Small at **500 alerts per day**. At one second, we can still stop **61.7%**. At one hour it’s **61.1%**. By one day it’s **43.8%**. After three days it’s **18%**. At the full window, it’s **zero**, even though core PR-AUC barely changes from one hour.

We also tested whether rechecking helps under a tighter budget. At **100 alerts per day**, the adaptive policy gained **0.031** in Stoppable Value over the best fixed horizon in one test seed. The confidence interval is shown on the right.

## Slide 10 — Conclusion
**Saif Shahzad · 0:40**

*Move through the three takeaways. Park the cursor away from the QR code. Hold the slide for about three seconds after the last line.*

What should a bank take from this? First, check that the benchmark’s ending isn’t doing the work for the model. Second, score each payment using the information available at the decision time. Third, report how much money can still be stopped at a stated alert budget, alongside prediction quality.

Our results come from simulated transfers. Testing the framework on real payment data is the next step. You can scan the code on screen for the research and implementation.

Judge a screening system by how much laundered money it can still stop. Thanks for watching.
