# The Real-Time Paradox in Streaming Anti-Money Laundering

**Talking points for the six-slide PowerPoint recording**

| Recording time | Slides | Presenter |
| --- | --- | --- |
| 0:00–2:02 | 1–2 · Opening, problem and gap | Saif Shahzad |
| 2:02–6:12 | 3–4 · Animated method, implementation and demo | Shahoud Shahid |
| 6:12–8:30 | 5–6 · Results and conclusion | Saif Shahzad |

**Target runtime 8:30** including the two-minute video. Saif has 4:20 and Shahoud has 4:10. The 10-minute limit leaves 1:30 of buffer.

## Slide 1 · Opening
**Saif · 0:00–0:50**

- Open with the scenario. “Imagine the bank flags a suspicious payment just after the money leaves. The model got it right. What can the bank still do?”
- Introduce yourself and Shahoud from FAST-NUCES Islamabad. Then point to the two numbers.
- **64.79%** is the published Multi-GIN+EU test F1 on HI-Small using the whole test window. **0%** is the share of illicit transfer value still stoppable in our evaluation of that timing condition at 500 alerts per day.
- Lead into the research problem. “To understand how both numbers can be true, look at what the model gets to see during the test.”

## Slide 2 · Research problem and gap
**Saif · 0:50–2:02**

- Point to the day-10 cutoff on the left. New background traffic stops, while existing laundering chains keep settling. The share of illicit transfers rises from **0.111% in the documented core** to **59.1% in the tail**. Flagging by date alone yields **48.18% test F1**.
- Move to the dashed links on the right. A graph built from the whole test window exposes later payments when it scores an earlier one. The **64.79%** published test F1 and **40.27%** replicated core-only F1 both use unrestricted access and cover different test populations. Save the matched one-hour comparison for slide 5.
- Point to the gap callout. The prior work reviewed does not combine a benchmark-tail audit, decision-time information limits, and measurement of how much money can still be stopped under a daily alert budget.
- **Handoff:** “Shahoud will show how we put those three checks together in one streaming pipeline.”

## Slide 3 · Animated methodology
**Shahoud · 2:02–4:02**

*Click the embedded video in PowerPoint Slide Show. It runs for 2:00 without audio. Use the elapsed times below to stay with the visuals.*

| Clip time | Say while the animation plays |
| --- | --- |
| 0:00–0:14 | Each transfer enters the stream with a timestamp. Processing transfers in time order lets us reconstruct what the system knew when it acted. |
| 0:14–0:28 | The audit separates the documented test period from the simulator tail. We report the core separately. |
| 0:28–0:46 | A delay of *H* sets the decision time. Binary search in the sorted index finds the last eligible transfer. Later events stay outside the model’s view. |
| 0:46–1:11 | The same time limit applies to both detectors. TD-GNN uses a directional two-hop account graph. LightGBM uses 126 features that summarize the transfer and its eligible history. |
| 1:11–1:29 | The tested policy rechecks the LightGBM score at five checkpoints. It alerts when the score reaches the checkpoint threshold and the budget allows. Otherwise it can wait. If you mention the 100-alert/day result visible here, it comes from **one test seed**. |
| 1:29–1:50 | Compare the two intervention timelines. Stoppable Value counts the share of illicit transfer value still interceptable at the first actionable alert. The dollar amounts on screen illustrate the idea. |
| 1:50–2:00 | Let the full architecture come back into view. “We’ll now look at the actual code that enforces the cutoff.” |

## Slide 4 · Implementation and demo
**Shahoud · 4:02–6:12**

- Point to the binary search on the left. The repository function `_upper` returns the first index whose timestamp is greater than the cutoff. The `<=` branch keeps the event exactly on the boundary.
- On the right, walk through the original row. The target arrives at **1000 s** and this illustrative example waits **25 s**, giving a cutoff of **1025 s**. The function returns **index 4**, leaving **980, 1000, 1010, and 1025 s** in the candidate prefix. The feature extractor excludes the target itself afterward.
- Trace the second row. The event at **1040 s** is changed to **1050 s** and **1100 s** is added. The returned index and candidate prefix are identical. These are saved outputs from running the repository function on an illustrative stream.
- Put the demo in context. Experiments used **84.7 million transfers across five synthetic benchmark suites** with chronological splits. The **nine evaluation horizons** measure the effect of delay. The **five policy checkpoints** are opportunities to recheck an alert.
- **Handoff:** “Saif will show what we gained in prediction quality and what we lost by waiting.”

## Slide 5 · Experiments and results
**Saif · 6:12–7:47**

- Start on the left. The **64.79%** published full-window reference is above the matched comparison. At **one hour**, test F1 was **56.41%** for Multi-GIN replay, **66.67%** for Streaming TD-GNN, and **73.5%** for Streaming LightGBM.
- Explain the change in detection quality. LightGBM Core PR-AUC goes from **0.364** with strict past to **0.575** at one hour and **0.563** at the full window.
- Move to the chart. For LightGBM on the released HI-Small test set at **500 alerts/day**, the three-seed mean share of illicit value stoppable falls from **61.7% at one second** to **61.1% at one hour**, **43.8% at one day**, **18% at three days**, and **zero at the full window**. Pause on the zero. The model still ranks suspicious transfers reasonably well, but at that point those funds have already moved.
- If time allows, point to the result under the chart. At **100 alerts/day**, the adaptive policy improves Stoppable Value by **0.031** over the best fixed horizon in **one HI-Small test seed**. The paired **95% confidence interval is +0.008 to +0.059**.

## Slide 6 · Conclusion
**Saif · 7:47–8:30**

- Leave viewers with three checks. Audit the benchmark on its documented test period. Score with the information available at the decision time. Report Stoppable Value at a stated alert budget alongside prediction quality.
- State the limitation. The benchmarks are synthetic. A next step is checking the findings against real clearing data.
- Close with the central point. “Judge a screening system by how much laundered money it can still stop. Thanks for watching.”
- Keep the final slide visible for about three seconds so viewers can scan the repository QR code.

## Recording check

Do a short test in desktop PowerPoint Slide Show. Confirm that the embedded clip plays, the code is readable, and both voices are clear. After recording, check the final runtime and confirm the YouTube or Vimeo link opens for the assessor.
