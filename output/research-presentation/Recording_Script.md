# The Real-Time Paradox in Streaming Anti-Money Laundering

**Six-slide screen recording · Target 8:30 · Maximum 10:00**

| Video time | Slide | Presenter |
| --- | --- | --- |
| 0:00–0:50 | 1 · Opening | Saif Shahzad |
| 0:50–2:02 | 2 · Research problem and objective | Saif Shahzad |
| 2:02–4:02 | 3 · Animated methodology | Shahoud Shahid |
| 4:02–6:12 | 4 · Implementation and demo | Shahoud Shahid |
| 6:12–7:47 | 5 · Experiments and results | Saif Shahzad |
| 7:47–8:30 | 6 · Conclusion | Saif Shahzad |

Saif speaks for about **4:20** and Shahoud for about **4:10**. The target includes the two-minute architecture clip and the code demonstration, leaving 1:30 for pauses and handoffs. The clip is silent so Shahoud can narrate over it.

## Before recording

Open **The_Real_Time_Paradox_Recording.html** directly in a desktop browser. Use the browser’s full-screen mode and click **Recording view** to hide the deck navigation. Use ← and → or Page Up and Page Down to change slides. Press **Esc** or **Alt+P** to show the navigation again. Check that the code and chart labels are readable in a short test recording at 1920 × 1080 and that both microphones are clear. Keep the cursor still except when directing viewers to a figure or control. If recording separately, keep the same capture size and leave a short pause at each handoff for the edit.

## Slide 1 · Opening · Saif Shahzad · 0:50

*Open on the title. Pause briefly after the first question, then move the cursor to the two numbers.*

Imagine a bank flags a suspicious transfer. The model got the prediction right, but by the time the alert appeared, the money had already left. What could that alert still achieve?

I’m Saif Shahzad, and I’m presenting with Shahoud Shahid from FAST-NUCES Islamabad. The two numbers on screen explain why we studied this. Egressy and colleagues reported **64.79% test F1** for Multi-GIN+EU on HI-Small using the full test window. In our evaluation of that timing condition, **zero percent** of illicit transfer value remained stoppable at 500 alerts per day.

How can both numbers be true? Let’s look at how that benchmark is evaluated.

## Slide 2 · Research problem and objective · Saif Shahzad · 1:12

*Point to the cutoff on the left, then to the dashed links on the right.*

Start on the left. The simulator’s documented test period ends before the released file does. At the cutoff, new background traffic stops while open laundering chains can keep settling. Illicit transfers make up **0.111%** of the documented core and **59.1%** of the tail. A rule that reads only the date gets **48.18% test F1**. That tells us a model can pick up the simulator’s ending and score well without learning what a suspicious transfer looks like.

On the right, the dashed lines show a separate problem. A whole-window graph can reach forward to later transfers when scoring an earlier one. The published whole-window test F1 is **64.79%**. Our unrestricted replication scores **40.27%** when evaluated on the core alone. Those figures are from different test populations. We’ll show a matched timing comparison in the results.

Our objective is to audit those evaluation conditions and measure how much money a bank can still stop when it has limited analyst capacity.

**Handoff:** Shahoud will walk through how we turned that objective into a streaming pipeline.

## Slide 3 · Animated methodology · Shahoud Shahid · 2:00

*Click **Play animation** as soon as the slide is visible. Use the times below as clip-time cues. Speak over the clip and leave short pauses for the motion to explain the figure. Wait for the full view at the end before advancing.*

| Clip time | Narration |
| --- | --- |
| 0:00–0:14 | Start with one transfer between two accounts. Each payment enters the stream with a timestamp. We process transfers in order so a decision can be tied to what had actually happened by then. |
| 0:14–0:28 | Here’s the benchmark audit. The boundary separates the documented test days from the simulator’s drain tail. We report the core separately so we can see how much the artificial ending affects the results. |
| 0:28–0:46 | Now watch the cutoff move. If we allow a delay of *H*, the decision happens at the transfer time plus *H*. Binary search finds the last eligible event in the sorted transaction index. Anything later stays outside the model’s view. |
| 0:46–1:11 | That same time boundary applies to two different detectors. The graph model follows incoming and outgoing transfers through a two-hop neighborhood. LightGBM uses 126 features, including summaries of recent activity, transfers between the same accounts, and transaction patterns. Each produces its own risk score. |
| 1:11–1:29 | In the adaptive experiment, we take the LightGBM score and recheck it at up to five checkpoints. If the score reaches the checkpoint threshold and the budget allows, we alert. Otherwise, we can wait and recheck. |
| 1:29–1:50 | Watch the two intervention timelines. An early alert can stop downstream transfers while their value is still within reach. If the alert comes after the funds leave, those funds aren’t counted as stoppable. That is the distinction Stoppable Value captures. |
| 1:50–2:00 | We’ll now look at the actual code that enforces the time boundary you saw in the animation. |

## Slide 4 · Implementation and demo · Shahoud Shahid · 2:10

*Leave **Original stream** selected while explaining the code. Move the cursor over the conditional, then the event at 1025. Click **Rewrite later events**, hold while reading the result, then switch back once to compare the two inputs.*

On the left is **`_upper`** from **`src/amlh/features.py`**. This is the repository’s binary-search function. It searches a timestamp-sorted row and returns the first index with a time greater than the cutoff. Look at the comparison in the middle. When a timestamp is equal to the cutoff, we still move to the right. So the event at the cutoff stays in the returned prefix.

On the right is a small example we ran with that function. The target transfer occurs at **1,000 seconds**, and the illustrative horizon is **25 seconds**. The cutoff is therefore **1,025**. The function returns **index four**, so the first four timestamps form the candidate prefix. The target itself is excluded later in feature extraction. The event at **1,040** lies outside the prefix.

Now I’ll rewrite the later events. The late timestamp changes and another late event appears. The returned index and candidate prefix stay the same. This example isolates the cutoff behavior. We can see both the inclusion at the exact deadline and the exclusion of later events.

The broader experiment processed **84.7 million transfers** across five synthetic suites in time order. We used **nine horizons** to measure the effect of delay. The adaptive policy used **five checkpoints** to decide when to recheck. Those are two different settings. The experiment sweeps the first, and the policy acts on the second.

**Handoff:** Saif will show what happened to prediction quality and Stoppable Value as the decision moved later.

## Slide 5 · Experiments and results · Saif Shahzad · 1:35

*Point first to the published bar on the left, then to the matched rows below it. Move to the Stoppable Value bars and let the viewer see the final zero before explaining the policy result.*

On the left, the published **64.79%** F1 used a whole-window graph. The three rows beneath it are the matched comparison. Each has a one-hour delay. Multi-GIN replay scored **56.41%**, Streaming TD-GNN scored **66.67%**, and Streaming LightGBM scored **73.5%**. LightGBM’s precision–recall area on the documented core improved from **0.364** at strict past to **0.575** at one hour.

Now look at the bars on the right. On released HI-Small, at **500 alerts per day**, LightGBM’s three-seed mean Stoppable Value is **61.7%** at one second and **61.1%** at one hour. By one day, it falls to **43.8%**, then to **18%** at three days. At the full window, it reaches **zero**. Meanwhile, core PR-AUC is still **0.563**, close to its one-hour result. The model can still rank suspicious transfers even when the money has already gone.

At a tighter budget of **100 alerts per day**, the adaptive policy gained **0.031** in Stoppable Value over the best fixed horizon in one HI-Small test seed. The interval on screen shows the uncertainty for that comparison.

## Slide 6 · Conclusion · Saif Shahzad · 0:43

*Park the cursor away from the QR code. Hold the final slide for about three seconds after the last line.*

A streaming evaluation should answer three questions. Does the model work on the documented benchmark period? Did it use only the information available at decision time? And how much illicit value could it still stop at the stated alert budget?

Our results come from synthetic benchmarks. A next step is to validate the findings with real clearing data. The QR code on screen links to the code and paper.

The main takeaway is to judge a screening system by how much laundered money it can still stop. Thanks for watching.

## After recording

Check that both voices are audible, all six slides and the demo are visible, and the final runtime is under 10:00. Upload the final recording to **YouTube or Vimeo** using a visibility setting that lets the assessor view it. Open the link in a private browser window to confirm access before submitting it.
