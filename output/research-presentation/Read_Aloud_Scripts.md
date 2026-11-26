# Read-aloud scripts for Saif and Shahoud

**The Real-Time Paradox in Streaming Anti-Money Laundering**  
Read the plain paragraphs aloud. Italic lines are screen-recording cues.

| Recording time | Speaker | Slides |
| --- | --- | --- |
| 0:00–2:02 | Saif Shahzad | 1–2 |
| 2:02–6:12 | Shahoud Shahid | 3–4 |
| 6:12–8:30 | Saif Shahzad | 5–6 |

**Target 8:30**, including the **2:00** embedded methodology video at normal speed. Saif has **4:20**, and Shahoud has **4:10**. The ten-minute limit leaves **1:30** of buffer.

## Saif Shahzad · Slides 1–2

### Slide 1 · Opening · 0:50

*Start on the title slide. Open with the example and let the question hang for a moment.*

Imagine a payment lands in a bank account. At first, it looks ordinary. Then the money starts moving through other accounts. By the time the pattern looks suspicious enough to trigger an alert, the funds have already left.

Now put yourself in the bank’s position when that first payment arrives. Do you raise an alert on the evidence you have, or wait for the next transfer to see the pattern more clearly?

I’m Saif Shahzad, and I’m presenting with Shahoud Shahid from FAST-NUCES Islamabad. Our research starts with that choice. The hard part is figuring out what the bank actually knew while there was still time to act.

### Slide 2 · Research problem and gap · 1:12

*Start with the chart on the left. Move to the dashed lines on the right when you return to the first payment.*

When we test a model on that payment, the benchmark can make the decision look easier.

On the left, background payments stop at the cutoff while open laundering chains keep settling. In HI-Small, illicit transfers make up **0.111 percent** of the documented test core and **59.1 percent** of the tail. A rule that checks only the date gets **48.18 percent test F-one**.

Now rewind to that first payment. The dashed lines show the offline model reaching forward to use later transfers. The published full-window result was **64.79 percent F-one**. Our unrestricted replication scored **40.27 percent** on the core alone. The test populations differ, so we show a matched comparison later.

The studies we reviewed left three checks disconnected: audit the benchmark, limit what the model can see, and measure what the bank can still stop. Shahoud will take that payment through our system.

*Pause, then switch to Shahoud and slide 3.*

## Shahoud Shahid · Slides 3–4

### Slide 3 · Animated methodology · 2:00

*Play the embedded video at normal speed. Follow the camera and the box titles. Rehearse at a steady conversational pace, around 135–140 words a minute. Use the italic cues to follow the visual changes.*

**Box 1 · Stream & Tail Gate**

*Start when the account network comes into focus.*

Here’s our payment entering the stream. Each arrow is a transfer between accounts. The timestamps tell us what the bank knew as each transfer arrived.

*Continue when the view drops to the drain-tail chart.*

Before testing the detector, we check the dataset. The gate separates the documented test days from the simulator tail. We report the core separately so that unusual ending does not drive the score.

**Box 2 · Causal Horizon Slicer**

*Start as the arrow carries the view out of Box 1. When the camera drops to the Sorted CSR Index Engine, move to the second paragraph. Finish as the detector boxes come into view.*

Now suppose we give the bank ten minutes to decide. Here the payment arrives at eight oh two, so the cutoff is eight twelve. The events after that point stay outside the model’s view.

The sorted index lets binary search find that boundary quickly. Both detectors receive the same permitted history.

**Box 3a · Streaming TD-GNN**

*Begin when the upper detector zooms in. Follow the account graph toward the scoring head.*

The graph model looks two hops around the payment’s accounts. It keeps incoming and outgoing flows separate, pools the available messages, then scores the payment.

**Box 3b · Streaming LightGBM**

*Switch as the camera moves down to the feature windows and trees.*

LightGBM uses the same cutoff. It turns the eligible history into **126 features**, including recent activity, transfers between accounts, and recurring patterns. Boosted trees produce the score.

**Box 4 · Policy & Interdiction**

*Start on the checkpoint line. Switch paragraphs when the two transfer paths appear.*

Here’s where the bank decides. At five checkpoints, the policy rechecks the LightGBM score. It alerts if the score clears the threshold and the daily budget allows. Otherwise it can wait and recheck.

Watch the two paths below. In the first, the alert comes early enough to stop some downstream transfers. In the second, the money has already left. Stoppable Value measures the share of illicit transfer value that remains interceptable. The dollar amounts here illustrate the difference.

*Let the full architecture come back into view.*

Both decisions depend on when the bank acts. On the next slide, we’ll test the cutoff in code.

### Slide 4 · Implementation and demo · 2:10

*Point to the function on the left. Then take viewers through the two rows on the right.*

Let’s give our example payment a clock. On the right, it arrives at **one thousand seconds**. Suppose we wait **twenty-five seconds** before deciding. That puts the cutoff at **one thousand twenty-five**. The question now is which events are available to the detector at that point.

The function on the left is called **upper**. It uses binary search to find the first timestamp after the cutoff. Look at the comparison in the middle. When a timestamp equals the cutoff, the search keeps moving right. That is why the event at exactly one thousand twenty-five stays inside the candidate prefix.

In the upper row, the function returns **index four**, counting from zero. The first four entries are candidates. The extractor removes the target payment itself in a later step. The event at one thousand forty is outside the prefix, so it cannot help score the payment.

*Move the cursor to the changed events in the lower row. Pause on the matching output.*

Here’s a way to test that rule. In the second row, we changed that late timestamp to one thousand fifty and added another at eleven hundred. We ran the same repository function. It still returns index four, and the candidate prefix stays the same. So changing what happened after the deadline does not change the slice the detector receives.

We applied the same time-boundary principle across **84.7 million transfers in five synthetic benchmark suites**. We used nine horizons to measure the effect of waiting, and five checkpoints for the adaptive policy. Saif will show what happened when we gave the models more time to decide.

*Pause, then switch back to Saif and slide 5.*

## Saif Shahzad · Slides 5–6

### Slide 5 · Experiments and results · 1:35

*Point to the published reference, then the matched rows. Move to the right chart and pause on the final zero.*

We can now ask what waiting bought us. On the left, the top bar is the published **64.79 percent** result using the full window. Below it, all three models have the same **one-hour** decision delay. The Multi-GIN replay scored **56.41 percent** test F-one, Streaming TD-GNN reached **66.67 percent**, and Streaming LightGBM reached **73.5 percent**.

For LightGBM, waiting an hour raised the core precision–recall area from **0.364** to **0.575**. Extending all the way to the full window left it close, at **0.563**. So the model could still rank suspicious transfers well.

Now think back to the payment in our opening. What is left for the bank to stop? On the released HI-Small test set, with **five hundred alerts a day**, LightGBM could still stop **61.7 percent** of illicit transfer value at one second and **61.1 percent** at one hour. That falls to **43.8 percent** at one day, **18 percent** at three days, and **zero** at the full window.

With a tighter budget of **one hundred alerts per day**, the adaptive policy gained **0.031** in Stoppable Value over the best fixed horizon in **one test seed**. Rechecking at selected times helped in that setting.

### Slide 6 · Conclusion · 0:43

*Return to the opening question. Keep the cursor clear of the QR code.*

Back at the bank, the alert has just arrived. What matters now is how much money is still within reach.

That gives us three checks. Audit the benchmark so the simulator’s ending does not drive the result. Limit the model to the information it would have when it decides. And report how much money remains stoppable at the stated alert budget.

We tested on synthetic data. The next step is validation on real clearing data. The code and paper are linked on screen.

Thanks for watching.

*Hold the final slide for about three seconds so viewers can scan the QR code.*
