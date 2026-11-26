# Animated AML methodology

The six chapters follow a timestamped transfer from the incoming stream to the budgeted evaluation of funds captured before exit. The final view shows the connected system. The 89-second animation is designed to play silently.

## Sequence

| Time | Stage | Visual operation |
|---|---|---|
| 0:00–0:09 | Incoming transaction stream | Account nodes and directed edges enter in arrival order. Moving markers connect each edge to its event time and symbolic amount in the event list. |
| 0:09–0:20 | Stream and tail gate | Background traffic stops at the documented cutoff while illicit campaign events extend into the simulator tail. The gate separates the two regions. The HI-Small callout compares 0.111% illicit in the core with 59.1% in the tail. |
| 0:20–0:34 | Causal horizon slicer | The decision boundary advances from the target to its allowed horizon. Events through the boundary become available and later events remain blocked. Midpoint probes narrow the sorted CSR window to the last allowed event. |
| 0:34–0:52 | Dual-family detectors | Two causal graph hops, incoming and outgoing encoders, masked mean/max/log-cardinality pooling, and an MLP produce the TD-GNN score. In parallel, Numba-accelerated CSR windows and causal structural features feed the LightGBM trees. |
| 0:52–1:06 | Adaptive horizon policy | LightGBM is re-scored at sequential checkpoints. A score under the calibrated threshold triggers another check with newly allowed context. The first qualifying score consumes one alert slot. The policy passes at the final checkpoint if no threshold is crossed. |
| 1:06–1:20 | Operational interdiction | The early and late alert paths share the same schematic transfer chain. The early alert intercepts the remaining value. The late alert finds an already settled attempt. The denominator of Stoppable Value is total illicit test capital. |
| 1:20–1:29 | Complete methodology | The six stages are assembled into one connected system. |

## Scientific interpretation

- The documented benchmark protocol excludes the simulator tail from the core evaluation. Core illicit events remain part of the test.
- For positive finite horizons, the diagram shows the admissible context through the decision cutoff with the target edge excluded from its own context. The target's attributes still enter scoring. Strict-past scoring uses arrival order. Dataset split cutoffs still apply where required.
- The evaluation sweep uses nine horizons from 0 seconds through the offline oracle. The operational policy uses exactly five checkpoints from 1 second through 24 hours.
- Both branches produce probabilities for the detector comparison. The policy described in §4.4 and Figure 2 consumes LightGBM scores. The apparent merge in the original TikZ figure represents the shared evaluation workflow.
- The transaction graph, index cells, budget slots, and payment paths are schematic. The dot counts and the example threshold crossing do not represent measured rates or model outputs.
- Source references are Figure 1, Figure 2, §§3–7, and Tables 2, 5, 9 and 11 of the KDD manuscript, and `paper/methodology_architecture.tex`.

## Editable source

- The dedicated **Animated AML Methodology** page contains the architecture, editable scene components, design tokens, and an animation frame with native keyframes.
- `architecture.mjs` defines the vector geometry, text, and scene timing used by the portable player and video exports. The HTML player can be opened locally without a server.
- To regenerate the PNG, HTML, MP4, and GIF, run `node render.mjs` with Node.js, Sharp, and FFmpeg available. `SHARP_MODULE` and `FFMPEG_BIN` can point to local installations. Add `--static` to regenerate just the PNG and HTML.
- MP4 is 1600 × 900 at 24 frames per second. The looped GIF is a smaller, 6-frame-per-second preview. The complete static PNG is 3200 × 1800.
