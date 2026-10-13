# ICS-AV BTP Presentation — Speaker Notes & Viva Preparation

Use alongside the Gamma slide deck. Each section below corresponds to one slide.
For every slide: **what to say (30–60s)** → **technical explanation** → **likely viva questions + answers**.

---

## Slide 1 — Title

**Say:** "This project implements the ICS-AV paper from ICCV 2025 — Intra-modal and
Cross-modal Synchronization for Audio-Visual Deepfake Detection — applied to the
LipSyncTIMIT dataset."

No technical depth needed here — just orient the audience.

---

## Slide 2 — Why Deepfake Detection? / The Key Idea

**Say:** "Most deepfake detectors either look only at one modality, or only at
cross-modal alignment, and miss the other. They're also usually trained
end-to-end on fake labels, which makes them overfit to the specific
manipulation techniques seen during training and generalize poorly to new
ones. The paper's insight is to flip this: first learn what *real*
audio-visual synchronization looks like — self-supervised, no fake labels
needed — then freeze those features and train a lightweight classifier on
top."

**Technical explanation:** This is a two-stage framework.
- Stage 1 is entirely self-supervised and trained ONLY on real videos —
  there are no fake labels involved at all in Stage 1.
- Stage 2 reuses Stage-1's learned representations completely frozen
  (`requires_grad=False`) and trains only a classifier head with real BCE
  supervision.
- The motivating hypothesis: synchronization patterns that are natural in
  real videos are harder for a generative model to perfectly reproduce,
  so deviations from learned "real" synchronization become evidence of
  manipulation.

**Viva Q&A:**
- **Q: Why not train end-to-end on real+fake labels directly?**
  A: Single-stage supervised training tends to memorize dataset-specific
  manipulation artifacts (e.g., specific GAN checkerboard patterns) rather
  than general synchronization principles, which hurts generalization to
  unseen manipulation types. The paper's two-stage design decouples
  "what does real synchronization look like" from "is this a
  manipulation," making the learned features more general.
- **Q: Why is Stage 1 self-supervised?**
  A: Real videos are abundant and unlabeled-for-fakery by definition —
  self-supervision lets the model learn from a much larger, more diverse
  pool of real content than a fake-labeled dataset alone would provide.

---

## Slide 3 — What Does "Synchronization" Mean?

**Say:** "We define synchronization at two levels. Intra-modal: does a
video frame look continuous with its neighboring frames, and does an
audio frame sound continuous with its neighbors? Cross-modal: does the
lip movement in a video frame actually match the audio at the same
instant? Real content satisfies both. A deepfake might fix one but break
the other — for example, a lip-sync manipulation could match audio
perfectly (cross-modal is fine) but introduce subtly unnatural motion
jitter (breaking intra-modal continuity)."

**Technical explanation:**
- VV (visual-visual): primary=visual, secondary=visual — tests whether a
  visual frame aligns with its own temporal neighbors.
- AA (audio-audio): same idea, purely within the audio stream.
- VA (visual-audio): primary=visual, secondary=audio — tests whether a
  visual frame aligns with the audio at the same timestamp (true lip-sync).
- All three use the exact same underlying mechanism (temporal shifting +
  synchronization scoring), just with different (primary, secondary) input
  pairs — this is a key implementation efficiency: one `SynchronizationModel`
  class, instantiated three times with different inputs, not three separate
  architectures.

**Viva Q&A:**
- **Q: Why would a real video's frame align most strongly with
  neighboring frames rather than itself?**
  A: For intra-modal targets, the paper doesn't target shift=0 (self-match,
  trivial) — it targets shift=±1, because natural motion has continuity
  with adjacent frames, and testing self-similarity (shift=0) wouldn't
  teach the model anything about temporal dynamics.
- **Q: Could a fake break only VA but not VV/AA, or vice versa?**
  A: Yes — that's exactly why the paper checks all three rather than only
  cross-modal (as prior work like AVAD/AVFF does). A manipulation could
  keep each modality individually plausible while breaking their mutual
  timing, or could distort one modality's own temporal coherence while
  keeping cross-modal alignment intact.

---

## Slide 4 — System Architecture & Encoders

**Say:** "Video goes through a visual encoder, audio through an audio
encoder, both producing 256-dimensional features per frame, aligned to
the same number of time steps. These feed the three synchronization
models. After Stage 1 training, the encoders and synchronization models
are frozen, and Stage 2 fuses visual, audio, and cross-modal features
through cross-attention into a final real/fake decision."

**Technical explanation — Visual Encoder:**
- Input: raw video frames, shape (Batch, Time, Channels=3, Height=224,
  Width=224).
- A Conv3D "frontend" is applied FIRST — kernel size (segment_size=15, 7, 7),
  stride (1,2,2) — this replaces the standard 2D stem that a plain
  ResNet-18 would normally use. Because the temporal kernel is 15 frames
  wide, each output position already has access to roughly a ±7 frame
  window of raw video before the ResNet body even runs. This mirrors the
  paper's stated use of "AV-HuBERT's modified ResNet-18" — the
  modification specifically being this 3D temporal frontend.
- After the 3D frontend, frames are reshaped and passed independently
  through the standard ResNet-18 body (layer1 through layer4 + global
  average pooling) — this part is per-frame, not temporal.
- A final linear layer projects the 512-dim ResNet output down to the
  project's feature_dim=256.

**Technical explanation — Audio Encoder:**
- Input: log-mel spectrogram, 80 mel bins.
- A small Conv2D stack downsamples the mel axis and extracts local
  time-frequency patterns.
- A sinusoidal positional encoding (fixed, not learned — same sin/cos
  formulation as the original Transformer paper) is added before a
  4-layer Transformer encoder, since attention itself has no inherent
  sense of frame order.
- Because audio and video naturally have different native frame rates,
  the audio encoder's output is time-interpolated (`F.interpolate`) to
  match the video's exact number of frames — this alignment step is
  essential; without it, VA synchronization wouldn't have a shared time
  axis to compare against.

**Viva Q&A:**
- **Q: Why Conv3D specifically, instead of a standard 2D CNN per frame?**
  A: A per-frame 2D CNN has zero information about neighboring frames —
  each frame's features would be computed in complete isolation. The
  Conv3D frontend gives every frame's features a local temporal
  receptive field before the rest of the network runs, which is important
  since the whole task is about temporal relationships.
- **Q: Why does the audio encoder need positional encoding but presumably
  the visual encoder doesn't?**
  A: The visual encoder is a CNN, which is inherently spatially/temporally
  local through its convolutions (the Conv3D encodes position implicitly
  via its sliding window). The audio encoder, however, uses a Transformer
  after the conv stack, and self-attention is permutation-invariant by
  default — without positional encoding, shuffling the audio frames would
  produce the identical output, which is clearly wrong for a temporal
  synchronization task.
- **Q: Why interpolate the audio features instead of resampling the raw
  waveform to match video frame rate directly?**
  A: This is an implementation/dataset-driven choice — the model needs
  audio and video features to be sequences of the exact same length so
  that the "shift by k frames" comparison in the synchronization models is
  well-defined. Interpolating the already-encoded features achieves that
  alignment without needing to redesign the audio preprocessing pipeline
  around video's specific frame rate.

---

## Slide 5 — How Synchronization Is Measured

**Say:** "For every synchronization model, we take a 'primary' sequence
and a 'secondary' sequence, then test the secondary at every possible
temporal offset from minus 15 to plus 15 frames — 31 offsets total. At
each offset, the model scores how well the primary aligns with the
shifted secondary. Softmax over those 31 scores gives, for every frame,
a probability distribution over 'how much this frame looks shifted
relative to the other stream.'"

**Technical explanation:**
- τ=15 is not arbitrary — the paper states this value was chosen
  following prior work's (Feng et al.) ablation on temporal shift range,
  and this project's configuration matches that exactly.
- Implementation detail (if asked): the secondary sequence is shifted by
  dropping frames from one end and zero-padding the other — e.g. shift=+3
  drops the first 3 frames and pads 3 zero-frames at the end. This
  precise sign convention and zero-padding (rather than, say, wrapping
  around or replicating edge frames) was verified against the paper
  authors' own reference implementation on GitHub, not just inferred from
  the paper text — an earlier draft of this implementation used
  edge-replication instead, which was a deviation from the reference and
  has since been corrected.
- A `padding_mask` tracks exactly which frames were zero-padded by a given
  shift, so the sparse attention block can zero out those positions rather
  than treating fabricated zero-frames as real signal.
- Computational note: because this loop runs once per shift (31 iterations)
  and processes the ENTIRE sequence vectorized within each iteration
  (not per-frame), the whole synchronization score matrix for a video is
  computed in 31 passes, not 31×T passes — this efficiency was one of the
  paper's stated design goals (avoiding the "loop through every frame ×
  every shift" approach of prior audio-visual sync work).

**Viva Q&A:**
- **Q: Why 31 shifts specifically — why not more or fewer?**
  A: τ=15 gives 2τ+1 = 31 offsets. This value was adopted from prior work's
  ablation study (Feng et al., cited in the paper) that empirically found
  this range sufficient to capture meaningful temporal misalignment
  without excessive computation.
- **Q: What happens at the boundary — e.g. shift=+15 near the very start
  of a clip, where there's no real "future" content to shift in?**
  A: The vacated positions are zero-padded (not wrapped or replicated),
  and a mask marks those specific frames as invalid so the synchronization
  score there doesn't get contaminated by comparing real content against
  fabricated zeros.
- **Q: Why measure the shift via softmax rather than picking the single
  best-matching shift (argmax)?**
  A: Softmax preserves a full probability distribution, which is needed
  because the training target itself (next slide) is a soft Gaussian
  distribution, not a single "correct" shift — the model is trained to
  match a distribution, not to classify a single best offset.

---

## Slide 6 — Self-Supervised Synchronization Learning (Loss)

**Say:** "Instead of a hard one-hot label saying 'the correct shift is
exactly zero, everything else is wrong,' we use a soft Gaussian target
centered at the true alignment. This reflects reality better — a shift
of 1 frame off from perfect lip-sync is far more plausible than a shift
of 10 frames off, so the target should reflect that gradation rather than
treating all wrong shifts equally."

**Technical explanation:**
- Cross-modal (VA) target: a truncated normal distribution centered at
  shift=0 — since true lip-sync should occur at zero offset — with
  σ=1.5 and domain restricted to [-15, +15].
- Intra-modal (VV/AA) target: `max(Gaussian(mean=-1), Gaussian(mean=+1))`
  — a bimodal target peaking at shift ±1, reflecting that a frame's
  strongest natural continuity is with its immediate neighbor, not with
  itself. This combined target is renormalized to sum to 1, matching
  exactly what the authors' own reference implementation does (verified
  directly against their code — the paper's text alone doesn't specify
  this renormalization step explicitly).
- Total loss: `L = L_VA + L_VV + L_AA`, each computed as mean-squared-error
  between the predicted softmax distribution and the corresponding
  Gaussian target, summed unweighted across all three (Eq. 5 in the
  paper).
- σ=1.5 and τ=15 both match the paper's reported values exactly.

**Viva Q&A:**
- **Q: Why MSE and not KL-divergence or cross-entropy, given both sides
  are probability distributions?**
  A: The paper explicitly chooses MSE with Gaussian targets, and reports
  in its ablation studies that this outperforms an InfoNCE-style
  contrastive loss (a common alternative in prior sync-learning work) —
  the argument is that Gaussian-MSE targets let the model learn *relative*
  synchronization across all 31 shift positions, whereas a purely
  contrastive loss like InfoNCE only pushes the correct pair to be
  distinguishable from negatives, without explicitly shaping the
  relative ranking of nearby shifts.
- **Q: Why does the intra-modal target peak at ±1 and not include shift=0
  at all as a plausible peak?**
  A: Because self-similarity at shift=0 is trivial — every frame is
  identical to itself — so it carries no information about temporal
  dynamics. Neighboring-frame continuity (±1) is the meaningful signal
  the model needs to learn for intra-modal consistency.

---

## Slide 7 — From Synchronization to Deepfake Detection (Stage 2)

**Say:** "Once Stage 1 training finishes, we completely freeze those
weights — no gradients flow into the encoders or synchronization models
during Stage 2 at all. We then extract three things per video: the raw
visual features, the raw audio features, and the cross-modal
synchronization output at zero shift, called z(0), since that represents
the true, unshifted temporal alignment. These three are fused through
three levels of alternating cross-attention, and a small convolutional
head produces the final real/fake logit."

**Technical explanation:**
- Freezing is enforced three ways for redundancy/correctness: (1)
  `requires_grad=False` on every Stage-1 parameter, (2) the Stage-1 model
  is kept in `.eval()` mode throughout Stage 2, (3) the frozen forward pass
  itself is wrapped in `@torch.no_grad()`. This was independently verified
  by checking that the frozen model's gradient tensors are literally
  unchanged before and after a Stage-2 backward pass.
- z(0) width: the cross-modal (VA) synchronization model's internal
  representation is 2×feature_dim wide (concatenated video+audio stream),
  and this project explicitly preserves that full width rather than
  slicing it down — a `linear_av` layer projects it down to feature_dim
  only inside the classifier, matching the authors' reference
  implementation's own stated convention for this exact case.
- Why VA and not VV/AA features feed Stage 2: the paper's own ablation
  study found that raw unimodal (visual, audio) embeddings actually
  outperform VV/AA synchronization outputs as classifier input — so VV
  and AA's *losses* still shape the shared encoders during Stage 1 (their
  gradients flow into the same visual/audio encoders used by VA), but
  their sync-score outputs themselves aren't fed into the Stage-2
  classifier.

**Viva Q&A:**
- **Q: If VV and AA aren't used in Stage 2, why bother training them at
  all?**
  A: The paper's ablation specifically tested removing VV/AA
  synchronization losses entirely from Stage 1 training, and found that
  even though their *outputs* aren't used downstream, their *losses*
  still meaningfully improve final classification AUC — because the
  shared visual/audio encoders are jointly trained on VV+AA+VA losses, so
  intra-modal training helps the encoders learn better general
  representations, which then also benefits the VA-derived features that
  ARE used in Stage 2.
- **Q: Why freeze Stage 1 instead of fine-tuning it end-to-end with the
  classifier?**
  A: This is one of the paper's stated advantages over prior work like
  AVFF, which requires fine-tuning its pretrained model for
  classification. Freezing means Stage 1 needs to be trained only once and
  its learned synchronization concept generalizes across different
  downstream tasks (classification here, and localization in the
  original paper) without task-specific adaptation, reducing overall
  training complexity.
- **Q: How do you know freezing is actually happening correctly and no
  gradient is leaking through?**
  A: Directly verified — captured the frozen model's parameter gradients
  before and after a Stage-2 training step and confirmed they are
  bit-for-bit identical (`torch.equal`), proving zero gradient
  contribution reached the frozen weights.

---

## Slide 8 — Experimental Setup & Pipeline Validation

**Say:** "We trained and evaluated on LipSyncTIMIT rather than the
original paper's VoxCeleb2/LRS2 for pretraining and FakeAVCeleb for
classification — this is a disclosed, dataset-driven adaptation, not a
correctness issue. Before running full-scale training, we validated the
complete pipeline with a controlled tiny-set overfit test — a standard ML
engineering sanity check to catch silent implementation bugs cheaply,
before committing to expensive full training."

**Technical explanation:**
- This is emphatically NOT a benchmark result — it's an implementation
  correctness check, run on a small, fixed, deterministic subset (16
  samples) specifically chosen so the model SHOULD be able to memorize
  it if the pipeline is implemented correctly.
- Stage 1 result: total loss dropped 96.8% (0.011624 → 0.000406) over 20
  epochs on 16 real videos; VA, VV, and AA losses all decreased
  independently (not just one dominating), and the predicted shift
  distributions converged to sharply peak at the correct alignment for
  every tested example — direct evidence the synchronization mechanism
  is learning correctly, not just minimizing loss through some unrelated
  shortcut.
- Stage 2 initially appeared to fail at only 20 epochs (stuck near 50%
  accuracy) — this was diagnosed, not assumed to be a bug. Diagnostics
  confirmed frozen features WERE separable by class (via pairwise
  distance analysis), gradients were flowing correctly to every parameter
  group, and labels/data pipeline were correct — the actual cause was
  simply that 20 epochs was insufficient optimization time for this
  particular classifier's convergence dynamics on this data. Extending
  to 100 epochs on the same real GPU run reached 100% accuracy (BCE
  0.693 → 0.155), confirming the implementation itself was correct all
  along.
- This is why `train_classify.py`'s configured epoch count was raised
  from 20 to 100, based directly on this evidence.

**Viva Q&A:**
- **Q: This isn't the real dataset benchmark result — so what does it
  actually prove?**
  A: It proves the complete pipeline — encoders, three synchronization
  models, Gaussian-target loss, freezing mechanism, and classifier — can
  genuinely learn and separate real from fake given a controlled, tiny,
  memorizable problem. This is standard practice before spending
  significant compute on full-scale training: if a model can't even
  overfit a trivial fixed dataset, something is broken; if it can, the
  implementation is at least mechanically sound, though it says nothing
  yet about generalization to the full dataset or to unseen manipulations.
- **Q: How is your implementation different from the original paper's
  setup, and does that make your results comparable to the paper's
  reported numbers?**
  A: No — not directly comparable. Beyond the dataset difference
  (LipSyncTIMIT vs VoxCeleb2/LRS2+FakeAVCeleb), the visual/audio encoder
  backbones are lighter-weight stand-ins rather than the paper's exact
  AV-HuBERT-derived ResNet-18/ViT, and the input resolution (224×224
  full-frame) differs from the paper's likely tighter lip-region crops.
  These are disclosed, deliberate adaptations for feasibility within this
  project's scope, not attempts to reproduce the paper's exact benchmark
  numbers.

---

## Slide 9 — Implementation Fidelity, Limitations & Conclusion

**Say:** "Throughout development, every architectural component was
cross-checked not just against the paper's text and figures, but against
the authors' own official reference code on GitHub — several
implementation details, like the exact sign convention for temporal
shifting or the precise structure of the sparse attention block, are
only fully specified in the reference code, not in the paper's prose
alone. Several corrections were made during development as a result."

**Technical explanation of the checklist:**
- **Temporal shift convention:** corrected to match the reference's exact
  sign convention and zero-padding, replacing an earlier edge-replication
  approach.
- **Attention masking:** for the decoder-variant sync model, the local
  attention band mask must restrict cross-attention (memory_mask) between
  primary and secondary sequences — an earlier version incorrectly applied
  it as a self-attention mask (tgt_mask) instead, which would have left
  cross-attention completely unrestricted.
- **Shared sparse convolutions:** the paper's "Sparse Attention Encoder"
  block uses depthwise convolutions that are SHARED between the video and
  audio streams (same weights, applied separately to each), while the
  subsequent pointwise convolutions are INDEPENDENT — this specific
  sharing pattern only became clear from reading the reference code, since
  the paper figure alone was ambiguous about which parts were shared.
  There is no sigmoid gating in the block — an earlier draft mistakenly
  added one, not present in the reference.
- **Gaussian intra-modal target:** renormalized to sum to 1 after
  combining the two ±1-centered Gaussians, matching the reference's
  `sync_kl_loss` behavior exactly (this is genuinely NOT specified in
  the paper's prose — resolved by consulting the reference implementation).
- **Classification head:** uses flatten (not average-pooling) after the
  convolutional stack, preserving frame-level detail, plus an initial
  linear layer before the convs — both required to match the paper's
  Sec. 3.2 description and the reference `class_model.py`.
- **Conv3D + positional encoding:** both were initially missing from the
  encoders and added specifically to match the paper's stated
  architecture (AV-HuBERT-style visual frontend; standard Transformer
  positional encoding for audio).

**Viva Q&A:**
- **Q: If the paper's text was ambiguous in places, how did you resolve
  those ambiguities?**
  A: By consulting the authors' official GitHub reference implementation
  directly, rather than guessing from the paper's figures alone. Several
  of the fixes above (the Gaussian target renormalization, the sparse
  conv sharing pattern, the exact shift sign convention) were only
  resolvable this way — the paper's written description under-specifies
  them.
- **Q: What's the single most significant deviation from the original
  paper's experimental setup?**
  A: Training and evaluating entirely on LipSyncTIMIT instead of the
  paper's cross-dataset protocol (pretrain on VoxCeleb2/LRS2, classify on
  FakeAVCeleb, evaluate cross-dataset on KoDF/DFDC) — this was a
  deliberate scope decision for this BTP given dataset availability, and
  is explicitly disclosed rather than presented as equivalent.
- **Q: What would you do next if you had more time/compute?**
  A: Run full-scale training on the complete LipSyncTIMIT dataset (all
  ~426 real videos for Stage 1, the full real+fake set for Stage 2),
  evaluate cross-manipulation generalization the way the paper does, and
  potentially close the gap to the paper's exact backbone choices
  (AV-HuBERT ResNet-18, ViT) if compute allows.

---

## Quick Reference — Core Numbers to Have Ready

| Item | Value |
|---|---|
| τ (max temporal shift) | 15 |
| Number of shift offsets | 31 (2τ+1) |
| σ (Gaussian std) | 1.5 |
| Feature dimension | 256 |
| Frame size | 224 × 224 |
| Number of frames per clip | 64 |
| Sync model layers | 2 |
| Classifier cross-attention levels | 3 |
| Stage-1 tiny-overfit loss reduction | 96.8% (0.011624 → 0.000406) |
| Stage-2 tiny-overfit final accuracy | 100% (after 100 epochs; BCE 0.693 → 0.155) |
| Stage-1 real training epochs (config) | 30 |
| Stage-2 real training epochs (config) | 100 |
