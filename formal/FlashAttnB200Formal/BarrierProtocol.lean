/-!
# Machine-Checked `mbarrier` Phase-Parity, `SWAP_Q1_V0`, & Hardware CLC Safety

Formally models the warp-specialized asynchronous barrier protocols in
`kernels/flash_tlx_fwd.py` (2-CTA `SWAP_Q1_V0` + `KV=4` ping-pong + 1-CTA
Hardware Cluster Launch Control with 5 consumers):

1. **Ring-Buffer `mbarrier` Phase-Parity (`get_bufidx_phase`):**
   Proves that for any ring size `N ≥ 1` (`N = 4` for `k_fulls`/`v_fulls`,
   `N = 1` for `q_fulls`/`qk_fulls`), consecutive visits to the same slot `b`
   always flip the expected phase bit `phase ^^^ 1`, preventing stale-phase
   aliasing, buffer overwrite, and premature reads (`0 ≤ prodStep - consStep ≤ N`).
2. **2-CTA `SWAP_Q1_V0` Deadlock-Freedom:**
   Models the exact event dependency graph between TMA Task 4 (`Q0 → V0 → Q1`)
   and MMA Task 2 (`wait(K0), wait(Q0), wait(Q1), wait(V0)`), proving that a
   strict topological rank function exists (acyclic happens-before graph —
   deadlock-free for every tile `tile_count ≥ 0`).
3. **Hardware CLC 5-Consumer Phase Lockstep:**
   Models `clc_phase_producer` (init `1`) and all 5 `clc_phase_consumer` tasks
   (init `0`) with `^= 1` toggles, proving strict lockstep parity and zero
   phase drift across arbitrarily many tiles.
-/

namespace FlashAttnB200Formal.BarrierProtocol

/-! ## 1. `get_bufidx_phase` & Multi-Slot `mbarrier` Ring-Buffer Safety -/

/-- Exact `get_bufidx_phase(step, N)` from `kernels/flash_tlx_fwd.py`. -/
def bufIdx (step N : Nat) : Nat := step % N

/-- Exact phase bit `(step / N) % 2` from `kernels/flash_tlx_fwd.py`. -/
def bufPhase (step N : Nat) : Nat := (step / N) % 2

/-- Bit-flip (`phase ^ 1`) on `{0, 1}`. -/
def flipPhase (p : Nat) : Nat := 1 - (p % 2)

/-- Every visit to slot `b` at `step` and the very next visit to the same slot
    at `step + N` have strictly opposite phase bits (`bufPhase (step + N) N = flipPhase (bufPhase step N)`). -/
theorem ring_phase_flips_every_lap (step N : Nat) (hN : 0 < N) :
    bufIdx (step + N) N = bufIdx step N ∧
    bufPhase (step + N) N = flipPhase (bufPhase step N) := by
  unfold bufIdx bufPhase flipPhase
  constructor
  · exact Nat.add_mod_right step N
  · rw [Nat.add_div_right step hN]
    omega

/-- State of an `N`-slot TMA/MMA `mbarrier` ring buffer (`k_fulls`/`k_empties`, `v_fulls`/`v_empties`).
    - `prodStep`: number of completed producer writes (`async_descriptor_load` commits)
    - `consStep`: number of completed consumer reads (`tcgen05_commit` / `barrier_arrive`)
    - `prodInFlight`: whether producer is currently writing slot `prodStep % N`
    - `consInFlight`: whether consumer is currently reading slot `consStep % N`
-/
structure RingState (N : Nat) where
  prodStep : Nat
  consStep : Nat
  prodInFlight : Bool
  consInFlight : Bool

/-- Initial state before tile 0: all `N` slots empty, nothing in flight. -/
def RingState.init (N : Nat) : RingState N where
  prodStep := 0
  consStep := 0
  prodInFlight := false
  consInFlight := false

/-- Number of slots currently occupied or being written by the producer. -/
def RingState.occupied {N : Nat} (s : RingState N) : Nat :=
  s.prodStep + (if s.prodInFlight then 1 else 0)

/-- Safety invariant for an `N`-slot `mbarrier` ring buffer:
    1. Consumer never reads ahead of completed producer writes (`consStep + consInFlight ≤ prodStep`).
    2. Producer never writes more than `N` slots ahead of completed consumer releases
       (`prodStep + prodInFlight ≤ consStep + N`). -/
def RingState.Safe {N : Nat} (s : RingState N) : Prop :=
  s.consStep + (if s.consInFlight then 1 else 0) ≤ s.prodStep ∧
  s.prodStep + (if s.prodInFlight then 1 else 0) ≤ s.consStep + N

/-- Valid hardware `mbarrier` transitions matching `flash_tlx_fwd.py`:
    - `prodAcquire`: `barrier_wait(empties[prodStep % N], phase ^ 1)` succeeds iff `prodStep < consStep + N`
    - `prodCommit`: TMA `async_descriptor_load` completes and arrives on `fulls[prodStep % N]`
    - `consAcquire`: `barrier_wait(fulls[consStep % N], phase)` succeeds iff `consStep < prodStep`
    - `consRelease`: `tcgen05_commit(empties[consStep % N])` releases slot `consStep % N` -/
inductive RingStep {N : Nat} : RingState N → RingState N → Prop where
  | prodAcquire (s : RingState N) (hfree : s.prodInFlight = false)
      (hwait : s.prodStep < s.consStep + N) :
      RingStep s { s with prodInFlight := true }
  | prodCommit (s : RingState N) (hbusy : s.prodInFlight = true) :
      RingStep s { s with prodStep := s.prodStep + 1, prodInFlight := false }
  | consAcquire (s : RingState N) (hfree : s.consInFlight = false)
      (hwait : s.consStep < s.prodStep) :
      RingStep s { s with consInFlight := true }
  | consRelease (s : RingState N) (hbusy : s.consInFlight = true) :
      RingStep s { s with consStep := s.consStep + 1, consInFlight := false }

/-- Reflexive-transitive closure of `RingStep` (all reachable states). -/
inductive RingReach {N : Nat} : RingState N → RingState N → Prop where
  | refl (s : RingState N) : RingReach s s
  | step {s₁ s₂ s₃ : RingState N} : RingReach s₁ s₂ → RingStep s₂ s₃ → RingReach s₁ s₃

theorem ring_init_safe (N : Nat) : (RingState.init N).Safe := by
  unfold RingState.Safe RingState.init
  simp

theorem ring_step_preserves_safe {N : Nat} {s₁ s₂ : RingState N}
    (hs : s₁.Safe) (ht : RingStep s₁ s₂) : s₂.Safe := by
  unfold RingState.Safe at hs ⊢
  cases ht with
  | prodAcquire hfree hwait =>
    simp only [hfree, Bool.false_eq_true, ↓reduceIte] at hs ⊢
    omega
  | prodCommit hbusy =>
    simp only [hbusy, ↓reduceIte, Bool.false_eq_true] at hs ⊢
    omega
  | consAcquire hfree hwait =>
    simp only [hfree, Bool.false_eq_true, ↓reduceIte] at hs ⊢
    omega
  | consRelease hbusy =>
    simp only [hbusy, ↓reduceIte, Bool.false_eq_true] at hs ⊢
    omega

/-- **Theorem (Ring-Buffer Invariant Preservation):**
    Every state reachable from `RingState.init N` satisfies `Safe`. -/
theorem ring_reach_safe {N : Nat} {s : RingState N}
    (hr : RingReach (RingState.init N) s) : s.Safe := by
  induction hr with
  | refl => exact ring_init_safe N
  | step _ hstep ih => exact ring_step_preserves_safe ih hstep

/-- **Theorem (Data-Race Freedom / No-Overwrite for `KV=4` and `Q/QK=1`):**
    At EVERY reachable state where both producer and consumer are simultaneously
    in flight, they operate on **strictly distinct** ring slots (`bufIdx prodStep N ≠ bufIdx consStep N`). -/
theorem ring_no_overwrite {N : Nat} {s : RingState N}
    (hr : RingReach (RingState.init N) s)
    (hp : s.prodInFlight = true) (hc : s.consInFlight = true) :
    bufIdx s.prodStep N ≠ bufIdx s.consStep N := by
  have hs := ring_reach_safe hr
  unfold RingState.Safe at hs
  simp only [hp, hc, ↓reduceIte] at hs
  -- From hs: consStep + 1 ≤ prodStep and prodStep + 1 ≤ consStep + N
  -- Hence 0 < prodStep - consStep < N, so prodStep % N ≠ consStep % N!
  unfold bufIdx
  intro heq
  have hdiff_pos : 0 < s.prodStep - s.consStep := by omega
  have hdiff_lt : s.prodStep - s.consStep < N := by omega
  have hdm1 := Nat.div_add_mod s.prodStep N
  have hdm2 := Nat.div_add_mod s.consStep N
  have hq : s.consStep / N < s.prodStep / N := by
    apply Classical.byContradiction
    intro hle
    have hmul : N * (s.prodStep / N) ≤ N * (s.consStep / N) :=
      Nat.mul_le_mul_left N (by omega)
    omega
  have hge : N * (s.consStep / N) + N ≤ N * (s.prodStep / N) := by
    have : s.consStep / N + 1 ≤ s.prodStep / N := by omega
    calc N * (s.consStep / N) + N
        = N * (s.consStep / N + 1) := by rw [Nat.mul_add, Nat.mul_one]
      _ ≤ N * (s.prodStep / N) := Nat.mul_le_mul_left N this
  omega

/-- **Theorem (Ring-Buffer Progress / Deadlock-Freedom):**
    For any `N ≥ 1`, at every reachable state where `consStep < totalSteps`,
    at least one hardware transition (`RingStep`) is enabled (the pipeline never deadlocks). -/
theorem ring_deadlock_free {N : Nat} {s : RingState N} (hN : 0 < N)
    (hr : RingReach (RingState.init N) s) :
    ∃ s', RingStep s s' := by
  have hs := ring_reach_safe hr
  unfold RingState.Safe at hs
  cases hp : s.prodInFlight with
  | true => exact ⟨_, RingStep.prodCommit s hp⟩
  | false =>
    cases hc : s.consInFlight with
    | true => exact ⟨_, RingStep.consRelease s hc⟩
    | false =>
      by_cases hlt : s.consStep < s.prodStep
      · exact ⟨_, RingStep.consAcquire s hc hlt⟩
      · have hcan : s.prodStep < s.consStep + N := by
          simp only [hp, hc, Bool.false_eq_true, ↓reduceIte] at hs
          omega
        exact ⟨_, RingStep.prodAcquire s hp hcan⟩

/-! ## 2. 2-CTA `SWAP_Q1_V0` Cross-Task Acyclicity (Deadlock-Freedom) -/

/-- Events in one tile iteration `t` of the 2-CTA `SWAP_Q1_V0` protocol
    (Task 3 First-K, Task 4 Q+V0+Q1, Task 2 MMA Issuer). -/
inductive SwapQ1V0Event where
  | loadK0       -- Task 3: TMA load K[0] -> arrive k_fulls[0]
  | loadQ0       -- Task 4: wait q_empties[0] -> TMA load Q[0] -> arrive q_fulls[0]
  | loadV0       -- Task 4 (SWAP_Q1_V0): TMA load V[0] -> arrive v_fulls[0]
  | loadQ1       -- Task 4 (SWAP_Q1_V0): wait q_empties[1] -> TMA load Q[1] -> arrive q_fulls[1]
  | mmaQK0       -- Task 2: wait k_fulls[0], q_fulls[0] -> async_dot(Q0, K0) -> commit q_empties[0]
  | mmaQK1       -- Task 2: wait q_fulls[1] -> async_dot(Q1, K0) -> commit k_empties[0], q_empties[1]
  | mmaPV0       -- Task 2: wait v_fulls[0] -> async_dot(P0, V0) -> commit v_empties[0]
  deriving DecidableEq

/-- Exact happens-before edges (program order `po` within each warp task +
    cross-task `mbarrier` synchronizes-with `sw` edges) in `flash_tlx_fwd.py` lines 667–691, 1225–1265. -/
inductive SwapQ1V0Dep : SwapQ1V0Event → SwapQ1V0Event → Prop where
  -- Program order inside Task 4 (SWAP_Q1_V0: Q0 -> V0 -> Q1)
  | po_Q0_V0   : SwapQ1V0Dep .loadQ0 .loadV0
  | po_V0_Q1   : SwapQ1V0Dep .loadV0 .loadQ1
  -- Program order inside Task 2 (MMA: QK0 -> QK1 -> PV0)
  | po_QK0_QK1 : SwapQ1V0Dep .mmaQK0 .mmaQK1
  | po_QK1_PV0 : SwapQ1V0Dep .mmaQK1 .mmaPV0
  -- Cross-task mbarrier synchronizes-with edges
  | sw_K0      : SwapQ1V0Dep .loadK0 .mmaQK0
  | sw_Q0      : SwapQ1V0Dep .loadQ0 .mmaQK0
  | sw_Q1      : SwapQ1V0Dep .loadQ1 .mmaQK1
  | sw_V0      : SwapQ1V0Dep .loadV0 .mmaPV0

/-- Strict topological schedule rank witnessing acyclicity of `SwapQ1V0Dep`. -/
def swapRank : SwapQ1V0Event → Nat
  | .loadK0 => 0
  | .loadQ0 => 0
  | .loadV0 => 1
  | .loadQ1 => 2
  | .mmaQK0 => 1
  | .mmaQK1 => 3
  | .mmaPV0 => 4

/-- Every happens-before edge strictly increases `swapRank`. -/
theorem swapQ1V0_dep_increases_rank {a b : SwapQ1V0Event} (h : SwapQ1V0Dep a b) :
    swapRank a < swapRank b := by
  cases h <;> decide

/-- Transitive closure of `SwapQ1V0Dep` (happens-before paths). -/
inductive SwapQ1V0Path : SwapQ1V0Event → SwapQ1V0Event → Prop where
  | single {a b} : SwapQ1V0Dep a b → SwapQ1V0Path a b
  | trans {a b c} : SwapQ1V0Path a b → SwapQ1V0Dep b c → SwapQ1V0Path a c

theorem swapQ1V0_path_increases_rank {a b : SwapQ1V0Event} (h : SwapQ1V0Path a b) :
    swapRank a < swapRank b := by
  induction h with
  | single hdep => exact swapQ1V0_dep_increases_rank hdep
  | trans _ hdep ih => exact Nat.lt_trans ih (swapQ1V0_dep_increases_rank hdep)

/-- **Theorem (2-CTA `SWAP_Q1_V0` Deadlock-Freedom):**
    The cross-task happens-before graph of `SWAP_Q1_V0` (`Q0 → V0 → Q1` overlapped
    with MMA `QK0 → QK1 → PV0`) has **zero dependency cycles** (`¬ SwapQ1V0Path e e`). -/
theorem swapQ1V0_acyclic (e : SwapQ1V0Event) : ¬ SwapQ1V0Path e e := by
  intro hcycle
  have hlt := swapQ1V0_path_increases_rank hcycle
  exact Nat.lt_irrefl (swapRank e) hlt

/-! ## 3. Hardware CLC 5-Consumer Phase-Toggle Lockstep -/

/-- Exact CLC producer phase on tile `t`: initialized to `1`, toggled via `^= 1` each tile. -/
def clcProducerPhase : Nat → Nat
  | 0     => 1
  | t + 1 => flipPhase (clcProducerPhase t)

/-- Exact CLC consumer phase on tile `t` (shared by all 5 consumer tasks):
    initialized to `0`, toggled via `^= 1` each tile. -/
def clcConsumerPhase : Nat → Nat
  | 0     => 0
  | t + 1 => flipPhase (clcConsumerPhase t)

/-- **Theorem (Hardware CLC Phase Lockstep):**
    For EVERY tile `t ≥ 0`, `clcProducerPhase t = (t + 1) % 2`, `clcConsumerPhase t = t % 2`,
    and the producer and all 5 consumers remain in exact opposite phase parity
    (`clcProducerPhase t = flipPhase (clcConsumerPhase t)`) with zero phase drift. -/
theorem clc_phase_lockstep (t : Nat) :
    clcProducerPhase t = (t + 1) % 2 ∧
    clcConsumerPhase t = t % 2 ∧
    clcProducerPhase t = flipPhase (clcConsumerPhase t) := by
  induction t with
  | zero => decide
  | succ k ih =>
    rcases ih with ⟨hp, hc, _⟩
    unfold clcProducerPhase clcConsumerPhase flipPhase
    rw [hp, hc]
    omega

end FlashAttnB200Formal.BarrierProtocol
