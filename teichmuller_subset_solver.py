#!/usr/bin/env python3
"""
Teichmüller-space hybrid subset solver — George Wagenknecht research concept.
Python 3.12+, NumPy. All optical measurements are SIMULATED.
No Arduino, webcam, copper oxide array or laser controller is needed.

Examples:
  python teichmuller_subset_solver.py
  python teichmuller_subset_solver.py --n 65536 --mode optical --iterations 500
  python teichmuller_subset_solver.py --input weights.csv --target 123456
  python teichmuller_subset_solver.py --self-test
  python teichmuller_subset_solver.py --plot results.png

Outputs: subset_result.json and selected_indices.json (verified zero-based indices only).
The four-vortex cell demonstrates a binary geometry-to-phase encoding.
The weighted tiled interferometer is a separate proposed optical evaluator.
Exact integer operations establish feasibility and verify every witness.
This does not demonstrate hardware speedup or an exponential search bypass.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import re
import time
import numpy as np


# ---------------- Geometry and synthetic phase-shifting interferometry --------

P = np.array([-.65-.40j, .65-.40j, -.40+.55j, .35+.45j])
MOVES = np.array([-.06-.04j, .06+.04j])
REFERENCE = .7
MAX_TOTAL = 2**61 - 1  # safe signed-int64 sums and doubled optical normalizers


def cross_ratio(p):
    a, b, c, d = p
    return (d-a)*(b-c)/((d-c)*(b-a))


def wrap_phase(a):
    return (a + np.pi) % (2*np.pi) - np.pi


def phase_frames(u, rng, noise, reference=REFERENCE):
    """Four synthetic intensity frames, last axis = phase shift."""
    phases = np.array([1, 1j, -1, -1j], dtype=complex)
    frames = np.abs(np.asarray(u)[..., None] + reference*phases)**2
    return frames + rng.normal(0, noise, frames.shape)


def reconstruct(frames, reference=REFERENCE):
    """U from a real nonzero reference; for physical data, calibrate R."""
    return ((frames[..., 0] - frames[..., 2])
            + 1j*(frames[..., 1] - frames[..., 3]))/(4*reference)


def geometry_test(seed=42, noise=0.0002, size=256):
    """Encode bit as two distinct local cross-ratios, recover from four frames."""
    rng = np.random.default_rng(seed)
    axis = np.linspace(-1, 1, size)
    z = axis[None, :] + 1j*axis[:, None]
    patterns = []
    for bit, move in enumerate(MOVES):
        q = P.copy()
        q[3] += move  # both displacements < .08; fixed anchor punctures
        patterns.append((q, cross_ratio(q)))
    codes = np.array([v for _, v in patterns])
    output, fields = [], []
    for bit, (q, lam) in enumerate(patterns):
        # A model field in a stereographic chart, not a physical curved surface.
        u = np.exp(-1.5*abs(z)**2)
        u = u.astype(complex)
        for p in q:
            u *= z-p
        u /= np.max(abs(u))
        v = reconstruct(phase_frames(u, rng, noise))
        a = np.angle(v)
        winding = (wrap_phase(a[:-1, 1:]-a[:-1, :-1])
                   + wrap_phase(a[1:, 1:]-a[:-1, 1:])
                   + wrap_phase(a[1:, :-1]-a[1:, 1:])
                   + wrap_phase(a[:-1, :-1]-a[1:, :-1]))/(2*np.pi)
        iy, ix = np.where(winding > .5)
        found = (axis[ix]+axis[ix+1])/2 + 1j*(axis[iy]+axis[iy+1])/2
        recovered, decoded, err = None, None, None
        # Require four positive vortices and a one-to-one assignment.
        if len(found) == 4:
            assignment = [int(np.argmin(abs(found-p))) for p in P]
            if len(set(assignment)) == 4:
                recovered = cross_ratio(found[assignment])
                decoded = int(np.argmin(abs(codes-recovered)))
                err = float(abs(recovered-lam))
        output.append({"commanded_bit":bit, "decoded_bit":decoded,
                       "detected_positive_vortices":len(found),
                       "cross_ratio_reference":[float(lam.real),float(lam.imag)],
                       "cross_ratio_measured":None if recovered is None else
                           [float(recovered.real),float(recovered.imag)],
                       "absolute_error":err})
        fields.append(v)
    return output, fields


class TiledOptics:
    """
    Model: s=2x-1; A_b=(sum(w*s)+W_b-2T_b)/D_b=2*r_b/D_b.
    Four phase acquisitions recover signed A_b. Sum decoded tile residuals.
    Each candidate is evaluated numerically; no hardware is connected.
    """
    def __init__(self, weights, target, tile_size, noise, seed):
        self.w = weights
        self.tile_size = tile_size
        self.starts = np.arange(0, len(weights), tile_size, dtype=np.int64)
        self.W = np.add.reduceat(weights, self.starts)
        total = int(self.W.sum())
        # Integer cumulative target allocation preserves sum(T_b) exactly.
        acc, before, tb = 0, 0, []
        for wb in self.W:
            acc += int(wb)
            end = acc*target//total if total else 0
            tb.append(end-before)
            before = end
        self.T = np.array(tb, dtype=np.int64)
        self.D = self.W + np.abs(self.W-2*self.T)
        # Empty tiles carry no optical signal or reconstruction uncertainty.
        self.active = self.D > 0
        self.Df = self.D.astype(np.float64)
        self.safe_D = np.where(self.active, self.Df, 1.0)
        self.noise = noise
        self.rng = np.random.default_rng(seed)

    def residuals(self, mask):
        return np.add.reduceat(self.w*mask, self.starts) - self.T

    def measure(self, rb):
        rb = np.asarray(rb, dtype=np.float64)
        A = 2*rb/self.safe_D
        v = reconstruct(phase_frames(A, self.rng, self.noise))
        return np.sum(self.Df*v.real/2, axis=-1)

    def expected_noise_sd(self):
        return float(self.noise*np.linalg.norm(self.Df)/(2*math.sqrt(8)*REFERENCE))


# ---------------- Exact digital baseline and witness reconstruction -----------

def read_weights(path):
    p = Path(path)
    if p.suffix.lower() == ".npy":
        data = np.load(p, allow_pickle=False)
        if data.ndim != 1 or data.dtype.kind not in "iu":
            raise ValueError("NPY must contain a one-dimensional integer array.")
        values = data.tolist()
    elif p.suffix.lower() == ".json":
        values = json.loads(p.read_text(encoding="utf-8-sig"))
        if isinstance(values, dict):
            values = values.get("weights")
        if not isinstance(values, list):
            raise ValueError("JSON must be a list or an object with a weights list.")
    else:
        # Headerless CSV or whitespace-separated integers, not a table of records.
        values = [int(t) for t in re.split(r"[\s,;]+", p.read_text(encoding="utf-8-sig").strip()) if t]
    if not values or any(type(x) is not int or x < 0 for x in values):
        raise ValueError("Weights must be a nonempty list of nonnegative integers.")
    if sum(values) > MAX_TOTAL:
        raise ValueError(f"Total weight must not exceed {MAX_TOTAL:,}.")
    return np.asarray(values, dtype=np.int64)


def groups(w):
    return np.unique(w, return_counts=True)


def mask_from_counts(w, values, counts, chosen):
    """Reconstruct actual unique input indices from counts per weight."""
    order = np.argsort(w, kind="stable")
    mask = np.zeros(len(w), dtype=bool)
    start = 0
    for v, count in zip(values, counts):
        count = int(count)
        take = int(chosen.get(int(v), 0))
        if not 0 <= take <= count:
            raise RuntimeError("Invalid chosen multiplicity.")
        mask[order[start:start+take]] = True
        start += count
    return mask


def greedy(w, target, values, counts):
    remaining = target
    chosen = {}
    for v, c in zip(values[::-1], counts[::-1]):
        v, c = int(v), int(c)
        if v:
            k = min(c, remaining//v)
            if k:
                chosen[v] = k
                remaining -= k*v
        if remaining == 0:
            break
    return mask_from_counts(w, values, counts, chosen)


def grouped_bitset(w, target, values, counts, target_limit, memory_mib=128):
    """
    Exact bounded-target subset-sum DP via binary grouping of duplicate weights.
    Checkpoint every 32 packets to reconstruct the actual witness.
    Returns (mask, status); skipped is NOT proof of infeasibility.
    """
    if target > target_limit:
        return None, "DP skipped: target exceeds configured limit"
    packets = []
    for v, c in zip(values, counts):
        v, c = int(v), int(c)
        if not v or v > target:
            continue
        c = min(c, target//v)
        k = 1
        while c:
            take = min(c, k)
            packets.append((v*take, v, take))
            c -= take
            k *= 2
    step = 32
    # CPython ints use extra representation overhead; use a conservative bound.
    bytes_per = (target//8+1)*1.25 + 64
    est = bytes_per*(math.ceil(len(packets)/step)+step+5)
    work = bytes_per*len(packets)
    if est > memory_mib*1024**2 or work > 3*1024**3:
        return None, "DP skipped: estimated memory/work budget exceeded"
    if target == 0:
        return np.zeros(len(w), bool), "DP exact"
    limit = (1 << (target+1))-1
    bits = 1
    checkpoints = {}
    done = 0
    for i, (weight, _, _) in enumerate(packets):
        if i % step == 0:
            checkpoints[i] = bits
        bits = (bits | (bits << weight)) & limit
        done = i+1
        if (bits >> target) & 1:
            break
    if not (bits >> target) & 1:
        return None, "DP proved infeasible"
    remaining, chosen = target, {}
    end = done
    while end:
        start = ((end-1)//step)*step
        hist = [checkpoints[start]]
        for weight, _, _ in packets[start:end]:
            hist.append((hist[-1] | (hist[-1] << weight)) & limit)
        for i in range(end-1, start-1, -1):
            prior = hist[i-start]
            if (prior >> remaining) & 1:
                continue
            weight, v, k = packets[i]
            if remaining < weight or not ((prior >> (remaining-weight)) & 1):
                raise RuntimeError("DP witness reconstruction failed.")
            chosen[v] = chosen.get(v, 0)+k
            remaining -= weight
        end = start
    if remaining:
        raise RuntimeError("DP witness does not reach the target.")
    return mask_from_counts(w, values, counts, chosen), "DP exact"


def exact_sum(w, mask):
    # Inputs are capped at MAX_TOTAL, so an int64 sum is exact and cannot overflow.
    return int(np.sum(w[mask], dtype=np.int64))


# ---------------- Simulated optical candidate search -------------------------

def optical_search(w, target, starting_mask, optics, iterations, batch, seed, quiet, stop_at=0):
    """
    Propose binary flips and two-bit toggles. Rank by measured (simulated)
    |residual|, use thermal acceptance, and verify accepted candidates digitally.
    Uses cached per-tile integer residuals for simulation; these internal exact
    values are NOT a claim of optical hardware performance.
    """
    rng = np.random.default_rng(seed)
    n = len(w)
    mask = starting_mask.copy()
    rb = optics.residuals(mask)
    best = mask.copy()
    best_r = int(rb.sum())
    history = [(0, abs(best_r))]
    current_r = best_r
    if abs(best_r) <= stop_at:
        return best, history, 0
    # Avoid unbounded temporary allocation with unusually small tile size.
    batch = max(1, min(batch, 256, 2000000//max(1, len(rb))))
    evaluated = 0
    temperature = max(1.0, float(np.max(w)) * .03)
    for step in range(1, iterations+1):
        if current_r == 0:
            break
        i = rng.integers(0, n, size=batch)
        j = rng.integers(0, n, size=batch)
        two = (np.arange(batch) % 2 == 1) & (i != j)
        d1 = w[i]*np.where(mask[i], -1, 1)
        d2 = w[j]*np.where(mask[j], -1, 1)*two
        candidate = np.broadcast_to(rb, (batch, len(rb))).copy()
        rows = np.arange(batch)
        np.add.at(candidate, (rows, i//optics.tile_size), d1)
        np.add.at(candidate, (rows, j//optics.tile_size), d2)
        measured = optics.measure(candidate)
        cur_measured = float(optics.measure(rb))
        evaluated += batch
        pick = int(np.argmin(np.abs(measured)))
        trial_r = current_r + int(d1[pick]) + int(d2[pick])
        # Digital validation of selected candidate prevents accepting noisy zero.
        improvement = abs(cur_measured)-abs(float(measured[pick]))
        # Cooling schedule, with a small floor for integer residuals.
        temp_now = max(1.0, temperature*(1-step/max(1, iterations))**2)
        accept = (trial_r == 0 or improvement >= 0
                  or rng.random() < math.exp(max(-700, improvement/temp_now)))
        if accept:
            mask[i[pick]] = not mask[i[pick]]
            if two[pick]:
                mask[j[pick]] = not mask[j[pick]]
            rb = candidate[pick].copy()
            current_r = trial_r
            if abs(current_r) < abs(best_r):
                best, best_r = mask.copy(), current_r
                history.append((step, abs(best_r)))
        if not quiet and (step % 250 == 0 or best_r == 0):
            print(f"  optical step {step:,} | proposals {evaluated:,} | "
                  f"best absolute residual {abs(best_r):,}", flush=True)
        if abs(best_r) <= stop_at:
            break
    if exact_sum(w, best)-target != best_r:
        raise RuntimeError("Incremental residual consistency check failed.")
    return best, history, evaluated


# ---------------- Exact signed-integer residual closure -----------------------
def balance_candidate(w, target, mask, rng):
    """Move a subset near the target without losing int64 precision."""
    delta = target-exact_sum(w, mask)
    if not delta:
        return 0
    # A random prefix of eligible items reduces a large gap in O(N).
    add = delta > 0
    ids = np.flatnonzero(~mask if add else mask)
    if len(ids):
        ids = rng.permutation(ids)
        prefix = np.cumsum(w[ids], dtype=np.int64)
        k = int(np.searchsorted(prefix, abs(delta), side="right"))
        if k:
            mask[ids[:k]] = add
            delta += (-1 if add else 1)*int(prefix[k-1])
    return delta


def close_one_or_two(w, mask, delta, order):
    """Find an exact one/two-index change from sorted integer values."""
    if delta == 0:
        return ()
    selected = order[mask[order]]
    excluded = order[~mask[order]]
    sv, ev = w[selected], w[excluded]
    eligible = excluded if delta > 0 else selected
    ev_side = w[eligible]
    gap = abs(delta)
    # One flip.
    if len(eligible):
        j = int(np.searchsorted(ev_side, gap))
        if j < len(eligible) and int(ev_side[j]) == gap:
            return (int(eligible[j]),)
    # Opposite-sign pair: add an excluded item, remove a selected one.
    # Use vectorized binary search in bounded-size chunks.
    for off in range(0, len(selected), 131072):
        src_ids = selected[off:off+131072]
        wanted = w[src_ids]+delta
        pos = np.searchsorted(ev, wanted)
        ok = np.flatnonzero(pos < len(ev))
        if len(ok):
            ok = ok[ev[pos[ok]] == wanted[ok]]
            if len(ok):
                i = int(ok[0])
                return (int(src_ids[i]), int(excluded[pos[i]]))
    # Same-sign pair: add two excluded or remove two selected items.
    # Ensure that the two indices are distinct, including repeated weights.
    if len(eligible) >= 2:
        for off in range(0, len(eligible), 131072):
            idx = np.arange(off, min(off+131072, len(eligible)))
            wanted = gap-ev_side[idx]
            pos = np.searchsorted(ev_side, wanted)
            pos = pos+(pos==idx)
            ok = np.flatnonzero(pos < len(eligible))
            if len(ok):
                ok = ok[ev_side[pos[ok]] == wanted[ok]]
                if len(ok):
                    i = int(ok[0])
                    return (int(eligible[idx[i]]), int(eligible[pos[i]]))
    return None


def repair_exact(w, target, starting_mask, rounds, seed, quiet=True):
    """
    Heuristic multi-start exact closure: balance with integer prefix sums,
    then search all single flips and two-index signed combinations.
    Returns the best independently verifiable witness; exhaustion is not
    a proof of infeasibility. Uses no planted subset or answer file.
    """
    best = starting_mask.copy()
    best_r = target-exact_sum(w,best)
    if best_r == 0 or rounds == 0:
        return best, 0
    rng = np.random.default_rng(seed)
    total = int(w.sum(dtype=np.int64))
    order = np.argsort(w,kind="stable")
    for trial in range(1,rounds+1):
        if trial == 1:
            mask = best.copy()
        else:
            # Independent randomized restart; exact balance below avoids relying on
            # float rounding of the target ratio for correctness.
            mask = rng.random(len(w)) < (target/total if total else 0.0)
        delta = balance_candidate(w,target,mask,rng)
        if abs(delta) < abs(best_r):
            best,best_r = mask.copy(),delta
        # First try the full exact single/signed-pair search.
        flips = close_one_or_two(w,mask,delta,order)
        if flips is not None:
            for i in flips:
                mask[i] = not mask[i]
            if exact_sum(w,mask) != target:
                raise RuntimeError("Exact repair witness failed independent verification.")
            if not quiet:
                print(f"  exact repair round {trial}: VERIFIED")
            return mask,trial
        # A nearest single flip usually reduces the residual from a wide integer
        # to a tiny gap, making a second signed-pair search far more likely.
        eligible = np.flatnonzero(~mask if delta > 0 else mask)
        if len(eligible):
            gaps = np.abs(w[eligible]-abs(delta))
            j = int(eligible[int(np.argmin(gaps))])
            new_delta = delta + (-1 if delta>0 else 1)*int(w[j])
            if abs(new_delta) < abs(delta):
                mask[j] = not mask[j]
                delta = new_delta
                if abs(delta)<abs(best_r):
                    best,best_r=mask.copy(),delta
                flips=close_one_or_two(w,mask,delta,order)
                if flips is not None:
                    for i in flips:
                        mask[i] = not mask[i]
                    if exact_sum(w,mask) != target:
                        raise RuntimeError("Exact repair witness failed independent verification.")
                    if not quiet:
                        print(f"  exact repair round {trial}: VERIFIED")
                    return mask,trial
        if not quiet:
            print(f"  exact repair round {trial}/{rounds}: best residual {abs(best_r):,}")
    if target-exact_sum(w,best)!=best_r:
        raise RuntimeError("Exact repair residual consistency check failed.")
    return best,rounds


def run(w, target, args):
    total = int(w.sum(dtype=np.int64))
    if target < 0 or target > total:
        return {"status":"proven infeasible (target outside [0,total])",
                "verified":False,"n":len(w),"target":target,"total_weight":total}, None, [], None
    start = time.perf_counter()
    optics = TiledOptics(w, target, args.tile_size, args.noise, args.seed+100)
    values, counts = groups(w)
    if args.mode != "exact":
        rng = np.random.default_rng(args.seed+200)
        mask = rng.random(len(w)) < (target/total if total else 0)
        step = "random start"
    else:
        mask = greedy(w, target, values, counts)
        step = "digital greedy"
    r = exact_sum(w, mask)-target
    history = [(0, abs(r))]
    proposals = 0
    repair_trials = 0
    proof = False
    if r and args.mode != "exact":
        if not args.quiet:
            print(f"Initial {step} residual: {r:,}; starting simulated optical search.")
        # Once the approximate optical noise floor is reached, hand off to
        # the exact digital repair instead of wasting optical proposals.
        stop_at = (int(3*optics.expected_noise_sd())
                   if args.mode == "auto" and args.repair_rounds else 0)
        mask, history, proposals = optical_search(
            w,target,mask,optics,args.iterations,args.batch,args.seed+300,args.quiet,stop_at)
        step = "simulated optical-ranked search + digital verification"
    if exact_sum(w,mask) != target and args.mode != "optical" and args.repair_rounds:
        old_gap = abs(exact_sum(w,mask)-target)
        repaired, repair_trials = repair_exact(w,target,mask,args.repair_rounds,args.seed+400,args.quiet)
        new_gap=abs(exact_sum(w,repaired)-target)
        if new_gap < old_gap:
            mask, step = repaired,"exact integer repair (single flips and signed pairs)"
            history.append((history[-1][0]+1,new_gap))
    if exact_sum(w,mask) != target and args.mode == "auto":
        baseline = greedy(w, target, values, counts)
        baseline_r = exact_sum(w, baseline)-target
        if abs(baseline_r) < abs(exact_sum(w, mask)-target):
            mask, step = baseline, "digital greedy fallback"
            history.append((history[-1][0]+1, abs(baseline_r)))
    if exact_sum(w,mask) != target and args.mode != "optical":
        witness, note = grouped_bitset(w,target,values,counts,args.dp_target_limit,args.dp_memory_mib)
        if not args.quiet:
            print(note)
        if witness is not None:
            mask, step = witness, "exact grouped bitset DP"
            history.append((history[-1][0]+1, 0))
        elif note == "DP proved infeasible":
            proof, step = True, note
        else:
            step = "best candidate; "+note
    recovered = exact_sum(w,mask)
    residual = recovered-target
    # This is the independent final readout test; verification does not use it.
    rb = optics.residuals(mask)
    measured_samples = [float(optics.measure(rb)) for _ in range(args.readout_repeats)]
    verified = residual == 0
    result = {"status":"exact witness verified" if verified else
              "proven infeasible" if proof else "not found (best candidate only)",
              "verified":verified, "method":step,"n":len(w), "total_weight":total,
              "target":target, "selected":int(mask.sum()),"computed_sum":recovered,
              "exact_residual":residual,
              "simulated_optical_residual_mean":float(np.mean(measured_samples)),
              "simulated_optical_residual_sd":float(np.std(measured_samples)),
              "predicted_single_readout_sd":optics.expected_noise_sd(),
              "tile_size":args.tile_size,"tiles":len(optics.starts),
              "optical_proposals_simulated":proposals, "exact_repair_rounds_used":repair_trials,
              "elapsed_seconds":time.perf_counter()-start,
              "optical_hardware_connected":False}
    return result, mask, history, optics


def save_selected_indices_json(path, indices, result):
    """Stream zero-based index array with verification and dataset metadata."""
    metadata = {
        "index_base": 0,
        "verified": result["verified"],
        "status": result["status"],
        "dataset": result["dataset"],
        "n": result["n"],
        "target": result["target"],
        "computed_sum": result["computed_sum"],
        "exact_residual": result["exact_residual"],
        "selected_count": len(indices),
    }
    with path.open("w", encoding="utf-8") as f:
        # Write index batches to avoid constructing a huge Python list at once.
        f.write(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False)[:-2])
        f.write(',\n  "selected_indices": [')
        first = True
        for offset in range(0, len(indices), 256):
            chunk = json.dumps(indices[offset:offset+256].tolist(), separators=(",", ":"))[1:-1]
            f.write(("\n    " if first else ",\n    ") + chunk)
            first = False
        f.write(("\n  " if not first else "") + "]\n}\n")


def make_plot(path, fields, history, result):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("For --plot install matplotlib: python -m pip install matplotlib")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for bit, field in enumerate(fields):
        axes[bit].imshow(np.angle(field), cmap="twilight", vmin=-np.pi, vmax=np.pi,
                         extent=(-1,1,-1,1), origin="lower")
        axes[bit].set_title(f"Simulated vortex state {bit}")
        axes[bit].set_xlabel("x")
        axes[bit].set_ylabel("y")
    if history:
        a,b = zip(*history)
        axes[2].step(a,b,where="post",color="teal")
        axes[2].set_yscale("symlog",linthresh=1)
    else:
        axes[2].text(.5,.5,"No feasible search range",ha="center",va="center",
                     transform=axes[2].transAxes)
    axes[2].set_title("Best exact residual")
    axes[2].set_xlabel("Search step")
    axes[2].set_ylabel("|sum - target|")
    fig.suptitle(f"SIMULATION | {result['n']:,} decisions | {result['status']}")
    fig.savefig(path,dpi=160)
    plt.close(fig)


def self_test(args):
    geometry, _ = geometry_test()
    assert [g["decoded_bit"] for g in geometry] == [0,1], geometry
    rng = np.random.default_rng(123)
    for _ in range(100):
        n = int(rng.integers(1,15))
        w = rng.integers(0,40,n,dtype=np.int64)
        t = int(rng.integers(0,int(w.sum())+4))
        vals, counts = groups(w)
        got, note = grouped_bitset(w,t,vals,counts,10000)
        can = {0}
        for x in w:
            can |= {z+int(x) for z in can}
        assert (got is not None) == (t in can), (w,t,note)
        if got is not None:
            assert exact_sum(w,got) == t
    # Test four-phase residual model without noise and with multiple tiles.
    w = rng.integers(1,1000,101,dtype=np.int64)
    mask = rng.random(len(w)) < .5
    t = exact_sum(w,mask)-17
    opt = TiledOptics(w,t,13,0,8)
    assert abs(float(opt.measure(opt.residuals(mask)))-17) < 1e-8
    # A known greedy trap that needs exact DP: 8+2 cannot hit 11, 6+5 can.
    w = np.array([8,6,5,2],dtype=np.int64)
    vals, counts = groups(w)
    witness, note = grouped_bitset(w,11,vals,counts,10000)
    assert witness is not None and exact_sum(w,witness) == 11
    # Exact signed-pair check (including duplicate values) against exhaustive
    # one/two flips on small random instances.
    for _ in range(200):
        n = int(rng.integers(1,20))
        w = rng.integers(0,30,n,dtype=np.int64)
        m = rng.random(n) < .5
        d = int(rng.integers(-60,61))
        from itertools import combinations
        signed = np.where(m,-w,w)
        possible = d == 0 or any(int(x.sum()) == d for k in (1,2)
                        for ids in combinations(range(n),k) for x in [signed[list(ids)]])
        flips = close_one_or_two(w,m,d,np.argsort(w,kind="stable"))
        assert (flips is not None) == possible,(w,m,d,flips)
        if flips is not None:
            assert len(set(flips))==len(flips)
            assert sum(int(signed[i]) for i in flips)==d
    print("PASS: 200 signed-pair search comparisons; two vortex states, 100 exact DP/brute-force comparisons, "
          "multi-tile four-phase recovery, and greedy-trap witness.")


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n",type=int,default=1_000_000,help="generated decision count")
    p.add_argument("--max-weight",type=int,default=1000)
    p.add_argument("--target",type=int,help="default: half the total weight, rounded down")
    p.add_argument("--input",type=Path,help="headerless CSV/TXT, JSON integer list, or 1D integer NPY")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--mode",choices=("auto","optical","exact"),default="auto",
                   help="auto: simulated optical search, exact integer repair, greedy/DP fallback; optical: random start, no fallback; exact: greedy/repair/DP")
    p.add_argument("--tile-size",type=int,default=4096,help="simulated decisions per optical tile")
    p.add_argument("--noise",type=float,default=1e-6,help="simulated intensity noise SD")
    p.add_argument("--iterations",type=int,default=1500)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--repair-rounds",type=int,default=8,help="exact signed-pair repair restarts (auto/exact modes)")
    p.add_argument("--dp-target-limit",type=int,default=2_000_000)
    p.add_argument("--dp-memory-mib",type=int,default=128)
    p.add_argument("--readout-repeats",type=int,default=20)
    p.add_argument("--output",type=Path,default=Path("subset_result.json"))
    p.add_argument("--indices",type=Path,default=Path("selected_indices.json"),help="JSON output containing zero-based selected indices")
    p.add_argument("--plot",type=Path,help="optional PNG chart (requires matplotlib)")
    p.add_argument("--quiet",action="store_true")
    p.add_argument("--self-test",action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test(a)
        return
    if (a.n < 1 or a.max_weight < 1 or a.tile_size < 1 or a.iterations < 0 or
        a.batch < 1 or a.repair_rounds < 0 or a.dp_target_limit < 0 or a.dp_memory_mib < 1 or
        a.readout_repeats < 1 or not math.isfinite(a.noise) or a.noise < 0 or a.seed < 0):
        p.error("Invalid size, seed, noise, or budget argument.")
    if not a.input and a.n*a.max_weight > MAX_TOTAL:
        p.error("Generated weights could exceed the int64 safety limit.")
    try:
        w = read_weights(a.input) if a.input else np.random.default_rng(a.seed).integers(
            1,a.max_weight+1,a.n,dtype=np.int64)
    except (ValueError, TypeError, OverflowError, OSError) as exc:
        p.error(str(exc))
    target = int(w.sum(dtype=np.int64))//2 if a.target is None else a.target
    print(f"TEICHMÜLLER HYBRID SUBSET SOLVER | SIMULATION ONLY | N={len(w):,}")
    geom, fields = geometry_test(a.seed)
    for g in geom:
        print(f"Geometry bit {g['commanded_bit']} -> {g['decoded_bit']} | "
              f"positive vortices = {g['detected_positive_vortices']} | "
              f"cross-ratio error = {g['absolute_error']}")
    result, mask, history, optics = run(w,target,a)
    result["geometry_test"] = geom
    result["dataset"] = ({"type":"file","path":str(a.input)} if a.input else
                         {"type":"generated","seed":a.seed,"n":len(w),
                          "min_weight":1,"max_weight":a.max_weight,
                          "generator":"numpy.random.default_rng"})
    if mask is not None and result["verified"]:
        ind = np.flatnonzero(mask)
        # Verify actual unique input indices, not merely a cached residual.
        if len(ind) and (ind[0] < 0 or ind[-1] >= len(w) or np.any(np.diff(ind)<=0)):
            raise RuntimeError("Invalid witness indices.")
        if int(w[ind].sum(dtype=np.int64)) != target or result["computed_sum"] != target:
            raise RuntimeError("Final index verification failed.")
        # Only independently verified witnesses enter the selected-index file.
        save_selected_indices_json(a.indices,ind,result)
        result["indices_file"] = str(a.indices)
        result["indices_type"] = "exact witness"
    else:
        # Never leave a stale witness from an earlier run or publish a near miss.
        empty = {"index_base":0,"verified":False,"status":result["status"],
                 "dataset":result["dataset"],"n":len(w),"target":target,
                 "computed_sum":None,"exact_residual":None,
                 "best_candidate_residual":result.get("exact_residual"),
                 "selected_count":0,"selected_indices":[]}
        a.indices.write_text(json.dumps(empty,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        result["indices_file"] = str(a.indices)
        result["indices_type"] = "no exact witness; empty index array"
    a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    if a.plot:
        make_plot(a.plot,fields,history,result)
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    print(f"Saved report: {a.output}")


if __name__ == "__main__":
    main()
