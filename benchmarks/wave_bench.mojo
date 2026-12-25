"""Focused micro-benchmark suite for Wave 1..4 tracking (single-pair, batch 1T/18T, Scoring, seeded)."""

from std.time import perf_counter_ns
from karan import (
    Aligner,
    Costs,
    Mode,
    Placement,
    Scoring,
    Seed,
    align,
    alignments,
    distance,
    distances,
    search,
)
from karan.gotoh import AffineGapCosts


def make_dna(length: Int, seed_val: UInt64) -> String:
    var out = List[UInt8](capacity=length)
    var state = seed_val
    comptime LETTERS = "ACGT"
    for _ in range(length):
        state = state * 6364136223846793005 + 1442695040888963407
        out.append(LETTERS.as_bytes()[Int(state >> 62)])
    return String(unsafe_from_utf8=out)


def make_dna_bytes(length: Int, seed_val: UInt64) -> List[UInt8]:
    var out = List[UInt8](capacity=length)
    var state = seed_val
    comptime LETTERS = "ACGT"
    for _ in range(length):
        state = state * 6364136223846793005 + 1442695040888963407
        out.append(LETTERS.as_bytes()[Int(state >> 62)])
    return out^


def mutate_dna(src: String, every: Int, seed_val: UInt64) -> String:
    var b = src.as_bytes()
    var out = List[UInt8](capacity=len(b))
    var state = seed_val
    comptime LETTERS = "ACGT"
    for i in range(len(b)):
        if every > 0 and i % every == every // 2:
            state = state * 6364136223846793005 + 1442695040888963407
            var kind = Int(state >> 62)
            if kind == 0:
                continue
            elif kind == 1:
                out.append(b[i])
                out.append(LETTERS.as_bytes()[Int(state & 3)])
            else:
                var alt = LETTERS.as_bytes()[Int((state >> 2) & 3)]
                out.append(alt if alt != b[i] else LETTERS.as_bytes()[Int(((state >> 2) + 1) & 3)])
        else:
            out.append(b[i])
    return String(unsafe_from_utf8=out)


def emit(name: String, ms: Float64, sink: Int):
    print(name, "\t", ms, "\t", sink)


def main() raises:
    # 1. Unit-cost single-pair global & infix
    var u_ref = make_dna(10_000, 101)
    var u_qry = mutate_dna(u_ref, 25, 202)
    var u_infix_ref = make_dna(30_000, 303)
    var u_infix_qry = mutate_dna(String(u_infix_ref[byte=10_000:14_000]), 25, 404)
    var t0 = perf_counter_ns()
    var d_u = distance(u_ref, u_qry)
    var t1 = perf_counter_ns()
    emit("unit_global_10k_1t", Float64(t1 - t0) * 1e-6, d_u)

    t0 = perf_counter_ns()
    var d_in = distance(u_infix_ref, u_infix_qry, Costs.edit(), Mode.INFIX)
    t1 = perf_counter_ns()
    emit("unit_infix_30k_4k_1t", Float64(t1 - t0) * 1e-6, d_in)

    # 2. Short-read batches (20,000 pairs x 150 bp) at 1T and 18T (unit + affine + two-piece)
    comptime N_SHORT = 20_000
    var s_refs = List[String](capacity=N_SHORT)
    var s_qrys = List[String](capacity=N_SHORT)
    for i in range(N_SHORT):
        var r = make_dna(150, UInt64(10_000 + i))
        var q = mutate_dna(r, 30, UInt64(50_000 + i))
        s_refs.append(r^)
        s_qrys.append(q^)

    t0 = perf_counter_ns()
    var bd1 = distances(s_refs, s_qrys, Costs.edit(), Mode.GLOBAL, threads=1)
    t1 = perf_counter_ns()
    emit("batch_unit_dist_20k_1t", Float64(t1 - t0) * 1e-6, bd1[0].value())

    t0 = perf_counter_ns()
    var bd18 = distances(s_refs, s_qrys, Costs.edit(), Mode.GLOBAL, threads=18)
    t1 = perf_counter_ns()
    emit("batch_unit_dist_20k_18t", Float64(t1 - t0) * 1e-6, bd18[0].value())

    var affine = Costs.affine(4, 6, 2)
    t0 = perf_counter_ns()
    var ba1 = alignments(s_refs, s_qrys, affine, Mode.GLOBAL, threads=1)
    t1 = perf_counter_ns()
    emit("batch_affine_aln_20k_1t", Float64(t1 - t0) * 1e-6, ba1[0].cost)

    t0 = perf_counter_ns()
    var ba18 = alignments(s_refs, s_qrys, affine, Mode.GLOBAL, threads=18)
    t1 = perf_counter_ns()
    emit("batch_affine_aln_20k_18t", Float64(t1 - t0) * 1e-6, ba18[0].cost)

    # 3. INFIX batch (4,000 pairs) at 1T and 18T
    var i_refs = List[String](capacity=4_000)
    var i_qrys = List[String](capacity=4_000)
    for i in range(4_000):
        var r = make_dna(240 + (i % 10) * 40, UInt64(90_000 + i))
        var q = mutate_dna(String(r[byte=30:190]), 32, UInt64(120_000 + i))
        i_refs.append(r^)
        i_qrys.append(q^)

    t0 = perf_counter_ns()
    var bi1 = alignments(i_refs, i_qrys, affine, Mode.INFIX, threads=1)
    t1 = perf_counter_ns()
    emit("batch_infix_aln_4k_1t", Float64(t1 - t0) * 1e-6, bi1[0].cost)

    t0 = perf_counter_ns()
    var bi18 = alignments(i_refs, i_qrys, affine, Mode.INFIX, threads=18)
    t1 = perf_counter_ns()
    emit("batch_infix_aln_4k_18t", Float64(t1 - t0) * 1e-6, bi18[0].cost)

    # 4. Scoring non-uniform table (global, local, forced linear_path 1T vs 18T)
    var matrix: List[Int8] = [4, -2, -1, -3, -2, 5, -3, -1, -1, -3, 4, -2, -3, -1, -2, 5]
    var scoring = Scoring("ACGT", matrix^, AffineGapCosts(-6, -2))
    var sc_r = make_dna(3_000, 777)
    var sc_q = mutate_dna(sc_r, 14, 888)
    t0 = perf_counter_ns()
    var sg = align(sc_r, sc_q, scoring, Mode.GLOBAL, placement=Placement.on_cpu(1))
    t1 = perf_counter_ns()
    emit("scoring_global_3k_1t", Float64(t1 - t0) * 1e-6, sg.score)

    t0 = perf_counter_ns()
    var sl = align(sc_r, sc_q, scoring, Mode.local(), placement=Placement.on_cpu(1))
    t1 = perf_counter_ns()
    emit("scoring_local_3k_1t", Float64(t1 - t0) * 1e-6, sl.score)

    t0 = perf_counter_ns()
    var lin1 = align(sc_r, sc_q, scoring, Mode.GLOBAL, placement=Placement.on_cpu(1), max_memory=1024)
    t1 = perf_counter_ns()
    emit("scoring_linear_3k_1t", Float64(t1 - t0) * 1e-6, lin1.score)

    t0 = perf_counter_ns()
    var lin18 = align(sc_r, sc_q, scoring, Mode.GLOBAL, placement=Placement.on_cpu(18), max_memory=1024)
    t1 = perf_counter_ns()
    emit("scoring_linear_3k_18t", Float64(t1 - t0) * 1e-6, lin18.score)

    # 5. search(..., aligned=True) 1T vs 18T
    var q_srch = make_dna(300, 555)
    t0 = perf_counter_ns()
    var sh1 = search(i_refs, q_srch, affine, Mode.local(2), best=400, aligned=True, threads=1)
    t1 = perf_counter_ns()
    emit("search_local_4k_1t", Float64(t1 - t0) * 1e-6, sh1[0].score)

    t0 = perf_counter_ns()
    var sh18 = search(i_refs, q_srch, affine, Mode.local(2), best=400, aligned=True, threads=18)
    t1 = perf_counter_ns()
    emit("search_local_4k_18t", Float64(t1 - t0) * 1e-6, sh18[0].score)

    # 6. Seed-anchored 1 Mb global alignment
    var n = 1_000_000
    var ref_b = make_dna_bytes(n, 12345)
    var qry_b = List[UInt8](capacity=n + 20_000)
    for i in range(300_000):
        qry_b.append(ref_b[i])
    var ins_b = make_dna_bytes(60_000, 99999)
    for i in range(len(ins_b)):
        qry_b.append(ins_b[i])
    for i in range(300_000, 700_000):
        qry_b.append(ref_b[i])
    for i in range(740_000, n):
        qry_b.append(ref_b[i])
    var seeds = List[Seed]()
    for i in range(0, 300_000 - 19, 250):
        seeds.append(Seed(i, i, 19, False, False))
    for i in range(300_000, 700_000 - 19, 250):
        seeds.append(Seed(i, i + 60_000, 19, False, False))
    for i in range(740_000, n - 19, 250):
        seeds.append(Seed(i, i + 20_000, 19, False, False))
    var aligner = Aligner(warm=False)
    t0 = perf_counter_ns()
    var sd = aligner.align_seeded(Span(ref_b), Span(qry_b), Span(seeds), Costs.two_piece(6, 6, 2, 24, 1), Mode.GLOBAL)
    t1 = perf_counter_ns()
    emit("seeded_global_1mb_1t", Float64(t1 - t0) * 1e-6, sd.value().cost if sd else -1)
