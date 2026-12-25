"""Focused micro-benchmark suite for Wave 1..4 tracking (single-pair, batch 1T/18T, Scoring, seeded)."""

from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from karan import (
    Aligner,
    Costs,
    Mode,
    Placement,
    Scoring,
    Seed,
    Ties,
    LongAligner,
    LongPreset,
    align,
    alignments,
    distance,
    distances,
    score,
    scores,
    search,
)
from karan.common import DeviceScope
from karan.device_edit import device_edit_distances
from karan.gotoh import AffineGapCosts
from karan.ksw2 import KswBuffers, KswResult, ksw_extd2
from karan.long_fill import KSW_L, KSW_W, gen_mat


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


def make_nt4_bytes(length: Int, seed_val: UInt64) -> List[UInt8]:
    var out = List[UInt8](capacity=length)
    var state = seed_val
    for _ in range(length):
        state = state * 6364136223846793005 + 1442695040888963407
        out.append(UInt8(state >> 62))
    return out^


def mutate_nt4_bytes(src: List[UInt8], start: Int, length: Int, every: Int, seed_val: UInt64) -> List[UInt8]:
    var out = List[UInt8](capacity=length)
    var state = seed_val
    for i in range(length):
        var b = src[start + i]
        if every > 0 and i % every == every // 2:
            state = state * 6364136223846793005 + 1442695040888963407
            var alt = UInt8((state >> 2) & 3)
            out.append(alt if alt != b else UInt8(((state >> 2) + 1) & 3))
        else:
            out.append(b)
    return out^


def rc_nt4_bytes(src: List[UInt8]) -> List[UInt8]:
    var n = len(src)
    var out = List[UInt8](capacity=n)
    for i in range(n - 1, -1, -1):
        var c = src[i]
        out.append(3 - c if c < 4 else 4)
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

    # 7. Seeded workspace reuse (10x on 1 Mb SV pair)
    t0 = perf_counter_ns()
    var sd_sink = 0
    for _ in range(10):
        var sd_r = aligner.align_seeded(
            Span(ref_b), Span(qry_b), Span(seeds), Costs.two_piece(6, 6, 2, 24, 1), Mode.GLOBAL
        )
        sd_sink += sd_r.value().cost if sd_r else -1
    t1 = perf_counter_ns()
    emit("seeded_reuse_1mb_10x", Float64(t1 - t0) * 1e-6, sd_sink)

    # 8. EditSpace (Profile + Frontier) reuse (50x alternating DNA & extended 10 kbp)
    var u_ref_ext = make_dna(10_000, 1111)
    var u_qry_ext = mutate_dna(u_ref_ext, 25, 2222)
    var u_ref_n_b = make_dna_bytes(10_000, 1111)
    var u_qry_n_b = make_dna_bytes(10_000, 2222)
    u_ref_n_b[500] = UInt8(ord("N"))
    u_qry_n_b[700] = UInt8(ord("N"))
    var u_ref_n = String(unsafe_from_utf8=u_ref_n_b)
    var u_qry_n = String(unsafe_from_utf8=u_qry_n_b)
    var edit_al = Aligner(warm=False)
    t0 = perf_counter_ns()
    var e_sink = 0
    for it in range(50):
        if (it & 1) == 0:
            e_sink += edit_al.distance(u_ref_ext, u_qry_ext)
        else:
            e_sink += edit_al.distance(u_ref_n, u_qry_n)
    t1 = perf_counter_ns()
    emit("edit_reuse_10k_50x", Float64(t1 - t0) * 1e-6, e_sink)

    # 9. Large scoring linear_path (8 kbp) 1T vs 18T
    var sc_r8 = make_dna(8_000, 7777)
    var sc_q8 = mutate_dna(sc_r8, 14, 8888)
    t0 = perf_counter_ns()
    var lin8_1 = align(sc_r8, sc_q8, scoring, Mode.GLOBAL, placement=Placement.on_cpu(1), max_memory=1024)
    t1 = perf_counter_ns()
    emit("scoring_linear_8k_1t", Float64(t1 - t0) * 1e-6, lin8_1.score)

    t0 = perf_counter_ns()
    var lin8_18 = align(sc_r8, sc_q8, scoring, Mode.GLOBAL, placement=Placement.on_cpu(18), max_memory=1024)
    t1 = perf_counter_ns()
    emit("scoring_linear_8k_18t", Float64(t1 - t0) * 1e-6, lin8_18.score)

    # 10. Local scores batch (20k x 150 bp) 1T vs 18T
    var sc_dna = Scoring.dna()
    t0 = perf_counter_ns()
    var bl1 = scores(s_refs, s_qrys, sc_dna, Mode.local(), placement=Placement.on_cpu(1))
    t1 = perf_counter_ns()
    emit("batch_local_20k_1t", Float64(t1 - t0) * 1e-6, bl1[0])

    t0 = perf_counter_ns()
    var bl18 = scores(s_refs, s_qrys, sc_dna, Mode.local(), placement=Placement.on_cpu(18))
    t1 = perf_counter_ns()
    emit("batch_local_20k_18t", Float64(t1 - t0) * 1e-6, bl18[0])

    # 11. LongAligner batch (36 x 10 kbp, forward & reverse) 1T vs 18T
    var la_ref = make_nt4_bytes(100_000, 31415)
    var la_qrys = List[List[UInt8]](capacity=36)
    var la_seeds = List[List[Seed]](capacity=36)
    for qi in range(36):
        var rstart = (qi * 2_000) % 85_000
        var qfwd = mutate_nt4_bytes(la_ref, rstart, 10_000, 40, UInt64(40_000 + qi))
        var is_rc = (qi & 1) == 1
        var s_list = List[Seed](capacity=200)
        for pos in range(0, 10_000 - 15, 50):
            var ok = True
            for k in range(15):
                if qfwd[pos + k] != la_ref[rstart + pos + k]:
                    ok = False
                    break
            if ok:
                var qpos = (10_000 - pos - 15) if is_rc else pos
                s_list.append(Seed(rstart + pos, qpos, 15, is_rc, False))
        la_qrys.append(rc_nt4_bytes(qfwd) if is_rc else qfwd^)
        la_seeds.append(s_list^)
    var preset = LongPreset.map_ont()
    t0 = perf_counter_ns()
    var la1 = LongAligner.align_batch(Span(la_ref), la_qrys, la_seeds, preset, threads=1)
    t1 = perf_counter_ns()
    emit("long_align_batch_1t", Float64(t1 - t0) * 1e-6, len(la1[0]))

    t0 = perf_counter_ns()
    var la18 = LongAligner.align_batch(Span(la_ref), la_qrys, la_seeds, preset, threads=18)
    t1 = perf_counter_ns()
    emit("long_align_batch_18t", Float64(t1 - t0) * 1e-6, len(la18[0]))

    # 12. Large short-read batch (200k x 150 bp) 1T vs 18T
    comptime N_LARGE = 200_000
    var l_refs = List[String](capacity=N_LARGE)
    var l_qrys = List[String](capacity=N_LARGE)
    for i in range(N_LARGE):
        var idx = i % N_SHORT
        l_refs.append(s_refs[idx])
        l_qrys.append(s_qrys[idx])
    t0 = perf_counter_ns()
    var bd200_1 = distances(l_refs, l_qrys, Costs.edit(), Mode.GLOBAL, threads=1)
    t1 = perf_counter_ns()
    emit("batch_unit_dist_200k_1t", Float64(t1 - t0) * 1e-6, bd200_1[0].value())

    t0 = perf_counter_ns()
    var bd200_18 = distances(l_refs, l_qrys, Costs.edit(), Mode.GLOBAL, threads=18)
    t1 = perf_counter_ns()
    emit("batch_unit_dist_200k_18t", Float64(t1 - t0) * 1e-6, bd200_18[0].value())

    # 13. KSW2 gap-fill kernel (2000 x 60x60 + 200 x 250x250)
    var kq60 = make_nt4_bytes(60, 11)
    var kt60 = make_nt4_bytes(60, 22)
    var kq250 = make_nt4_bytes(250, 33)
    var kt250 = make_nt4_bytes(250, 44)
    var kmat = gen_mat(2, 4, 1)
    var kbuf = KswBuffers()
    var kez = KswResult()
    ksw_extd2[KSW_L, KSW_W](Span(kq60), Span(kt60), 5, Span(kmat), 4, 2, 24, 1, 500, 400, 0, 0, kbuf, kez)
    t0 = perf_counter_ns()
    var k_sink = 0
    for _ in range(2_000):
        ksw_extd2[KSW_L, KSW_W](Span(kq60), Span(kt60), 5, Span(kmat), 4, 2, 24, 1, 500, 400, 0, 0, kbuf, kez)
        k_sink += kez.score
    for _ in range(200):
        ksw_extd2[KSW_L, KSW_W](Span(kq250), Span(kt250), 5, Span(kmat), 4, 2, 24, 1, 500, 400, 0, 0, kbuf, kez)
        k_sink += kez.score
    t1 = perf_counter_ns()
    emit("ksw_extd2_gaps_2000x", Float64(t1 - t0) * 1e-6, k_sink)

    # 14. INFIX batch with Ties.RIGHT (4,000 pairs) at 18T
    t0 = perf_counter_ns()
    var bi18_r = alignments(i_refs, i_qrys, affine, Mode.INFIX, ties=Ties.RIGHT, threads=18)
    t1 = perf_counter_ns()
    emit("batch_infix_aln_4k_right_18t", Float64(t1 - t0) * 1e-6, bi18_r[0].cost)

    # 15. Scoring local score-only (3k bp) isolating swept_cells
    t0 = perf_counter_ns()
    var sls = score(sc_r, sc_q, scoring, Mode.local(), placement=Placement.on_cpu(1))
    t1 = perf_counter_ns()
    emit("scoring_local_score_3k_1t", Float64(t1 - t0) * 1e-6, sls)

    # 16. Warm Metal GPU benchmarks (when accelerator is present)
    if DeviceContext.number_of_devices() > 0:
        var gpu_scope = DeviceScope(0)
        var gw_e = device_edit_distances(gpu_scope, s_refs, s_qrys, 18)
        t0 = perf_counter_ns()
        var g_e = device_edit_distances(gpu_scope, s_refs, s_qrys, 18)
        t1 = perf_counter_ns()
        emit("gpu_edit_20k_warm", Float64(t1 - t0) * 1e-6, g_e[0] + (gw_e[0] - gw_e[0]))

        var gw_l = scores(i_refs, i_qrys, sc_dna, Mode.local(), placement=Placement.on_gpu(0, 18))
        t0 = perf_counter_ns()
        var g_l = scores(i_refs, i_qrys, sc_dna, Mode.local(), placement=Placement.on_gpu(0, 18))
        t1 = perf_counter_ns()
        emit("gpu_local_4k_warm", Float64(t1 - t0) * 1e-6, g_l[0] + (gw_l[0] - gw_l[0]))
