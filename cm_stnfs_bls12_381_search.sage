# -*- coding: utf-8 -*-
"""
CM-STNFS Ray Class Field Search for BLS12-381 over K = Q(omega)
===============================================================
Enumerates C_4 abelian extensions H / Q(omega) via PARI/GP class field theory
(Shimura CM / ray class fields), filters via Artin reciprocity for
whether pi_p = pi_CM(u)/(1 - omega) is inert, and ranks candidates by their
estimated total STNFS cost shift (in bits) relative to H_0 = Q(zeta_15). Follows
gbotrel's latest CM-STNFS but looks for possibly non-Galois ray class fields.

Usage:
    sage cm_stnfs_bls12_381_search.sage
"""

import math
import time
import numpy as np

# ==============================================================================
# 0. Parameters
# ==============================================================================
MAX_COND_NORM = 2000      # Max norm N(m) of conductor ideal m in Z[omega]
                         # (Conductor-discriminant formula may make it redundant)
MAX_ROOT_DISC = 10.5      # Pre-filter: skip fields with |Delta_H|^(1/8) > bound
                         # (Baseline Q(zeta_15) has |Delta|^(1/8) = 5.7924)
B_ALPHA       = 2000      # Prime bound for exact TNFS Murphy alpha
                         # (cna be raised for final precision on top candidates)
B_ZETA        = 1000      # Prime bound for 1 / zeta_H(2) base-primitivity
N_MC_VOR      = 25000    # Monte Carlo samples for Voronoi fraction f_Vor(H)
TOP_K_PRINT   = 25       # Number of top candidates to print

# Operating point from PR #5565 (v9 report)
LOG2_NF_0     = 537.5
LOG2_NG_0     = 662.4
LOG2_BF       = 74.40
LOG2_BG       = 74.76
ETA_COLL      = 0.77     # Collection share of opened-run cost (~2^105.70 / 2^106.08)

# Optional soft penalty (bits) for algebraic/engineering overhead of h_H > 1
# Set to 0.0 for pure mathematical yield-only ranking.
CLASS_NO_PENALTY_PER_LOG2 = 0.0

# ==============================================================================
# 1. BLS12-381 Constants & Base CM Field K = Q(omega)
# ==============================================================================
u = ZZ(-0xd201000000010000)
F_u = u**6 - 2*u**5 + 2*u**3 + u + 1
# assert F_u % 3 == 0
p = F_u // 3
# assert is_prime(p)
r = u**4 - u**2 + 1
# assert is_prime(r)

# Root of omega^2 + omega + 1 = 0 mod p corresponding to pi_CM(u) = 0 (mod p)
omega_pi_mod_p = ZZ(((u**3 - u**2 - u) * inverse_mod(u + 1, p)) % p)
assert (omega_pi_mod_p**2 + omega_pi_mod_p + 1) % p == 0

# Base field K = Q(omega)
R_t.<t> = QQ[]
K.<w> = NumberField(t**2 + t + 1)
pi_CM = (u**3 - u**2 - u) - w*(u + 1)
assert pi_CM.norm() == 3 * p

# Crucial: (1 - w) | pi_CM(u), so pi_p = pi_CM/(1 - w) is the exact prime
# element of norm p in Z[w], coprime to EVERY small conductor m (even 3 | N(m)).
pi_p = pi_CM / (1 - w)
assert pi_p in K.maximal_order() and pi_p.norm() == p
pi_p_ideal = K.ideal(pi_p)
pi_p_hnf = pi_p_ideal.pari_hnf()

# PARI bnf for K = Q(omega) (basis-consistent with K.ideal().pari_hnf())
bnf_K = K.pari_bnf()
gp_get_cyc = pari('x -> x.cyc')
gp_get_no  = pari('x -> x.no')
gp_get_tu  = pari('x -> x.tu[1]')
gp_get_reg = pari('x -> x.reg')

# Pre-generate fixed Dirichlet(1,1,1,1) samples for deterministic f_Vor(H)
_rng = np.random.default_rng(int(20261202))
_exp_samples = _rng.exponential(1.0, size=(int(N_MC_VOR), int(4)))
_t_samples = _exp_samples / np.sum(_exp_samples, axis=1, keepdims=True)
_log_t = np.log(_t_samples)
_Y_VOR = _log_t - np.mean(_log_t, axis=1, keepdims=True)  # zero-sum log vectors

# Pre-generate small integer grid {-2,-1,0,1,2}^3 \ {0} for exact 3D Voronoi test
_GRID_3D = np.array(
    [[i, j, k] for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)
     if not (i == 0 and j == 0 and k == 0)],
    dtype=np.float64
)

pi_p_bar_hnf = K.ideal(pi_p.conjugate()).pari_hnf()
# ==============================================================================
# 2. Helper Functions: Voronoi Density, Primitivity, Exact Alpha, 2-Adic Jensen
# ==============================================================================

def compute_unit_voronoi_stats(H, bnf_H):
    """
    Compute:
      w_H    : #mu(H) (torsion unit group order)
      reg_H  : regulator R_H
      f_vor  : fraction of Q_CM(a) <= 1 ball lying in Voronoi fundamental domain
               F_Vor of the rank-3 free unit lattice in log-embedding space.
    """
    w_H = ZZ(gp_get_tu(bnf_H))
    reg_H = float(gp_get_reg(bnf_H))

    # bnf_H[2] is PARI's (r1+r2) x (r1+r2-1) = 4 x 3 complex log-embedding matrix
    # whose real part has entries 2*ln|sigma_m(eps_j)| = ln(|sigma_m(eps_j)|^2).
    M_log = np.array(
        [[float(bnf_H[2][j][m].real()) for m in range(4)] for j in range(3)],
        dtype=np.float64
    )
    # Self-verify against regulator R_H = |det(first 3 cols)|
    det3 = abs(np.linalg.det(M_log[:, :3]))
    if det3 > 0 and abs(det3 - reg_H) / max(reg_H, 1e-12) > 1e-2:
        # Rescale if any PARI version uses ln|sigma| instead of 2*ln|sigma|
        scale = (reg_H / det3) ** (1.0 / 3.0)
        M_log *= scale

    # Center each basis vector to exact zero sum (numerical cleanliness)
    M_log -= np.mean(M_log, axis=1, keepdims=True)

    # LLL-reduce the 3x4 unit lattice using its 3x3 Gram matrix in PARI
    G = M_log @ M_log.T
    U = np.array(pari(matrix(RDF, G)).qflllgram().sage(), dtype=np.float64)
    B_red = U.T @ M_log  # 3 x 4 LLL-reduced basis

    # Test 2 * y . w <= ||w||^2 for all small lattice vectors w in B_red
    W = _GRID_3D @ B_red  # 124 x 4
    W_norm2 = np.sum(W * W, axis=1)
    dots = 2.0 * (_Y_VOR @ W.T)
    in_vor = np.all(dots <= W_norm2[None, :] + 1e-12, axis=1)
    f_vor = float(np.mean(in_vor))
    return w_H, reg_H, max(f_vor, 1e-9)


def compute_base_primitivity(H, bound=B_ZETA):
    """Approximate f_prim(H) = 1 / zeta_H(2) = prod_{N(q) <= bound} (1 - N(q)^-2)."""
    prod_val = 1.0
    for ell in primes(bound + 1):
        for q_id, _ in H.factor(ell):
            Nq = int(q_id.norm())
            if Nq <= bound * bound:
                prod_val *= (1.0 - 1.0 / (float(Nq) * float(Nq)))
    return prod_val


def _uniformizer_integral(q_id):
    """Return an integral uniformizer pi in O_H with exact valuation 1 at q_id."""
    g1, g2 = q_id.gens_two()
    for cand in (g2, g1, g1 + g2):
        if cand != 0 and cand.valuation(q_id) == 1:
            return cand
    return q_id.number_field().uniformizer(q_id, 'positive')


def _avg_val_affine_recursive(P, q_id, k_res, pi, q_norm, depth=0, max_depth=24):
    """
    Exact recursive q-adic lifting for E_{x in O_{H,q}}[v_q(P(x))].
    Follows the Guillevic-Singh (2021) / CADO-NFS lifting tree over O_H.
    """
    R_k = k_res['x']
    coeffs_bar = [k_res(c) for c in P.list()]
    P_bar = R_k(coeffs_bar)
    if P_bar == 0:
        return 0.0

    roots = P_bar.roots(multiplicities=False)
    if not roots:
        return 0.0

    P_bar_der = P_bar.derivative()
    total = 0.0
    x_var = P.parent().gen()

    for r0 in roots:
        if P_bar_der(r0) != 0:
            # Simple root: exact Hensel geometric series (1/q) * (q/(q-1)) = 1/(q-1)
            total += 1.0 / (q_norm - 1.0)
        else:
            # Multiple root: lift x = r0_lift + pi * y and recurse
            if depth >= max_depth:
                total += 1.0 / (q_norm - 1.0)
                continue
            r0_lift = k_res.lift(r0)
            P_shifted = P(r0_lift + pi * x_var)
            # Compute minimum q-adic valuation of shifted coefficients
            vals = [c.valuation(q_id) for c in P_shifted.list() if c != 0]
            if not vals:
                continue
            v0 = min(vals)
            # Divide out pi^v0 (remains q-integral in O_{H,q})
            pi_inv_v0 = pi ** (-v0)
            P_next = P_shifted * pi_inv_v0
            sub_val = _avg_val_affine_recursive(
                P_next, q_id, k_res, pi, q_norm, depth + 1, max_depth
            )
            total += (float(v0) + sub_val) / float(q_norm)
    return total


def tnfs_alpha_exact(H, s_poly, B=B_ALPHA):
    """
    Exact maximal-order TNFS Murphy alpha(s, H) in natural log units:
      alpha(s, H) = sum_{ell <= B} (1/(ell - 1) - E_prim[v_ell(N_s(a,b))]) * ln(ell)
    where s_poly in O_H[x] is monic (so the point at infinity contributes 0).
    Negative alpha => more small prime divisors than random integers (BETTER).
    """
    disc_s = s_poly.discriminant()
    alpha_sum = 0.0

    for ell in primes(B + 1):
        ell_f = float(ell)
        exp_val_ell = 0.0
        for q_id, _ in H.factor(ell):
            f_q = int(q_id.residue_class_degree())
            q_norm = int(q_id.norm())
            k_res = q_id.residue_field()

            if not q_id.divides(disc_s):
                # Good prime ideal: all roots in F_q are simple
                R_k = k_res['x']
                s_bar = R_k([k_res(c) for c in s_poly.list()])
                n_roots = len(s_bar.roots(multiplicities=False))
                if n_roots > 0:
                    exp_val_ell += f_q * (n_roots * float(q_norm)) / (float(q_norm)**2 - 1.0)
            else:
                # Bad/ramified prime ideal: exact recursive q-adic Hensel lifting
                pi = _uniformizer_integral(q_id)
                e_aff = _avg_val_affine_recursive(s_poly, q_id, k_res, pi, q_norm)
                # Fraction of primitive pairs with b not in q_id is q/(q+1);
                # monic s_poly guarantees b in q_id contributes 0.
                exp_val_ell += f_q * (float(q_norm) / (float(q_norm) + 1.0)) * e_aff

        alpha_sum += (1.0 / (ell_f - 1.0) - exp_val_ell) * math.log(ell_f)

    return alpha_sum


def compute_2adic_jensen_bonus(H, log2_Ng_base=LOG2_NG_0, log2_Bg=LOG2_BG):
    """
    Exact Jensen convexity bonus (in bits of yield) from stratifying a into
    exact 2-adic classes modulo 2*O_H for g_hom(a,b) = a^3 - u*w^2*b^3 (2^16 | u).
    Avoids double counting with alpha_2(g, H) by normalizing against rho at E[v2].
    """
    dist = {0: 1.0}  # {v2_val: probability}
    for P_id, e_i in H.factor(2):
        f_i = int(P_id.residue_class_degree())
        q_i = float(1 << f_i)
        cap = 16 * int(e_i)
        # Distribution of f_i * min(3*v_P(a), 16*e_i) over base-primitive (a, b)
        p_nz = 1.0 / (q_i + 1.0)
        local = {0: 1.0 - p_nz}
        rem_prob = p_nz
        for k in range(1, 7):
            pk = p_nz * (1.0 - 1.0 / q_i) * (q_i ** (-(k - 1)))
            rem_prob -= pk
            v_add = f_i * min(3 * k, cap)
            local[v_add] = local.get(v_add, 0.0) + pk
        if rem_prob > 0:
            v_add = f_i * min(3 * 7, cap)
            local[v_add] = local.get(v_add, 0.0) + rem_prob

        # Convolve across independent primes above 2
        new_dist = {}
        for v1, p1 in dist.items():
            for v2, p2 in local.items():
                new_dist[v1 + v2] = new_dist.get(v1 + v2, 0.0) + p1 * p2
        dist = new_dist

    mean_v2 = sum(v * prob for v, prob in dist.items())
    # Evaluate E[rho((Ng_odd - v2)/log2_Bg)] vs rho((Ng_odd - mean_v2)/log2_Bg)
    # where Ng_odd = log2_Ng_base + mean_v2
    rho_at_mean = float(dickman_rho(RR(log2_Ng_base / log2_Bg)))
    exp_rho = 0.0
    for v, prob in dist.items():
        u_v = (log2_Ng_base + mean_v2 - v) / log2_Bg
        exp_rho += prob * float(dickman_rho(RR(u_v)))
    jensen_bits = math.log2(exp_rho / rho_at_mean)
    return jensen_bits, mean_v2


def find_valid_omega_in_H(H):
    """
    Find a root omega_H of t^2 + t + 1 = 0 in H such that the prime ideal
    p_H = (p, omega_H - omega_pi_mod_p) has residue field F_{p^4} (degree 4
    irreducible factor of P_H mod p) and g(x) = x^3 - u*omega_H^2 is irreducible
    over F_{p^4}. Returns omega_H or None.
    """
    R_H.<T> = H[]
    w_roots = (T**2 + T + 1).roots(multiplicities=False)
    if len(w_roots) != 2:
        return None

    Fp = GF(p)
    R_fp.<Y> = Fp[]
    P_mod_p = R_fp([Fp(c) for c in H.defining_polynomial().list()])

    # Quick global check: (u * omega_pi^2)^((p-1)/3) != 1 in F_p ensures
    # x^3 - u*omega_pi^2 is irreducible over F_{p^4} (since 4 = 1 mod 3).
    alpha_mod_p = Fp(u) * (Fp(omega_pi_mod_p) ** 2)
    if alpha_mod_p ** ((p - 1) // 3) == 1:
        return None

    for w_cand in w_roots:
        # Express w_cand as A(y) mod p
        A_mod_p = R_fp([Fp(c) for c in w_cand.list()])
        h_pi = gcd(P_mod_p, A_mod_p - Fp(omega_pi_mod_p))
        if h_pi.degree() == 4 and h_pi.is_irreducible():
            return w_cand
    return None


def solve_cost_delta_bits(cand, base):
    """
    Solve the exact nonlinear Dickman yield equation for Delta(log2 V) (cell
    shift in bits relative to baseline Q(zeta_15)), then compute total STNFS
    cost shift Delta(log2 Cost) = ETA_COLL * Delta(log2 V) by the Envelope
    Theorem around the PR #5565 optimal (B_f, B_g).
    """
    # Norm unit shift from discriminant + canonical a-orbit density (w_H / f_Vor)
    d_log2_disc = 0.5 * math.log2(float(cand['abs_disc']) / float(base['abs_disc']))
    d_log2_ma = 0.5 * math.log2(
        (float(cand['w_H']) / cand['f_vor']) / (float(base['w_H']) / base['f_vor'])
    )
    d_log2_E0 = d_log2_disc + d_log2_ma

    # Alpha shifts converted from nats to bits
    d_af_bits = (cand['alpha_f'] - base['alpha_f']) / math.log(2.0)
    d_ag_bits = (cand['alpha_g'] - base['alpha_g']) / math.log(2.0)

    # Direct yield shifts (bits)
    d_prim_bits = math.log2(cand['f_prim'] / base['f_prim'])
    d_jen_bits = cand['jensen_2'] - base['jensen_2']

    # Baseline joint log2 smoothness probability
    u_f0 = LOG2_NF_0 / LOG2_BF
    u_g0 = LOG2_NG_0 / LOG2_BG
    log2_rho0 = math.log2(float(dickman_rho(RR(u_f0)))) + math.log2(float(dickman_rho(RR(u_g0))))

    def residual(dV):
        # Shifting log2 V by dV shifts log2 E by 0.5 * dV
        dE = d_log2_E0 + 0.5 * dV
        u_f = (LOG2_NF_0 + 9.0 * dE + d_af_bits) / LOG2_BF
        u_g = (LOG2_NG_0 + 3.0 * dE + d_ag_bits) / LOG2_BG
        if u_f <= 1.0 or u_g <= 1.0:
            return 1e6
        log2_rho = math.log2(float(dickman_rho(RR(u_f)))) + math.log2(float(dickman_rho(RR(u_g))))
        return dV + d_prim_bits + d_jen_bits + (log2_rho - log2_rho0)

    # Monotone bisection for exact root residual(dV) = 0
    lo, hi = -20.0, 40.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if residual(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    dV_bits = 0.5 * (lo + hi)
    dCost_bits = ETA_COLL * dV_bits
    if CLASS_NO_PENALTY_PER_LOG2 > 0 and cand['h_H'] > 1:
        dCost_bits += CLASS_NO_PENALTY_PER_LOG2 * math.log2(float(cand['h_H']))
    return dV_bits, dCost_bits, d_log2_disc, d_log2_ma


def evaluate_field(P_sage, cond_norm, label=""):
    """Compute all algebraic, geometric, and analytic STNFS invariants of H."""
    H.<y> = NumberField(P_sage)
    omega_H = find_valid_omega_in_H(H)
    if omega_H is None:
        return None

    abs_disc = abs(ZZ(H.discriminant()))
    root_disc = float(abs_disc) ** (1.0 / 8.0)
    poly_disc = abs(ZZ(P_sage.discriminant()))
    eq_idx = ZZ(poly_disc // abs_disc).isqrt()

    # Fast GRH bnfinit in PARI (takes ~10-50 ms for degree 8, root_disc <= 10.5)
    bnf_H = pari.bnfinit(H.pari_nf())
    h_H = ZZ(gp_get_no(bnf_H))
    w_H, reg_H, f_vor = compute_unit_voronoi_stats(H, bnf_H)

    # Top CM-STNFS polynomials over O_H
    R_Hx.<X> = H[]
    f_poly = X**9 + (omega_H + 1)*X**6 + X**3 - omega_H
    g_poly = X**3 - u*(omega_H**2)

    alpha_f = tnfs_alpha_exact(H, f_poly, B=B_ALPHA)
    alpha_g = tnfs_alpha_exact(H, g_poly, B=B_ALPHA)
    f_prim = compute_base_primitivity(H, bound=B_ZETA)
    jensen_2, mean_v2 = compute_2adic_jensen_bonus(H)

    # Splitting type of 2*O_H as a compact string (e.g. "16^1,16^1")
    split2 = ",".join(
        f"{int(P2.norm())}^{int(e2)}" for P2, e2 in sorted(H.factor(2), key=lambda z: int(z[0].norm()))
    )

    return {
        'label': label,
        'cond_norm': int(cond_norm),
        'poly': P_sage,
        'abs_disc': abs_disc,
        'root_disc': root_disc,
        'h_H': int(h_H),
        'eq_idx': int(eq_idx),
        'w_H': int(w_H),
        'reg_H': reg_H,
        'f_vor': f_vor,
        'f_prim': f_prim,
        'alpha_f': alpha_f,
        'alpha_g': alpha_g,
        'jensen_2': jensen_2,
        'mean_v2': mean_v2,
        'split2': split2,
    }


# ==============================================================================
# 3. Evaluate Baseline H_0 = Q(zeta_15) First
# ==============================================================================
t0 = time.time()
R_y.<y> = ZZ[]
P_cyclo15 = R_y(cyclotomic_polynomial(15))
print("=" * 100)
print("Evaluating Baseline H_0 = Q(zeta_15) [PR #5565] ...")
base = evaluate_field(P_cyclo15, cond_norm=25, label="Q(zeta_15) [BASE]")
assert base is not None, "Baseline Q(zeta_15) failed verification!"
print(
    f"  |Delta|^(1/8) = {base['root_disc']:.4f}, h = {base['h_H']}, idx = {base['eq_idx']}, "
    f"w = {base['w_H']}, R = {base['reg_H']:.4f}, f_Vor = {base['f_vor']:.4f}, "
    f"f_prim = {base['f_prim']:.5f}"
)
print(
    f"  alpha_f = {base['alpha_f']:+.4f} ({base['alpha_f']/math.log(2):+.3f} b), "
    f"alpha_g = {base['alpha_g']:+.4f} ({base['alpha_g']/math.log(2):+.3f} b), "
    f"2-split = [{base['split2']}], E[v2] = {base['mean_v2']:.3f}, d2_Jen = {base['jensen_2']:+.4f} b"
)
print("=" * 100)


# ==============================================================================
# 4. Exhaustive Ray Class Field Search over K = Q(omega)
# ==============================================================================
print(
    f"Searching C_4 ray class fields H / Q(omega) with conductor N(m) <= {MAX_COND_NORM} "
    f"and |Delta_H|^(1/8) <= {MAX_ROOT_DISC} ..."
)

ideals_by_norm = K.ideals_of_bdd_norm(MAX_COND_NORM)
candidates = []
seen_poly_keys = set()

n_conds_checked = 0
n_c4_subgroups = 0
n_artin_inert = 0
n_disc_pass = 0

for norm_m in sorted(ideals_by_norm.keys()):
    if norm_m <= 1:
        continue
    for m_ideal in ideals_by_norm[norm_m]:
        m_hnf = m_ideal.pari_hnf()
        m_conj_hnf = K.ideal([g.conjugate() for g in m_ideal.gens()]).pari_hnf()
        # Canonicalize up to complex conjugation (m ~ m_bar): cuts search space in half
        if tuple(m_hnf.sage().list()) > tuple(m_conj_hnf.sage().list()):
            continue

        n_conds_checked += 1
        bnr = pari.bnrinit(bnf_K, m_hnf, 1)
        cyc = [int(c) for c in gp_get_cyc(bnr)]
        if not cyc or (cyc[0] % 4 != 0):
            continue

        subs = pari.subgrouplist(bnr, [4], 0)
        if len(subs) == 0:
            continue

        # Artin symbols for both pi_p and pi_p_bar (needed since we deduplicated m ~ m_bar)
        v_pi = pari.bnrisprincipal(bnr, pi_p_hnf, 0)
        v_pi_bar = pari.bnrisprincipal(bnr, pi_p_bar_hnf, 0)

        for H_mat in subs:
            snf = H_mat.matsnf()
            if int(snf[0]) != 4:
                continue
            n_c4_subgroups += 1

            # Inertness of EITHER pi_p or pi_p_bar in H/K gives a valid (H, omega_H) pair
            inert_pi = int(pari.denominator(pari.matsolve(H_mat, 2 * v_pi))) != 1
            inert_pi_bar = int(pari.denominator(pari.matsolve(H_mat, 2 * v_pi_bar))) != 1
            if not (inert_pi or inert_pi_bar):
                continue
            n_artin_inert += 1

            disc_info = pari.bnrdisc(bnr, H_mat)
            abs_disc = abs(ZZ(disc_info[2]))
            root_disc = float(abs_disc) ** (1.0 / 8.0)
            if root_disc > MAX_ROOT_DISC:
                continue
            n_disc_pass += 1

            P_abs = pari.bnrclassfield(bnr, H_mat, 2)
            if str(P_abs.type()) == 't_VEC':
                P_abs = P_abs[0]
            P_red = pari.polredbest(P_abs)
            P_sage = R_y([ZZ(c) for c in P_red.Vecrev()])

            key = (abs_disc, tuple(P_sage.list()))
            if key in seen_poly_keys:
                continue
            seen_poly_keys.add(key)

            res = evaluate_field(P_sage, cond_norm=norm_m)
            if res is None:
                continue

            # Check full Q-automorphism group order (8 iff H/Q is Galois, e.g. octic CM)
            res['n_aut'] = len(NumberField(P_sage, 'y').automorphisms())

            dV, dCost, d_disc, d_ma = solve_cost_delta_bits(res, base)
            res['dV_bits'] = dV
            res['dCost_bits'] = dCost
            res['d_disc_bits'] = d_disc
            res['d_ma_bits'] = d_ma
            candidates.append(res)
            print(
                f"  [found #{len(candidates)}] N(m)={norm_m}, D^(1/8)={res['root_disc']:.4f}, "
                f"h={res['h_H']}, w={res['w_H']}, Aut={res['n_aut']}, dCost={dCost:+.3f}b",
                flush=True
            )

elapsed = time.time() - t0
print(
    f"Search complete in {elapsed:.1f}s | Ideals: {n_conds_checked}, C_4: {n_c4_subgroups}, "
    f"pi_p-inert: {n_artin_inert}, disc-pass: {n_disc_pass}, unique evaluated: {len(candidates)}", flush=True
)

# ==============================================================================
# 5. Rank & Display Top Candidates by Estimated STNFS Cost Shift (Bits)
# ==============================================================================
candidates.sort(key=lambda c: c['dCost_bits'])

print("\n" + "=" * 126)
print("TOP C_4 RAY CLASS FIELD CANDIDATES FOR BLS12-381 CM-STNFS (sorted by dCost_bits vs. Q(zeta_15); negative = BETTER)")
print("=" * 126)
hdr = (
    f"{'Rk':>2} | {'N(m)':>4} | {'D^(1/8)':>7} | {'h':>2} | {'idx':>3} | {'w':>2} | "
    f"{'f_Vor':>6} | {'f_prim':>6} | {'a_f':>7} | {'a_g':>7} | {'2-split':>11} | "
    f"{'d2Jen':>6} | {'dV(b)':>7} | {'dCost(b)':>8}"
)
print(hdr)
print("-" * 126)

for idx_rank, c in enumerate(candidates[:TOP_K_PRINT], start=1):
    tag = " *" if c['abs_disc'] == base['abs_disc'] and c['w_H'] == 30 else ""
    print(
        f"{idx_rank:>2} | {c['cond_norm']:>4} | {c['root_disc']:>7.4f} | {c['h_H']:>2} | "
        f"{c['eq_idx']:>3} | {c['w_H']:>2} | {c['f_vor']:>6.4f} | {c['f_prim']:>6.4f} | "
        f"{c['alpha_f']:>+7.3f} | {c['alpha_g']:>+7.3f} | {c['split2']:>11} | "
        f"{c['jensen_2']:>+6.3f} | {c['dV_bits']:>+7.3f} | {c['dCost_bits']:>+8.3f}{tag}"
    )

print("-" * 126)
print("(* marks the baseline H_0 = Q(zeta_15) rediscovered automatically at conductor N(m) = 25)\n")

print("Top 5 Defining Polynomials:")
for idx_rank, c in enumerate(candidates[:5], start=1):
    print(f"  #{idx_rank} [N(m)={c['cond_norm']}, dCost={c['dCost_bits']:+.3f}b, D^(1/8)={c['root_disc']:.4f}, h={c['h_H']}]:")
    print(f"      {c['poly']}")