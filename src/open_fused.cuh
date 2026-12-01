// open_fused.cuh -- open-space scene: one kernel for the three H components and one for the three non-dispersive E
// components (FDTD_OPEN_FUSED=1, opt-in). Included by scene_openspace.cu after k_update_Ey_nondispersive.
//
// Why it is exact: within the H half step no H update reads another H component (each reads E only), and within
// the E half step no non-dispersive E update reads another E component or a Drude cell's result (they read H and
// skip the Drude cells, which the list kernels write afterwards). So computing Hx, Hz, Hy (or Ex, Ez, Ey) of a cell
// in one thread instead of three kernels changes no input of any update. Every per-component block below is the body
// of the corresponding single-component kernel (k_update_Hx_full, k_update_Hz_full, k_update_Hy_full,
// k_update_Ex_nondispersive, k_update_Ez_nondispersive, k_update_Ey_nondispersive) with the same expressions in
// the same order and the same index guards; the host uses the fused kernels only for a whole-slab launch (the
// MG1b / MG3 call with ia = 1, ib = Nx_d: no x shift, s = 0), where those kernels get the arguments passed here.
// The TF/SF backups run before and the corrections after, as in the per-component order (the backups read only H
// (E) before this half step, the corrections only after the component they correct, and no update reads a
// corrected value of its own half step).
// What it saves: each E (H) array is streamed once per H (E) half step instead of twice.
#pragma once

// Index of a cell and its neighbours in one array. OPT = false: Shape3::index of every neighbour (the expressions of
// the per-component kernels); OPT = true: the cell's index once, the neighbours by adding the strides (the same
// integers, fewer 64-bit multiplies; FDTD_OPEN_FUSED=2). The field arithmetic does not depend on OPT.
template <bool OPT> struct Ix;
template <> struct Ix<false> {
    fdtd::Shape3 s; int i, k, j;
    __device__ __forceinline__ Ix(fdtd::Shape3 s_, int i_, int k_, int j_) : s(s_), i(i_), k(k_), j(j_) {}
    __device__ __forceinline__ size_t at(int di, int dk, int dj) const { return s.index(i + di, k + dk, j + dj); }
};
template <> struct Ix<true> {
    size_t b; long long sk, si;
    __device__ __forceinline__ Ix(fdtd::Shape3 s_, int i_, int k_, int j_)
        : b(s_.index(i_, k_, j_)), sk((long long)s_.d3 + 1), si(((long long)s_.d2 + 1) * ((long long)s_.d3 + 1)) {}
    __device__ __forceinline__ size_t at(int di, int dk, int dj) const { return b + (size_t)((long long)di * si + (long long)dk * sk + (long long)dj); }
};

// The H accumulator. The per-component kernels write double v = <fp32 expression>; v += DB * psi (CPML only);
// H = v. OPT = false keeps that form. OPT = true keeps the fp32 value and converts only when a CPML term is added:
// float -> double -> float is the identity, so the stored value is the same bit pattern either way.
template <bool OPT> struct HAcc;
template <> struct HAcc<false> {
    OE_T v;   // (FDTD_OPEN_EF32: float)
    __device__ __forceinline__ HAcc(fdtd::real_t f) : v(f) {}
    __device__ __forceinline__ void add(OE_T t) { v += t; }
#ifdef FDTD_OPEN_EF32
    __device__ __forceinline__ void add2(OE_T m, OE_T t) { v = OE_ADD(v, m, t); }   // v + m*t (see OE_ADD)
#else
    __device__ __forceinline__ void add2(OE_T m, OE_T t) { add(m * t); }   // the earlier add(DB * psi), unchanged
#endif
    __device__ __forceinline__ fdtd::real_t out() const { return (fdtd::real_t)v; }
};
template <> struct HAcc<true> {
    fdtd::real_t f; OE_T v; bool p;
    __device__ __forceinline__ HAcc(fdtd::real_t f_) : f(f_), v(0.0), p(false) {}
    __device__ __forceinline__ void add(OE_T t) { v = (p ? v : (OE_T)f) + t; p = true; }
#ifdef FDTD_OPEN_EF32
    __device__ __forceinline__ void add2(OE_T m, OE_T t) { v = OE_ADD((p ? v : (OE_T)f), m, t); p = true; }   // see OE_ADD
#else
    __device__ __forceinline__ void add2(OE_T m, OE_T t) { add(m * t); }   // the earlier add(DB * psi), unchanged
#endif
    __device__ __forceinline__ fdtd::real_t out() const { return p ? (fdtd::real_t)v : f; }
};

struct OsHFArgs {
    fdtd::real_t *Hx, *Hz, *Hy; fdtd::Shape3 sHx, sHz, sHy;
    const fdtd::real_t *Ex, *Ey, *Ez; fdtd::Shape3 sEx, sEy, sEz;
    fdtd::real_t *pHxz1, *pHxz2, *pHxy1, *pHxy2; fdtd::Shape3 spHxz1, spHxz2, spHxy1, spHxy2;
    fdtd::real_t *pHzx1, *pHzx2, *pHzy1, *pHzy2; fdtd::Shape3 spHzx1, spHzx2, spHzy1, spHzy2;
    fdtd::real_t *pHyx1, *pHyx2, *pHyz1, *pHyz2; fdtd::Shape3 spHyx1, spHyx2, spHyz1, spHyz2;
    const fdtd::real_t *bh_x_1, *ch_x_1, *bh_x_2, *ch_x_2;   // the slab's (pre-shifted) x coefficients (Hz, Hy)
    const fdtd::real_t *bh_y_1, *ch_y_1, *bh_y_2, *ch_y_2;
    const fdtd::real_t *bh_z_1, *ch_z_1, *bh_z_2, *ch_z_2;
    const fdtd::real_t *den_hx, *den_hy, *den_hz;             // den_hx pre-shifted to the slab
    fdtd::real_t dx, dy, dz, DA, DB;
    int Nx, Nz, Ny;                                           // Nx = the slab's Nx_d
    int nxPML_1, nxPML_2, nyPML_1, nyPML_2, nzPML_1, nzPML_2; // nxPML_1 pre-shifted (nxPML_1 - kb)
    int Nxs;                                                  // Nx_tot - kb
    int hx_i_start;                                           // 2 in slab 0 (the global i = 2), 1 elsewhere
};

// The per-cell body of the fused H update (cell (i, k, j)); called by the 3-D launch (k_update_H_fused) and by the
// PBC-order launch (k_update_H_fused_rm, FDTD_OPEN_FUSED=3). Within the H half step no update reads another H value,
// so the order in which threads visit the cells changes no result.
template <bool YPMC, bool OPT>
__device__ __forceinline__ static void h_fused_cell(const OsHFArgs& a, const int i, const int k, const int j)
{
    if (i > a.Nx || k > a.Nz || j > a.Ny) return;
    const fdtd::real_t DA = a.DA, DB = a.DB;
    // ---- Hx (k_update_Hx_full: i >= i_start, k <= Nz, j <= Ny) ----
    if (i >= a.hx_i_start) {
        const fdtd::real_t *Ey = a.Ey, *Ez = a.Ez; fdtd::real_t *Hx = a.Hx;
        const Ix<OPT> xEy(a.sEy, i, k, j), xEz(a.sEz, i, k, j);
        size_t id = a.sHx.index(i,k,j);
        HAcc<OPT> v(OE_UPD(DA, Hx[id], DB, OE_CURL(
            OE_SUB(Ey[xEy.at(0,1,0)], Ey[xEy.at(0,0,0)]), a.den_hz[k],
            OE_SUB(Ez[xEz.at(0,0,0)], Ez[xEz.at(0,0,1)]), a.den_hy[j]
        )));
        if (k <= a.nzPML_1 - 1) {
            size_t pid = a.spHxz1.index(i,k,j);
            OE_T psi = OE_PSI(a.bh_z_1[k], a.pHxz1[pid], a.ch_z_1[k], OE_SUB(Ey[xEy.at(0,1,0)], Ey[xEy.at(0,0,0)]), a.dz);
            a.pHxz1[pid] = psi;
            v.add2(DB, psi);
        } else if (k >= a.Nz - a.nzPML_2 + 2) {
            int kk = a.Nz - k + 1;
            size_t pid = a.spHxz2.index(i,kk,j);
            OE_T psi = OE_PSI(a.bh_z_2[kk], a.pHxz2[pid], a.ch_z_2[kk], OE_SUB(Ey[xEy.at(0,1,0)], Ey[xEy.at(0,0,0)]), a.dz);
            a.pHxz2[pid] = psi;
            v.add2(DB, psi);
        }
        if (j <= a.nyPML_1 - 1) {
            size_t pid = a.spHxy1.index(i,k,j);
            OE_T psi = OE_PSI(a.bh_y_1[j], a.pHxy1[pid], a.ch_y_1[j], OE_SUB(Ez[xEz.at(0,0,0)], Ez[xEz.at(0,0,1)]), a.dy);
            a.pHxy1[pid] = psi;
            v.add2(DB, psi);
        } else if (j >= a.Ny - a.nyPML_2 + 2) {
            int jj = a.Ny - j + 1;
            size_t pid = a.spHxy2.index(i,k,jj);
            OE_T psi = OE_PSI(a.bh_y_2[jj], a.pHxy2[pid], a.ch_y_2[jj], OE_SUB(Ez[xEz.at(0,0,0)], Ez[xEz.at(0,0,1)]), a.dy);
            a.pHxy2[pid] = psi;
            v.add2(DB, psi);
        }
        Hx[id] = v.out();
    }
    // ---- Hz (k_update_Hz_full: k >= 2) ----
    if (k >= 2) {
        const fdtd::real_t *Ey = a.Ey, *Ex = a.Ex; fdtd::real_t *Hz = a.Hz;
        const Ix<OPT> xEy(a.sEy, i, k, j), xEx(a.sEx, i, k, j);
        size_t id = a.sHz.index(i,k,j);
        HAcc<OPT> v(OE_UPD(DA, Hz[id], DB, OE_CURL(
            OE_SUB(Ey[xEy.at(0,0,0)], Ey[xEy.at(1,0,0)]), a.den_hx[i],
            OE_SUB(Ex[xEx.at(0,0,1)], Ex[xEx.at(0,0,0)]), a.den_hy[j]
        )));
        if (i <= a.nxPML_1 - 1) {
            size_t pid = a.spHzx1.index(i,k,j);
            OE_T psi = OE_PSI(a.bh_x_1[i], a.pHzx1[pid], a.ch_x_1[i], OE_SUB(Ey[xEy.at(0,0,0)], Ey[xEy.at(1,0,0)]), a.dx);
            a.pHzx1[pid] = psi;
            v.add2(DB, psi);
        } else if (i >= a.Nxs - a.nxPML_2 + 2) {
            int ii = a.Nxs - i + 1;
            size_t pid = a.spHzx2.index(ii,k,j);
            OE_T psi = OE_PSI(a.bh_x_2[ii], a.pHzx2[pid], a.ch_x_2[ii], OE_SUB(Ey[xEy.at(0,0,0)], Ey[xEy.at(1,0,0)]), a.dx);
            a.pHzx2[pid] = psi;
            v.add2(DB, psi);
        }
        if (j <= a.nyPML_1 - 1) {
            size_t pid = a.spHzy1.index(i,k,j);
            OE_T psi = OE_PSI(a.bh_y_1[j], a.pHzy1[pid], a.ch_y_1[j], OE_SUB(Ex[xEx.at(0,0,1)], Ex[xEx.at(0,0,0)]), a.dy);
            a.pHzy1[pid] = psi;
            v.add2(DB, psi);
        } else if (j >= a.Ny - a.nyPML_2 + 2) {
            int jj = a.Ny - j + 1;
            size_t pid = a.spHzy2.index(i,k,jj);
            OE_T psi = OE_PSI(a.bh_y_2[jj], a.pHzy2[pid], a.ch_y_2[jj], OE_SUB(Ex[xEx.at(0,0,1)], Ex[xEx.at(0,0,0)]), a.dy);
            a.pHzy2[pid] = psi;
            v.add2(DB, psi);
        }
        Hz[id] = v.out();
    }
    // ---- Hy (k_update_Hy_full<YPMC>: j >= (YPMC ? 1 : 2)) ----
    if (YPMC || j >= 2) {
        const fdtd::real_t *Ez = a.Ez, *Ex = a.Ex; fdtd::real_t *Hy = a.Hy;
        const Ix<OPT> xEz(a.sEz, i, k, j), xEx(a.sEx, i, k, j);
        size_t id = a.sHy.index(i,k,j);
        HAcc<OPT> v(OE_UPD(DA, Hy[id], DB, OE_CURL(
            OE_SUB(Ez[xEz.at(1,0,0)], Ez[xEz.at(0,0,0)]), a.den_hx[i],
            OE_SUB(Ex[xEx.at(0,0,0)], Ex[xEx.at(0,1,0)]), a.den_hz[k]
        )));
        if (i <= a.nxPML_1 - 1) {
            size_t pid = a.spHyx1.index(i,k,j);
            OE_T psi = OE_PSI(a.bh_x_1[i], a.pHyx1[pid], a.ch_x_1[i], OE_SUB(Ez[xEz.at(1,0,0)], Ez[xEz.at(0,0,0)]), a.dx);
            a.pHyx1[pid] = psi;
            v.add2(DB, psi);
        } else if (i >= a.Nxs - a.nxPML_2 + 2) {
            int ii = a.Nxs - i + 1;
            size_t pid = a.spHyx2.index(ii,k,j);
            OE_T psi = OE_PSI(a.bh_x_2[ii], a.pHyx2[pid], a.ch_x_2[ii], OE_SUB(Ez[xEz.at(1,0,0)], Ez[xEz.at(0,0,0)]), a.dx);
            a.pHyx2[pid] = psi;
            v.add2(DB, psi);
        }
        if (k <= a.nzPML_1 - 1) {
            size_t pid = a.spHyz1.index(i,k,j);
            OE_T psi = OE_PSI(a.bh_z_1[k], a.pHyz1[pid], a.ch_z_1[k], OE_SUB(Ex[xEx.at(0,0,0)], Ex[xEx.at(0,1,0)]), a.dz);
            a.pHyz1[pid] = psi;
            v.add2(DB, psi);
        } else if (k >= a.Nz - a.nzPML_2 + 2) {
            int kk = a.Nz - k + 1;
            size_t pid = a.spHyz2.index(i,kk,j);
            OE_T psi = OE_PSI(a.bh_z_2[kk], a.pHyz2[pid], a.ch_z_2[kk], OE_SUB(Ex[xEx.at(0,0,0)], Ex[xEx.at(0,1,0)]), a.dz);
            a.pHyz2[pid] = psi;
            v.add2(DB, psi);
        }
        Hy[id] = v.out();
    }
}

template <bool YPMC, bool OPT>
__global__ static void k_update_H_fused(const OsHFArgs a)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    h_fused_cell<YPMC, OPT>(a, i, k, j);
}

// FDTD_OPEN_FUSED=3: the thread order of the PBC scene (FDTD_PBC_REMAP): 1-D blocks, j fastest, then JB consecutive
// k planes, then i, then the next block of JB planes. A block of JB planes is swept along i, so the i + 1 (H) / i - 1
// (E) neighbours a thread reads were just read by the threads of the previous plane and are still in L2. The cells
// are the 3-D launch's (I x K x J, 1-based); k beyond K exits. OPT = true (the FUSED=2 indexing).
struct OsRemap { unsigned jb, I, J, K; };
__device__ __forceinline__ static bool os_remap(const OsRemap& r, int& i, int& k, int& j)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned rq = t / r.J;
    j = (int)(t - rq * r.J) + 1;
    const unsigned jr = rq % r.jb, r2 = rq / r.jb;
    const unsigned kb = r2 / r.I;
    i = (int)(r2 - kb * r.I) + 1;
    k = (int)(kb * r.jb + jr) + 1;
    return (unsigned)k <= r.K;
}
template <bool YPMC>
__global__ static void __launch_bounds__(256) k_update_H_fused_rm(const OsHFArgs a, const OsRemap r)
{
    int i, k, j;
    if (!os_remap(r, i, k, j)) return;
    h_fused_cell<YPMC, true>(a, i, k, j);
}

struct OsEFArgs {
    fdtd::real_t *Ex, *Ez, *Ey; fdtd::Shape3 sEx, sEz, sEy;
    const fdtd::real_t *Hx, *Hy, *Hz; fdtd::Shape3 sHx, sHy, sHz;
    fdtd::real_t *pExz1, *pExz2, *pExy1, *pExy2; fdtd::Shape3 spExz1, spExz2, spExy1, spExy2;
    fdtd::real_t *pEzx1, *pEzx2, *pEzy1, *pEzy2; fdtd::Shape3 spEzx1, spEzx2, spEzy1, spEzy2;
    fdtd::real_t *pEyx1, *pEyx2, *pEyz1, *pEyz2; fdtd::Shape3 spEyx1, spEyx2, spEyz1, spEyz2;
    const unsigned char *mEx, *mEz, *mEy; fdtd::Shape3 smEx, smEz, smEy;
    const fdtd::real_t *be_x_1, *ce_x_1, *be_x_2, *ce_x_2;   // pre-shifted low-face x coefficients (Ez, Ey)
    const fdtd::real_t *be_y_1, *ce_y_1, *be_y_2, *ce_y_2;
    const fdtd::real_t *be_z_1, *ce_z_1, *be_z_2, *ce_z_2;
    const fdtd::real_t *den_ex, *den_ey, *den_ez;             // den_ex pre-shifted to the slab
    fdtd::real_t dx, dy, dz;
    int Nxd;          // Ex: i <= Nx_d
    int Nxb;          // Ez / Ey: Nx_tot - i0 (the PEC end plane is i == Nxb + 1)
    int iE;           // Ez / Ey: last local plane (Nx_d + 1 in the last slab)
    int one_l;        // Ez / Ey: the global plane 1 in the local i
    int Nxs;          // Nx_tot - kb
    int Nz, Ny;
    int nxPML_1, nxPML_2, nyPML_1, nyPML_2, nzPML_1, nzPML_2;
};

// The per-cell body of the fused non-dispersive E update; as h_fused_cell (no update of this half step reads an E
// value of another cell, and the Drude cells are skipped here and written by the list kernels afterwards).
template <bool YPMC, bool OPT>
__device__ __forceinline__ static void e_fused_cell(const OsEFArgs& a, const int i, const int k, const int j)
{
    // ---- Ex (k_update_Ex_nondispersive<YPMC>: i <= Nx_d, k <= Nz + 1, j <= Ny + 1) ----
    if (i <= a.Nxd && k <= a.Nz + 1 && j <= a.Ny + 1) {
        const int Nz = a.Nz, Ny = a.Ny;
        const fdtd::real_t *Hy = a.Hy, *Hz = a.Hz; fdtd::real_t *Ex = a.Ex;
        const Ix<OPT> xHy(a.sHy, i, k, j), xHz(a.sHz, i, k, j);
        size_t id = a.sEx.index(i,k,j);
        if (k == 1 || k == Nz + 1 || (!YPMC && j == 1) || j == Ny + 1) {
            Ex[id] = 0.0;
        } else {
            unsigned char mid = a.mEx[id];
            if (!c_mat_is_drude[mid]) {
                OE_T ca = OE_CA(mid);
                OE_T cb = OE_CB(mid);
                OE_T v = OE_UPD(ca, Ex[id], cb, OE_CURL(
                    OE_SUB(Hy[xHy.at(0,-1,0)], Hy[xHy.at(0,0,0)]), a.den_ez[k],
                    OE_SUB(Hz[xHz.at(0,0,0)], Hz[xHz.at(0,0,-1)]), a.den_ey[j]
                ));
                if (k <= a.nzPML_1) {
                    size_t pid = a.spExz1.index(i,k,j);
                    OE_T psi = OE_PSI(a.be_z_1[k], a.pExz1[pid], a.ce_z_1[k], OE_SUB(Hy[xHy.at(0,-1,0)], Hy[xHy.at(0,0,0)]), a.dz);
                    a.pExz1[pid] = psi;
                    v = OE_ADD(v, cb, psi);
                } else if (k >= Nz - a.nzPML_2 + 2) {
                    int kk = Nz - k + 2;
                    size_t pid = a.spExz2.index(i,kk,j);
                    OE_T psi = OE_PSI(a.be_z_2[kk], a.pExz2[pid], a.ce_z_2[kk], OE_SUB(Hy[xHy.at(0,-1,0)], Hy[xHy.at(0,0,0)]), a.dz);
                    a.pExz2[pid] = psi;
                    v = OE_ADD(v, cb, psi);
                }
                if (j <= a.nyPML_1) {
                    size_t pid = a.spExy1.index(i,k,j);
                    OE_T psi = OE_PSI(a.be_y_1[j], a.pExy1[pid], a.ce_y_1[j], OE_SUB(Hz[xHz.at(0,0,0)], Hz[xHz.at(0,0,-1)]), a.dy);
                    a.pExy1[pid] = psi;
                    v = OE_ADD(v, cb, psi);
                } else if (j >= Ny - a.nyPML_2 + 2) {
                    int jj = Ny - j + 2;
                    size_t pid = a.spExy2.index(i,k,jj);
                    OE_T psi = OE_PSI(a.be_y_2[jj], a.pExy2[pid], a.ce_y_2[jj], OE_SUB(Hz[xHz.at(0,0,0)], Hz[xHz.at(0,0,-1)]), a.dy);
                    a.pExy2[pid] = psi;
                    v = OE_ADD(v, cb, psi);
                }
                Ex[id] = v;
            }
        }
    }
    // ---- Ez (k_update_Ez_nondispersive<YPMC>: i <= iE, k <= Nz, j <= Ny + 1) ----
    if (i <= a.iE && k <= a.Nz && j <= a.Ny + 1) {
        const int Nx = a.Nxb, Nz = a.Nz, Ny = a.Ny, Nxs = a.Nxs;
        const fdtd::real_t *Hy = a.Hy, *Hx = a.Hx; fdtd::real_t *Ez = a.Ez;
        const Ix<OPT> xHy(a.sHy, i, k, j), xHx(a.sHx, i, k, j);
        size_t id = a.sEz.index(i,k,j);
        if (i == a.one_l || i == Nx + 1 || (!YPMC && j == 1) || j == Ny + 1) {
            Ez[id] = 0.0;
        } else {
            unsigned char mid = a.mEz[id];
            if (!c_mat_is_drude[mid]) {
                OE_T ca = OE_CA(mid);
                OE_T cb = OE_CB(mid);
                OE_T v = OE_UPD(ca, Ez[id], cb, OE_CURL(
                    OE_SUB(Hy[xHy.at(0,0,0)], Hy[xHy.at(-1,0,0)]), a.den_ex[i],
                    OE_SUB(Hx[xHx.at(0,0,-1)], Hx[xHx.at(0,0,0)]), a.den_ey[j]
                ));
                if (i <= a.nxPML_1) {
                    size_t pid = a.spEzx1.index(i,k,j);
                    OE_T psi = OE_PSI(a.be_x_1[i], a.pEzx1[pid], a.ce_x_1[i], OE_SUB(Hy[xHy.at(0,0,0)], Hy[xHy.at(-1,0,0)]), a.dx);
                    a.pEzx1[pid] = psi;
                    v = OE_ADD(v, cb, psi);
                } else if (i >= Nxs - a.nxPML_2 + 2) {
                    int ii = Nxs - i + 2;
                    size_t pid = a.spEzx2.index(ii,k,j);
                    OE_T psi = OE_PSI(a.be_x_2[ii], a.pEzx2[pid], a.ce_x_2[ii], OE_SUB(Hy[xHy.at(0,0,0)], Hy[xHy.at(-1,0,0)]), a.dx);
                    a.pEzx2[pid] = psi;
                    v = OE_ADD(v, cb, psi);
                }
                if (j <= a.nyPML_1) {
                    size_t pid = a.spEzy1.index(i,k,j);
                    OE_T psi = OE_PSI(a.be_y_1[j], a.pEzy1[pid], a.ce_y_1[j], OE_SUB(Hx[xHx.at(0,0,-1)], Hx[xHx.at(0,0,0)]), a.dy);
                    a.pEzy1[pid] = psi;
                    v = OE_ADD(v, cb, psi);
                } else if (j >= Ny - a.nyPML_2 + 2) {
                    int jj = Ny - j + 2;
                    size_t pid = a.spEzy2.index(i,k,jj);
                    OE_T psi = OE_PSI(a.be_y_2[jj], a.pEzy2[pid], a.ce_y_2[jj], OE_SUB(Hx[xHx.at(0,0,-1)], Hx[xHx.at(0,0,0)]), a.dy);
                    a.pEzy2[pid] = psi;
                    v = OE_ADD(v, cb, psi);
                }
                Ez[id] = v;
            }
        }
    }
    // ---- Ey (k_update_Ey_nondispersive: i <= iE, k <= Nz + 1, j <= Ny) ----
    if (i <= a.iE && k <= a.Nz + 1 && j <= a.Ny) {
        const int Nx = a.Nxb, Nz = a.Nz, Nxs = a.Nxs;
        const fdtd::real_t *Hz = a.Hz, *Hx = a.Hx; fdtd::real_t *Ey = a.Ey;
        const Ix<OPT> xHz(a.sHz, i, k, j), xHx(a.sHx, i, k, j);
        size_t id = a.sEy.index(i,k,j);
        if (i == a.one_l || i == Nx + 1 || k == 1 || k == Nz + 1) {
            Ey[id] = 0.0;
        } else {
            unsigned char mid = a.mEy[id];
            if (!c_mat_is_drude[mid]) {
                OE_T ca = OE_CA(mid);
                OE_T cb = OE_CB(mid);
                OE_T v = OE_UPD(ca, Ey[id], cb, OE_CURL(
                    OE_SUB(Hz[xHz.at(-1,0,0)], Hz[xHz.at(0,0,0)]), a.den_ex[i],
                    OE_SUB(Hx[xHx.at(0,0,0)], Hx[xHx.at(0,-1,0)]), a.den_ez[k]
                ));
                if (i <= a.nxPML_1) {
                    size_t pid = a.spEyx1.index(i,k,j);
                    OE_T psi = OE_PSI(a.be_x_1[i], a.pEyx1[pid], a.ce_x_1[i], OE_SUB(Hz[xHz.at(-1,0,0)], Hz[xHz.at(0,0,0)]), a.dx);
                    a.pEyx1[pid] = psi;
                    v = OE_ADD(v, cb, psi);
                } else if (i >= Nxs - a.nxPML_2 + 2) {
                    int ii = Nxs - i + 2;
                    size_t pid = a.spEyx2.index(ii,k,j);
                    OE_T psi = OE_PSI(a.be_x_2[ii], a.pEyx2[pid], a.ce_x_2[ii], OE_SUB(Hz[xHz.at(-1,0,0)], Hz[xHz.at(0,0,0)]), a.dx);
                    a.pEyx2[pid] = psi;
                    v = OE_ADD(v, cb, psi);
                }
                if (k <= a.nzPML_1) {
                    size_t pid = a.spEyz1.index(i,k,j);
                    OE_T psi = OE_PSI(a.be_z_1[k], a.pEyz1[pid], a.ce_z_1[k], OE_SUB(Hx[xHx.at(0,0,0)], Hx[xHx.at(0,-1,0)]), a.dz);
                    a.pEyz1[pid] = psi;
                    v = OE_ADD(v, cb, psi);
                } else if (k >= Nz - a.nzPML_2 + 2) {
                    int kk = Nz - k + 2;
                    size_t pid = a.spEyz2.index(i,kk,j);
                    OE_T psi = OE_PSI(a.be_z_2[kk], a.pEyz2[pid], a.ce_z_2[kk], OE_SUB(Hx[xHx.at(0,0,0)], Hx[xHx.at(0,-1,0)]), a.dz);
                    a.pEyz2[pid] = psi;
                    v = OE_ADD(v, cb, psi);
                }
                Ey[id] = v;
            }
        }
    }
}

template <bool YPMC, bool OPT>
__global__ static void k_update_E_fused(const OsEFArgs a)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    e_fused_cell<YPMC, OPT>(a, i, k, j);
}

template <bool YPMC>
__global__ static void __launch_bounds__(256) k_update_E_fused_rm(const OsEFArgs a, const OsRemap r)
{
    int i, k, j;
    if (!os_remap(r, i, k, j)) return;
    e_fused_cell<YPMC, true>(a, i, k, j);
}
