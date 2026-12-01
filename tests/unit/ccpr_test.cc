// Host parity against the scene arithmetic, with contraction disabled as in ade_dispersion_test.cc.
#include "material_json.hpp"

#include <algorithm>
#include <complex>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iterator>

namespace ccpr = fdtd::ccpr;
using Pair = ccpr::FieldPair<double>;
using cd = std::complex<double>;
constexpr double EPSO = 8.854187817e-12;
constexpr double C0 = 2.99792458e8;
constexpr double PI = 3.14159265358979323846;

namespace legacy {
// The two scene readers share this logic. File I/O and diagnostics are omitted.
struct CqFile { int np = 0; double eps_inf = 0.0;
                double ar[FDTD_CQ_MAXP] = {}, ai[FDTD_CQ_MAXP] = {},
                       cr[FDTD_CQ_MAXP] = {}, ci[FDTD_CQ_MAXP] = {};
                int is_drude = 0; double wp = 0.0, gamma = 0.0; };

static bool cq_read_number(const char* s, const char* key, double* out) {
    const char* p = std::strstr(s, key);
    if (!p) return false;
    p = std::strchr(p, ':'); if (!p) return false;
    char* end = nullptr; const double v = std::strtod(p + 1, &end);
    if (end == p + 1) return false;
    *out = v; return true;
}

static bool parse_material(const char* s, CqFile* f) {
    if (!cq_read_number(s, "\"eps_inf\"", &f->eps_inf)) { return false; }
    if (std::strstr(s, "\"model\"") == nullptr) { return false; }
    const char* mdl = std::strstr(s, "\"model\"");
    const bool drude = (std::strstr(mdl, "drude") != nullptr) && (std::strstr(mdl, "pole_residue") == nullptr
                        || std::strstr(mdl, "drude") < std::strstr(mdl, "pole_residue"));
    if (drude) {
        f->is_drude = 1;
        if (!cq_read_number(s, "\"omega_p_rad_s\"", &f->wp) ||
            !cq_read_number(s, "\"gamma_rad_s\"",  &f->gamma)) {
            return false; }
        return true;
    }
    // pole_residue: the sign convention must be stated explicitly, and only the two known ones are accepted
    const char* cv = std::strstr(s, "\"convention\"");
    if (!cv) { return false; }
    const char* cve = std::strchr(cv, ',');
    const bool tidy = std::strstr(cv, "tidy3d") && (!cve || std::strstr(cv, "tidy3d") < cve);
    const bool proj = std::strstr(cv, "project") && (!cve || std::strstr(cv, "project") < cve);
    if (!tidy && !proj) { return false; }
    // one pole per "a": [re, im] followed by "c": [re, im]
    const char* p = s; int np = 0;
    while ((p = std::strstr(p, "\"a\"")) != nullptr) {
        if (np >= FDTD_CQ_MAXP) { return false; }
        const char* lb = std::strchr(p, '['); if (!lb) { return false; }
        char* e1 = nullptr; const double a0 = std::strtod(lb + 1, &e1);
        const char* cm = std::strchr(e1, ','); if (!cm) { return false; }
        char* e2 = nullptr; const double a1 = std::strtod(cm + 1, &e2);
        const char* pc = std::strstr(e2, "\"c\""); if (!pc) { return false; }
        const char* lb2 = std::strchr(pc, '['); if (!lb2) { return false; }
        char* e3 = nullptr; const double c0 = std::strtod(lb2 + 1, &e3);
        const char* cm2 = std::strchr(e3, ','); if (!cm2) { return false; }
        char* e4 = nullptr; const double c1 = std::strtod(cm2 + 1, &e4);
        // The only place where the convention is converted (see docs/materials.md): the published
        // (tidy3d) form gives Im(eps) < 0, this project uses Im(eps) > 0, so take the complex conjugate.
        f->ar[np] = a0; f->ai[np] = tidy ? -a1 : a1;
        f->cr[np] = c0; f->ci[np] = tidy ? -c1 : c1;
        ++np; p = e4;
    }
    if (np == 0) { return false; }
    f->np = np; f->is_drude = 0;
    return true;
}

struct Poles { int np = 0; double eps_inf = 0; double ar[FDTD_CQ_MAXP] = {}, ai[FDTD_CQ_MAXP] = {}, cr[FDTD_CQ_MAXP] = {}, ci[FDTD_CQ_MAXP] = {}; };
static Poles poles_of(const CqFile& f) {
    Poles P;
    if (f.is_drude) {
        P.np = 2; P.eps_inf = f.eps_inf;
        P.ar[0] = -f.gamma; P.ai[0] = 0.0; P.ar[1] = 0.0; P.ai[1] = 0.0;
        P.cr[0] = -(f.wp * f.wp) / (2.0 * f.gamma); P.ci[0] = 0.0; P.cr[1] = -P.cr[0]; P.ci[1] = 0.0;
    } else {
        P.np = f.np; P.eps_inf = f.eps_inf;
        for (int m = 0; m < f.np; ++m) { P.ar[m] = f.ar[m]; P.ai[m] = f.ai[m]; P.cr[m] = f.cr[m]; P.ci[m] = f.ci[m]; }
    }
    return P;
}

// Host transcriptions from ade_dispersion_test.cc of the two scene derivations.
struct OpenCoef { int np = 0, real_only = 1; double eps_inf = 0, denE = 0, inv_denE = 0, cbvac = 0;
                  double ar[FDTD_CQ_MAXP] = {}, ai[FDTD_CQ_MAXP] = {}, br[FDTD_CQ_MAXP] = {}, bi[FDTD_CQ_MAXP] = {}; };
static void tustin(double are, double aim, double cre, double cim, double dt, double& ar, double& ai, double& br, double& bi) {
    const double h = 0.5;
    const double dr = 1.0 - h*are*dt, di = -h*aim*dt;
    const double nr = 1.0 + h*are*dt, ni =  h*aim*dt;
    const double d2 = dr*dr + di*di;
    ar = (nr*dr + ni*di)/d2;
    ai = (ni*dr - nr*di)/d2;
    const double b0r = h*cre*dt, b0i = h*cim*dt;
    br = (b0r*dr + b0i*di)/d2;
    bi = (b0i*dr - b0r*di)/d2;
}
static OpenCoef open_coef(const Poles& P, double dt) {
    OpenCoef k; k.np = P.np; k.eps_inf = P.eps_inf; k.cbvac = dt / (EPSO * 1.0);   // eps_bg = 1 (sphere in vacuum)
    double sum_beta_re = 0.0;
    for (int m = 0; m < P.np; ++m) { tustin(P.ar[m], P.ai[m], P.cr[m], P.ci[m], dt, k.ar[m], k.ai[m], k.br[m], k.bi[m]); sum_beta_re += k.br[m]; }
    k.denE = P.eps_inf + 2.0 * sum_beta_re;
    k.inv_denE = 1.0 / k.denE;
    for (int m = 0; m < P.np; ++m) if (k.ai[m] != 0.0 || k.bi[m] != 0.0) k.real_only = 0;
    return k;
}

template <class R> struct PbcCoef {
    int np_eff = 0, real_only = 1;
    R ca = 0, cb = 0, cc = 0;                              // material table row (EX_MAT_DRUDE)
    R crec[FDTD_CQ_MAXP] = {}, ai[FDTD_CQ_MAXP] = {}, dxi[FDTD_CQ_MAXP] = {}, dchi[FDTD_CQ_MAXP] = {}, gi[FDTD_CQ_MAXP] = {}, gi2[FDTD_CQ_MAXP] = {};
};
template <class R> static PbcCoef<R> pbc_coef(const Poles& P, double dt) {
    PbcCoef<R> k;
    double sum_beta_re = 0.0;
    double h_crec[FDTD_CQ_MAXP] = {}, h_ai[FDTD_CQ_MAXP] = {}, h_gr[FDTD_CQ_MAXP] = {}, h_gi[FDTD_CQ_MAXP] = {};
    int np_eff = 0, real_only = 1;
    for (int m = 0; m < P.np; ++m) {
        double ar, ai, br, bi;
        tustin(P.ar[m], P.ai[m], P.cr[m], P.ci[m], dt, ar, ai, br, bi);
        sum_beta_re += br;
        if (P.ar[m] == 0.0 && P.ai[m] == 0.0) continue;       // a = 0: alpha = 1, not stored
        const double omr = 1.0 - ar, omi = -ai;               // g = 2 (1 - alpha) beta
        const double G = 2.0;
        h_crec[np_eff] = ar; h_ai[np_eff] = ai;
        h_gr[np_eff] = G * (omr * br - omi * bi); h_gi[np_eff] = G * (omr * bi + omi * br);
        if (ai != 0.0 || bi != 0.0) real_only = 0;
        ++np_eff;
    }
    const double denE = P.eps_inf + 2.0 * sum_beta_re;
    const double ca_d = (P.eps_inf - 2.0 * sum_beta_re) / denE, cb_d = (dt / EPSO) / denE, cc_d = 1.0 / denE;
    k.ca = R(ca_d); k.cb = R(cb_d); k.cc = R(cc_d);
    for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
        k.crec[m] = R(h_crec[m]); k.ai[m] = R(h_ai[m]); k.dxi[m] = R(h_gr[m]); k.dchi[m] = R(2.0 * h_gr[m]);
        k.gi[m] = R(h_gi[m]); k.gi2[m] = R(2.0 * h_gi[m]);
    }
    k.np_eff = np_eff; k.real_only = real_only;
    return k;
}

static void pq_update(const PbcCoef<double>& k, std::size_t id, double e_old, double e_new,
                      double* p0, double* pre, double* pim, std::size_t n) {
    for (int m = 0; m < k.np_eff; ++m) {
        double* pr_ptr = m == 0 ? &p0[id] : &pre[std::size_t(m - 1) * n + id];
        const double pr = *pr_ptr;
        if (k.real_only) {
            *pr_ptr = k.crec[m] * pr + (k.dchi[m] - k.dxi[m]) * e_new + k.dxi[m] * e_old;
        } else {
            const double pi = pim[std::size_t(m) * n + id];
            *pr_ptr = k.crec[m] * pr + (k.dchi[m] - k.dxi[m]) * e_new + k.dxi[m] * e_old - k.ai[m] * pi;
            pim[std::size_t(m) * n + id] =
                k.ai[m] * pr + k.crec[m] * pi + (k.gi2[m] - k.gi[m]) * e_new + k.gi[m] * e_old;
        }
    }
}

static void centered_update(const OpenCoef& k, std::size_t id, double e_old, double e_new,
                            double* qre, double* qim, std::size_t n) {
    const double esum = e_old + e_new;
    for (int m = 0; m < k.np; ++m) {
        const auto qid = std::size_t(m) * n + id;
        if (k.real_only) {
            qre[qid] = k.ar[m] * qre[qid] + k.br[m] * esum;
        } else {
            const double qr = qre[qid], qi = qim[qid];
            qre[qid] = k.ar[m] * qr - k.ai[m] * qi + k.br[m] * esum;
            qim[qid] = k.ar[m] * qi + k.ai[m] * qr + k.bi[m] * esum;
        }
    }
}
}  // namespace legacy

static bool bits(const double& a, const double& b) {
    return std::memcmp(&a, &b, sizeof(a)) == 0;
}

template<std::size_t N>
static bool bits(const double (&a)[N], const double (&b)[N]) {
    return std::memcmp(a, b, sizeof(a)) == 0;
}

template<std::size_t N>
static bool quadratures(const Pair (&p)[N], const double (&a)[N], const double (&b)[N]) {
    for (std::size_t i = 0; i < N; ++i)
        if (!bits(p[i].re, a[i]) || !bits(p[i].im, b[i])) return false;
    return true;
}

static void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

static bool same_poles(const ccpr::Poles& p, const legacy::Poles& ref) {
    return p.np == ref.np && bits(p.eps_inf, ref.eps_inf) && bits(p.ar, ref.ar) &&
           bits(p.ai, ref.ai) && bits(p.cr, ref.cr) && bits(p.ci, ref.ci);
}

static void check_history(const ccpr::PqCoefficients<>& p, const legacy::PbcCoef<double>& pref,
                          const ccpr::CenteredCoefficients& q, const legacy::OpenCoef& qref) {
    constexpr std::size_t n = 3, id = 1, size = n * FDTD_CQ_MAXP;
    struct Histories {
        double p0[n] = {}, pre[size] = {}, pim[size] = {}, qre[size] = {}, qim[size] = {};
    };
    Histories ref[2], scalar[2];
    Pair p0[n] = {}, pre[size] = {}, pim[size] = {}, qre[size] = {}, qim[size] = {};
    Pair old{};
    for (int t = 1; t <= 10000; ++t) {
        const Pair next{std::sin(0.031 * t) + 0.25 * std::cos(0.007 * t),
                        std::cos(0.023 * t) - 0.125 * std::sin(0.013 * t)};
        const double e_old[] = {old.re, old.im}, e_new[] = {next.re, next.im};
        for (int j = 0; j < 2; ++j) {
            auto& r = ref[j];
            auto& s = scalar[j];
            legacy::pq_update(pref, id, e_old[j], e_new[j], r.p0, r.pre, r.pim, n);
            legacy::centered_update(qref, id, e_old[j], e_new[j], r.qre, r.qim, n);
            ccpr::pq_update(p, id, e_old[j], e_new[j], s.p0, s.pre, p.real_only ? nullptr : s.pim, n);
            ccpr::centered_update(q, id, e_old[j], e_new[j], s.qre, q.real_only ? nullptr : s.qim, n);
            if (!(bits(r.p0, s.p0) && bits(r.pre, s.pre) && bits(r.pim, s.pim) &&
                  bits(r.qre, s.qre) && bits(r.qim, s.qim)))
                throw std::runtime_error("scalar history mismatch at step " + std::to_string(t));
        }
        ccpr::pq_update(p, id, old, next, p0, pre, p.real_only ? nullptr : pim, n);
        ccpr::centered_update(q, id, old, next, qre, q.real_only ? nullptr : qim, n);
        const auto& a = scalar[0];
        const auto& b = scalar[1];
        if (!(quadratures(p0, a.p0, b.p0) && quadratures(pre, a.pre, b.pre) &&
              quadratures(pim, a.pim, b.pim) && quadratures(qre, a.qre, b.qre) &&
              quadratures(qim, a.qim, b.qim)))
            throw std::runtime_error("quadrature history mismatch at step " + std::to_string(t));
        old = next;
    }
}

static void check_material(const fdtd::MaterialJson& mat, const legacy::CqFile& ref, const char* name) {
    const auto poles = mat.pole_set();
    const auto legacy_poles = legacy::poles_of(ref);
    require(same_poles(poles, legacy_poles), "continuous pole mismatch");
    for (double dt : {1e-9 / (2.0 * C0), 2e-16, 5e-17}) {
        const auto p = ccpr::pq_coefficients(poles, dt, EPSO);
        const auto pr = legacy::pbc_coef<double>(legacy_poles, dt);
        require(p.np == pr.np_eff && p.real_only == bool(pr.real_only) &&
                bits(p.ca, pr.ca) && bits(p.cb, pr.cb) && bits(p.cc, pr.cc) &&
                bits(p.crec, pr.crec) && bits(p.ai, pr.ai) && bits(p.dxi, pr.dxi) &&
                bits(p.dchi, pr.dchi) && bits(p.gi, pr.gi) && bits(p.gi2, pr.gi2),
                "PBC coefficient mismatch");
        const auto q = ccpr::centered_coefficients(poles, dt, EPSO);
        const auto qr = legacy::open_coef(legacy_poles, dt);
        require(q.np == qr.np && q.real_only == bool(qr.real_only) && bits(q.eps_inf, qr.eps_inf) &&
                bits(q.denE, qr.denE) && bits(q.inv_denE, qr.inv_denE) && bits(q.cbvac, qr.cbvac) &&
                bits(q.ar, qr.ar) && bits(q.ai, qr.ai) && bits(q.br, qr.br) && bits(q.bi, qr.bi),
                "open-space coefficient mismatch");
        check_history(p, pr, q, qr);
    }
    std::printf("[OK] %s: bitwise coefficients and 10000-step histories at each of 3 time steps\n", name);
}

static void check_file(const std::filesystem::path& path) {
    const std::string name = path.filename().string();
    try {
        const auto mat = fdtd::load_material_json(path.string().c_str());
        std::ifstream file(path, std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(file)), {});
        legacy::CqFile ref;
        require(legacy::parse_material(text.c_str(), &ref), "scene reader refused file");
        legacy::Poles parsed;
        parsed.np = ref.np;
        parsed.eps_inf = ref.eps_inf;
        std::copy_n(ref.ar, FDTD_CQ_MAXP, parsed.ar);
        std::copy_n(ref.ai, FDTD_CQ_MAXP, parsed.ai);
        std::copy_n(ref.cr, FDTD_CQ_MAXP, parsed.cr);
        std::copy_n(ref.ci, FDTD_CQ_MAXP, parsed.ci);
        require(mat.is_drude == bool(ref.is_drude) && bits(mat.wp, ref.wp) && bits(mat.gamma, ref.gamma) &&
                same_poles(mat.poles, parsed), "parsed field mismatch");
        check_material(mat, ref, name.c_str());
    } catch (const std::runtime_error& e) {
        throw std::runtime_error(name + ": " + e.what());
    }
}

static void check_builtin(const char* name, double eps_inf, double wp, double gamma) {
    legacy::CqFile ref;
    ref.is_drude = 1;
    ref.eps_inf = eps_inf;
    ref.wp = wp;
    ref.gamma = gamma;
    fdtd::MaterialJson mat;
    mat.is_drude = true;
    mat.poles.eps_inf = eps_inf;
    mat.wp = wp;
    mat.gamma = gamma;
    check_material(mat, ref, name);
}

static void check_refusals() {
    const auto reject = [](const std::string& text, bool legacy_refuses) {
        if (legacy_refuses) {
            legacy::CqFile ref;
            require(!legacy::parse_material(text.c_str(), &ref), "legacy refusal fixture survived");
        }
        try {
            (void)fdtd::parse_material_json(text);
        } catch (const std::runtime_error& e) {
            require(std::strncmp(e.what(), "FATAL: ", 7) == 0, "missing fatal diagnostic");
            return;
        }
        throw std::runtime_error("reader accepted invalid material: " + text);
    };
    const std::string pr = R"({"model":"pole_residue","eps_inf":1,)";
    for (const auto& text : {
             std::string("{}"), std::string(R"({"eps_inf":1})"),
             std::string(R"({"model":"drude","eps_inf":1,"gamma_rad_s":1})"),
             std::string(R"({"model":"drude","eps_inf":1,"omega_p_rad_s":1})"),
             pr + R"("poles":[{"a":[-1,0],"c":[-1,0]}]})",
             pr + R"("convention":"bogus","poles":[{"a":[-1,0],"c":[-1,0]}]})",
             pr + R"("convention":"project","poles":[]})",
             pr + R"("convention":"project","poles":[{"a":[-1,0]}]})"})
        reject(text, true);
    std::string oversized = pr + R"("convention":"project","poles":[{"a":[-1,0],"c":[-1,0]})";
    for (int m = 0; m < FDTD_CQ_MAXP; ++m) oversized += R"(,{"a":[-1,0],"c":[-1,0]})";
    reject(oversized + "]}", true);

    // Exact model/keys and numeric pairs close ambiguities in substring matching.
    for (const auto& text : {
             std::string(R"({"model":"unknown","eps_inf":1,"convention":"project","poles":[{"a":[-1,0],"c":[-1,0]}]})"),
             std::string(R"({"model":"drude","eps_inf":1,"omega_p_rad_s":1,"gamma_rad_s":1,"extra":0})"),
             pr + R"("convention":"project","poles":[{"a":[-1,0],"c":[-1,0],"extra":1}]})",
             pr + R"("convention":"project","poles":[{"a":[-1],"c":[-1,0]}]})",
             pr + R"("convention":"project","poles":[{"a":[-1,0],"c":[-1,"x"]}]})"})
        reject(text, false);
    std::puts("[OK] legacy refusal cases and strict schema refusals");
}

static void check_table(const fdtd::MaterialJson& material) {
    fdtd::MaterialTable<> table;
    const auto air = table.add_constant(1.0);
    for (int i = 1; i <= 4; ++i) {
        auto distinct = material;
        distinct.poles.eps_inf += i;
        const auto id = table.add_dispersive(distinct);
        require(id == i && table.at(id).dispersive &&
                bits(table.at(id).material.poles.eps_inf, distinct.poles.eps_inf), "dispersive lookup");
    }
    bool rejected = false;
    try { (void)table.add_dispersive(material); }
    catch (const std::length_error&) { rejected = true; }
    require(rejected, "fifth dispersive material accepted");
    const auto glass = table.add_constant(2.25);
    require(air == 0 && glass == 5 && !table.at(air).dispersive && !table.at(glass).dispersive &&
            bits(table.at(air).material.poles.eps_inf, 1.0) &&
            bits(table.at(glass).material.poles.eps_inf, 2.25), "constant lookup");
    std::puts("[OK] material IDs, constant permittivities and dispersive capacity");
}

// With z = exp(+i omega dt), loss is -Im(chi), as in ade_dispersion_test.cc.
static int loss_check(ccpr::Poles poles, bool reverse) {
    if (reverse) {
        for (int m = 0; m < poles.np; ++m) {
            poles.cr[m] = -poles.cr[m];
            poles.ci[m] = -poles.ci[m];
        }
    }
    const double dt = 2e-16, w = 2.0 * PI * 31e12;
    const auto q = ccpr::centered_coefficients(poles, dt, EPSO);
    const cd z = std::exp(cd(0.0, w * dt));
    cd chi = 0.0;
    for (int m = 0; m < q.np; ++m) {
        const cd a(q.ar[m], q.ai[m]), b(q.br[m], q.bi[m]);
        chi += b * (z + 1.0) / (z - a) + std::conj(b) * (z + 1.0) / (z - std::conj(a));
    }
    const double loss = -chi.imag();
    const bool ok = std::isfinite(loss) && loss > 0.0;
    std::printf("[%s] discrete loss sign: -Im(chi) = %.17g\n", ok ? "OK" : "FAIL", loss);
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && std::strcmp(argv[2], "--reverse-loss") != 0))
        return 2;
    try {
        const std::filesystem::path dir = argv[1];
        const auto loss_mat = fdtd::load_material_json((dir / "si_lorentz.json").string().c_str());
        if (argc == 3) return loss_check(loss_mat.pole_set(), true);
        int count = 0;
        for (const auto& file : std::filesystem::directory_iterator(dir)) {
            if (!file.is_regular_file() || file.path().extension() != ".json") continue;
            check_file(file.path());
            ++count;
        }
        require(count > 0, "no material files");
        check_builtin("open-space built-in Drude", 9.04603, 1.5779137936666154e16, 5.0e13);
        // PBC Config's default n_cm3 and derive_drude_from_density.
        const double n_cm3 = 6.0e17, qe = 1.602176634e-19, mstar = 0.26 * 9.1093837015e-31;
        const double mu = 52.2 + (1417.0 - 52.2) / (1.0 + std::pow(n_cm3 / 9.68e16, 0.68));
        const double tau = (mu * 1.0e-4) * mstar / qe;
        const double wp = std::sqrt((n_cm3 * 1.0e6) * qe * qe / (EPSO * mstar));
        check_builtin("PBC built-in Drude", 11.68, wp, 1.0 / std::max(tau, 1.0e-30));
        check_refusals();
        check_table(loss_mat);
        if (loss_check(loss_mat.pole_set(), false)) return 1;
        std::printf("CCPR checks passed (%d material files)\n", count);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
        return 2;
    }
}
