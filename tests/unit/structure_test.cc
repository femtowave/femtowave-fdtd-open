// Host unit test of the structure file reader (src/structure.hpp, src/json_mini.hpp) and the structure-file shapes
// (src/geometry.hpp). Run by .github/ci/structure_checks.sh. Exit 0 when every check passes, 1 otherwise.
//   1. JSON: values, number text kept, strict refusals (trailing comma, duplicate key, comments, NaN, bad escape).
//   2. Structure: the four built-in open-space scenes written as files load; repeat expansion; reach; every refusal
//      names the key's path.
//   3. Bit identity of membership: a file sphere at the origin and the SphereShape of the built-in scene give the same
//      material at 10^6 sample points around the interface (the uniform sampling formula of fill_material_maps).
//   4. Shapes: box / ellipsoid / cylinder membership at hand-picked points on and around their surfaces.
#include "structure.hpp"

#include <cstdio>
#include <random>
#include <string>

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, msg) do { if (cond) ++g_pass; else { ++g_fail; std::printf("  FAIL %s (line %d)\n", msg, __LINE__); } } while (0)

using fdtd::structure::Structure;
using fdtd::structure::load_text;

static bool loads(const std::string& t, Structure& st, std::string& err) { return load_text(t, "test/s.json", st, err); }
static void refuses(const std::string& t, const std::string& want, const char* what) {
    Structure st; std::string err;
    const bool ok = loads(t, st, err);
    const bool hit = !ok && err.find(want) != std::string::npos;
    if (!hit) std::printf("    (%s) got: %s\n", what, ok ? "accepted" : err.c_str());
    CHECK(hit, what);
}

static const char* HDR = "{\"femtowave_structure\": 1, \"units\": \"nm\", ";

int main() {
    // ---- 1. JSON ----
    {
        fdtd::json::Value v; std::string e;
        CHECK(fdtd::json::parse("{\"a\": [1, 2.50, -3e2, true, null, \"x\\ty\"]}", v, e), "json parses");
        const fdtd::json::Value* a = v.get("a");
        CHECK(a && a->arr.size() == 6, "array length");
        CHECK(a && a->arr[1].str == "2.50" && a->arr[1].num == 2.5, "number text kept");
        CHECK(a && a->arr[2].num == -300.0, "exponent");
        CHECK(a && a->arr[5].str == "x\ty", "escape");
        CHECK(fdtd::json::parse("{\"r\": 40.0}", v, e) && v.get("r")->num == std::atof("40.0"), "strtod == atof");
        CHECK(!fdtd::json::parse("{\"a\": 1,}", v, e) && e.find("trailing comma") != std::string::npos, "trailing comma refused");
        CHECK(!fdtd::json::parse("{\"a\": 1, \"a\": 2}", v, e) && e.find("duplicate key") != std::string::npos, "duplicate key refused");
        CHECK(!fdtd::json::parse("{// c\n\"a\": 1}", v, e), "comment refused");
        CHECK(!fdtd::json::parse("{\"a\": NaN}", v, e), "NaN refused");
        CHECK(!fdtd::json::parse("{\"a\": \"\\u0041\"}", v, e), "\\u refused");
        CHECK(!fdtd::json::parse("{\"a\": 01}", v, e), "leading zero refused");
        CHECK(!fdtd::json::parse("{\"a\": 1} x", v, e) && e.find("line 1, column 10") != std::string::npos, "position in message");
    }
    // ---- 2. Structure ----
    {
        Structure st; std::string err;
        // scene 2 (core-shell) as a file
        const std::string cs = std::string(HDR) +
            "\"materials\": {\"metal\": {\"drude\": {\"eps_inf\": 9.04603, \"omega_p_rad_s\": 1.5779137936666154e16, \"gamma_rad_s\": 5.0e13}},"
            " \"glass\": {\"eps\": 2.25}},"
            "\"objects\": [ {\"name\": \"shell\", \"shape\": \"sphere\", \"material\": \"metal\", \"center\": [0, 0, 0], \"radius\": 40.0},"
            "               {\"name\": \"core\",  \"shape\": \"sphere\", \"material\": \"glass\", \"center\": [0, 0, 0], \"radius\": 25.0} ] }";
        CHECK(loads(cs, st, err), "core-shell loads");
        if (!err.empty()) std::printf("    %s\n", err.c_str());
        CHECK(st.materials.size() == 3 && st.objects.size() == 2, "core-shell sizes");
        CHECK(st.materials[1].kind == fdtd::structure::Material::Drude && st.materials[1].wp == 1.5779137936666154e16, "drude values");
        CHECK(st.objects[1].mat == 2 && st.reach() == 40.0, "core material, reach");
        // vacuum (scene 4)
        CHECK(loads(std::string(HDR) + "\"materials\": {}, \"objects\": []}", st, err) && st.objects.empty(), "vacuum loads");
        // repeat: a dimer
        const std::string dm = std::string(HDR) + "\"materials\": {\"g\": {\"eps\": 4}}, \"objects\": ["
            "{\"name\": \"p\", \"shape\": \"sphere\", \"material\": \"g\", \"center\": [-15, 0, 0], \"radius\": 10,"
            " \"repeat\": {\"count\": 2, \"step\": [30, 0, 0]}} ]}";
        CHECK(loads(dm, st, err) && st.objects.size() == 2 && st.objects[1].c[0] == 15.0 && st.objects[1].name == "p#1", "repeat");
        CHECK(st.reach() == 25.0, "repeat reach");
        // box reach = half diagonal
        CHECK(loads(std::string(HDR) + "\"materials\": {\"g\": {\"eps\": 4}}, \"objects\": [{\"name\": \"b\", \"shape\": \"box\", "
                    "\"material\": \"g\", \"center\": [0, 0, 0], \"size\": [6, 4, 12]}]}", st, err) &&
              std::fabs(st.reach() - 7.0) < 1e-12, "box reach");
        // refusals, each naming the path
        refuses(std::string(HDR) + "\"materials\": {}, \"objects\": [], \"extra\": 1}", "(top level).extra: unknown key", "unknown top key");
        refuses("{\"femtowave_structure\": 2, \"units\": \"nm\", \"materials\": {}, \"objects\": []}", "version 2", "version");
        refuses("{\"femtowave_structure\": 1, \"units\": \"mm\", \"materials\": {}, \"objects\": []}", "units", "units");
        refuses("{\"femtowave_structure\": 1, \"materials\": {}, \"objects\": []}", "missing key \"units\"", "missing units");
        refuses(std::string(HDR) + "\"materials\": {\"vacuum\": {\"eps\": 1}}, \"objects\": []}", "predefined", "vacuum redefined");
        refuses(std::string(HDR) + "\"materials\": {\"g\": {\"eps\": 0.5}}, \"objects\": []}", "materials.g.eps: must be >= 1", "eps < 1");
        refuses(std::string(HDR) + "\"materials\": {\"g\": {\"eps\": 2, \"file\": \"x\"}}, \"objects\": []}", "exactly one", "two material forms");
        refuses(std::string(HDR) + "\"materials\": {\"g\": {\"file\": \"no/such.json\"}}, \"objects\": []}", "cannot open test/no/such.json", "missing file");
        refuses(std::string(HDR) + "\"materials\": {\"m\": {\"drude\": {\"eps_inf\": 1, \"omega_p_rad_s\": 1}}}, \"objects\": []}",
                "materials.m.drude: missing key \"gamma_rad_s\"", "drude missing gamma");
        refuses(std::string(HDR) + "\"materials\": {}, \"objects\": [{\"name\": \"a\", \"shape\": \"sphere\", \"material\": \"gold\", "
                "\"center\": [0,0,0], \"radius\": 1}]}", "objects[0] (\"a\").material: \"gold\" is not defined", "undefined material");
        refuses(std::string(HDR) + "\"materials\": {}, \"objects\": [{\"name\": \"a\", \"shape\": \"cone\", \"material\": \"vacuum\", "
                "\"center\": [0,0,0]}]}", "\"cone\" is not a shape", "unknown shape");
        refuses(std::string(HDR) + "\"materials\": {}, \"objects\": [{\"name\": \"a\", \"shape\": \"sphere\", \"material\": \"vacuum\", "
                "\"center\": [0,0,0], \"radius\": 1, \"size\": [1,1,1]}]}", "objects[0] (\"a\").size: unknown key", "key of another shape");
        refuses(std::string(HDR) + "\"materials\": {}, \"objects\": [{\"name\": \"a\", \"shape\": \"sphere\", \"material\": \"vacuum\", "
                "\"center\": [0,0], \"radius\": 1}]}", "center: must be a list of three", "center of two");
        refuses(std::string(HDR) + "\"materials\": {}, \"objects\": [{\"name\": \"a\", \"shape\": \"sphere\", \"material\": \"vacuum\", "
                "\"center\": [0,0,0], \"radius\": -1}]}", "radius: must be > 0", "negative radius");
        refuses(std::string(HDR) + "\"materials\": {}, \"objects\": [{\"name\": \"a\", \"shape\": \"cylinder\", \"material\": \"vacuum\", "
                "\"center\": [0,0,0], \"radius\": 1, \"height\": 2}]}", "missing key \"axis\"", "cylinder without axis");
        refuses(std::string(HDR) + "\"materials\": {}, \"objects\": [{\"name\": \"a\", \"shape\": \"sphere\", \"material\": \"vacuum\", "
                "\"center\": [0,0,0], \"radius\": 1}, {\"name\": \"a\", \"shape\": \"sphere\", \"material\": \"vacuum\", "
                "\"center\": [0,0,0], \"radius\": 1}]}", "used twice", "duplicate object name");
        refuses(std::string(HDR) + "\"materials\": {}, \"objects\": [{\"name\": \"a\", \"shape\": \"sphere\", \"material\": \"vacuum\", "
                "\"center\": [0,0,0], \"radius\": 1, \"repeat\": {\"count\": 1.5, \"step\": [0,0,0]}}]}", "whole number", "fractional count");
    }
    // ---- 3. bit identity of membership: file sphere vs built-in sphere ----
    {
        Structure st; std::string err;
        loads(std::string(HDR) + "\"materials\": {\"m\": {\"eps\": 2.25}}, \"objects\": [{\"name\": \"s\", \"shape\": \"sphere\", "
              "\"material\": \"m\", \"center\": [0, 0, 0], \"radius\": 40.0}]}", st, err);
        fdtd::Geometry a, b; a.background = b.background = 0;
        a.add_sphere(std::atof("40.0") * 1.0e-9, 1);                 // the built-in scene: radius_nm_cfg * 1.0e-9
        std::vector<unsigned char> id = {0, 1};
        fdtd::structure::add_to_geometry(st, id, b);
        std::mt19937_64 rng(12345);
        std::uniform_real_distribution<double> U(-45.0, 45.0);
        long diff = 0, inside = 0; const double dx = 1.0e-9;
        for (int n = 0; n < 1000000; ++n) {   // offsets on the half-integer lattice of fill_material_maps, near the shell
            const double ydist = std::floor(U(rng)) + 0.5, zdist = std::floor(U(rng)), xdist = std::floor(U(rng));
            const unsigned char ma = a.material_at(ydist * dx, zdist * dx, xdist * dx), mb = b.material_at(ydist * dx, zdist * dx, xdist * dx);
            diff += (ma != mb); inside += (ma == 1);
        }
        CHECK(diff == 0 && inside > 0, "file sphere == built-in sphere at 1e6 lattice points");
        // a sphere off the origin: centre shift is applied before the distance, as for SphereShape's cx
        loads(std::string(HDR) + "\"materials\": {\"m\": {\"eps\": 2.25}}, \"objects\": [{\"name\": \"s\", \"shape\": \"sphere\", "
              "\"material\": \"m\", \"center\": [10, -5, 3], \"radius\": 4}]}", st, err);
        fdtd::Geometry c; fdtd::structure::add_to_geometry(st, id, c);
        CHECK(c.material_at(10e-9, 3e-9, -5e-9) == 1 && c.material_at(14e-9, 3e-9, -5e-9) == 1 && c.material_at(14.01e-9, 3e-9, -5e-9) == 0,
              "sphere centre in (x, z, y) slots");
        CHECK(c.material_at(10e-9, 3e-9, -9.01e-9) == 0 && c.material_at(10e-9, 6.99e-9, -5e-9) == 1, "sphere y and z extents");
    }
    // ---- 4. shapes ----
    {
        Structure st; std::string err;
        const bool ok = loads(std::string(HDR) + "\"materials\": {\"a\": {\"eps\": 2}, \"b\": {\"eps\": 3}, \"c\": {\"eps\": 4}}, \"objects\": ["
              "{\"name\": \"box\", \"shape\": \"box\", \"material\": \"a\", \"center\": [0, 0, 0], \"size\": [20, 10, 4]},"
              "{\"name\": \"ell\", \"shape\": \"ellipsoid\", \"material\": \"b\", \"center\": [0, 0, 20], \"semi_axes\": [8, 4, 2]},"
              "{\"name\": \"rod\", \"shape\": \"cylinder\", \"material\": \"c\", \"center\": [0, 0, -20], \"radius\": 3, \"height\": 30, \"axis\": \"y\"} ]}",
              st, err);
        CHECK(ok, "shapes load");
        std::vector<unsigned char> id = {0, 1, 2, 3};
        fdtd::Geometry g; fdtd::structure::add_to_geometry(st, id, g);
        auto at = [&](double x, double y, double z) { return (int)g.material_at(x * 1e-9, z * 1e-9, y * 1e-9); };   // user (x, y, z) -> slots
        CHECK(at(9.99, 4.99, 1.99) == 1 && at(10.01, 0, 0) == 0 && at(0, 5.01, 0) == 0 && at(0, 0, 2.01) == 0, "box faces (x 20, y 10, z 4)");
        CHECK(at(7.99, 0, 20) == 2 && at(8.01, 0, 20) == 0 && at(0, 3.99, 20) == 2 && at(0, 4.01, 20) == 0 && at(0, 0, 21.99) == 2 && at(0, 0, 22.01) == 0,
              "ellipsoid semi-axes");
        CHECK(at(5.6, 2.9, 20) == 0, "ellipsoid excludes its bounding-box corner");
        CHECK(at(2.99, 14.99, -20) == 3 && at(0, 15.01, -20) == 0 && at(3.01, 0, -20) == 0 && at(0, 0, -17.01) == 3 && at(0, 0, -16.99) == 0 && at(2.2, 0, -17.8) == 0,
              "cylinder along y: radius 3 in x-z, length 30 in y");
        const fdtd::BoxShape* bx = dynamic_cast<const fdtd::BoxShape*>(g.shapes[0].get());
        CHECK(bx && std::fabs(bx->sdf(0, 0, 0) + 2e-9) < 1e-18 && std::fabs(bx->sdf(13e-9, 0, 0) - 3e-9) < 1e-18, "box sdf");
    }

    // ---- 5. package shapes: layers, polygon (extruded), via; units um ----
    {
        Structure st; std::string err;
        const std::string pk = "{\"femtowave_structure\": 1, \"units\": \"um\", "
            "\"layers\": {\"M1\": [0, 0.5], \"D1\": [0.5, 2.0], \"M2\": [2.0, 2.5]}, "
            "\"materials\": {\"cu\": {\"eps\": 1}, \"pi\": {\"eps\": 3.5}}, \"objects\": ["
            "{\"name\": \"diel\", \"shape\": \"polygon\", \"material\": \"pi\", \"layer\": \"D1\", \"vertices\": [[-3,-3],[3,-3],[3,3],[-3,3]]},"
            "{\"name\": \"trace\", \"shape\": \"polygon\", \"material\": \"cu\", \"layer\": \"M1\", \"vertices\": [[-2,-0.25],[2,-0.25],[2,0.25],[-2,0.25]]},"
            "{\"name\": \"ell\", \"shape\": \"polygon\", \"material\": \"cu\", \"z\": [2.0, 2.5], \"vertices\": [[0,0],[2,0],[2,1],[1,1],[1,2],[0,2]]},"
            "{\"name\": \"v\", \"shape\": \"via\", \"material\": \"cu\", \"center\": [1.5, 0], \"radius\": 0.2, \"from\": \"M1\", \"to\": \"M2\","
            " \"repeat\": {\"count\": 2, \"step\": [-3, 0, 0]}} ]}";
        const bool ok = loads(pk, st, err);
        CHECK(ok, "package structure loads");
        if (!ok) std::printf("    %s\n", err.c_str());
        CHECK(st.unit_nm == 1000.0 && st.layers.size() == 3 && st.objects.size() == 5, "units um, 3 layers, 5 objects (via repeated)");
        CHECK(st.objects[1].z0 == 0 && st.objects[1].z1 == 0.5 && st.objects[3].z0 == 0 && st.objects[3].z1 == 2.5, "layer z ranges; via spans M1..M2");
        CHECK(st.objects[4].c[0] == -1.5 && st.objects[4].z0 == 0 && st.objects[4].name == "v#1", "via copy shifted");
        CHECK(std::fabs(st.reach() - std::sqrt(18.0 + 2.0 * 2.0)) < 1e-12 && std::fabs(st.reach_nm() - 1000.0 * st.reach()) < 1e-9, "reach in um and nm");
        std::vector<unsigned char> id = {0, 1, 2};
        fdtd::Geometry g; fdtd::structure::add_to_geometry(st, id, g);
        auto at = [&](double x, double y, double z) { return (int)g.material_at(x * 1e-6, z * 1e-6, y * 1e-6); };   // um
        CHECK(at(0, 2.9, 1.0) == 2 && at(0, 3.1, 1.0) == 0 && at(0, 0, 0.25) == 1 && at(0, 0.3, 0.25) == 0, "dielectric layer and trace");
        CHECK(at(0.5, 1.5, 2.25) == 1 && at(1.5, 1.5, 2.25) == 0 && at(1.5, 0.5, 2.25) == 1, "L-shaped polygon (concave corner excluded)");
        CHECK(at(1.5, 0, 1.2) == 1 && at(1.75, 0, 1.2) == 2 && at(-1.5, 0.1, 1.2) == 1 && at(1.5, 0, 2.6) == 0, "vias through the dielectric");
        // half-open edges: two polygons sharing an edge, a point on the edge belongs to exactly one
        fdtd::PolygonPrismShape a, b; a.vx = {0, 1, 1, 0}; a.vy = {0, 0, 1, 1}; b.vx = {1, 2, 2, 1}; b.vy = {0, 0, 1, 1}; a.z0 = b.z0 = 0; a.z1 = b.z1 = 1;
        int both = 0, none = 0; for (int q = 1; q < 100; ++q) { const double y = q / 100.0; const bool ia = a.inside(1.0, 0.5, y), ib = b.inside(1.0, 0.5, y); both += ia && ib; none += !ia && !ib; }
        CHECK(both == 0 && none == 0, "shared vertical edge belongs to exactly one polygon");
        fdtd::PolygonPrismShape c2, d2; c2.vx = {0, 1, 1, 0}; c2.vy = {0, 0, 1, 1}; d2.vx = {0, 1, 1, 0}; d2.vy = {1, 1, 2, 2}; c2.z0 = d2.z0 = 0; c2.z1 = d2.z1 = 1;
        both = none = 0; for (int q = 1; q < 100; ++q) { const double x = q / 100.0; const bool ic = c2.inside(x, 0.5, 1.0), id = d2.inside(x, 0.5, 1.0); both += ic && id; none += !ic && !id; }
        CHECK(both == 0 && none == 0, "shared horizontal edge belongs to exactly one polygon");
        CHECK(std::fabs(a.sdf(0.5, 0.5, 0.5) + 0.5) < 1e-15 && std::fabs(a.sdf(3.0, 0.5, 0.5) - 2.0) < 1e-15, "polygon prism sdf");
        // refusals
        const std::string H = "{\"femtowave_structure\": 1, \"units\": \"nm\", \"layers\": {\"M1\": [0, 10]}, \"materials\": {\"c\": {\"eps\": 2}}, \"objects\": [";
        refuses(H + "{\"name\": \"p\", \"shape\": \"polygon\", \"material\": \"c\", \"layer\": \"M9\", \"vertices\": [[0,0],[1,0],[0,1]]}]}", "\"M9\" is not defined under \"layers\"", "unknown layer");
        refuses(H + "{\"name\": \"p\", \"shape\": \"polygon\", \"material\": \"c\", \"layer\": \"M1\", \"z\": [0, 1], \"vertices\": [[0,0],[1,0],[0,1]]}]}", "one of the two", "layer and z both");
        refuses(H + "{\"name\": \"p\", \"shape\": \"polygon\", \"material\": \"c\", \"layer\": \"M1\", \"vertices\": [[0,0],[1,0]]}]}", "at least 3", "two vertices");
        refuses(H + "{\"name\": \"p\", \"shape\": \"polygon\", \"material\": \"c\", \"layer\": \"M1\", \"vertices\": [[0,0],[1,1],[2,2]]}]}", "zero area", "collinear polygon");
        refuses(H + "{\"name\": \"p\", \"shape\": \"polygon\", \"material\": \"c\", \"z\": [5, 5], \"vertices\": [[0,0],[1,0],[0,1]]}]}", "z1 must be > z0", "empty z range");
        refuses(H + "{\"name\": \"v\", \"shape\": \"via\", \"material\": \"c\", \"center\": [0, 0, 0], \"radius\": 1, \"z\": [0, 1]}]}", "[x, y]", "via with a 3-D center");
        refuses(H + "{\"name\": \"v\", \"shape\": \"via\", \"material\": \"c\", \"center\": [0, 0], \"radius\": 1, \"from\": \"M1\"}]}", "missing key \"to\"", "via without to");
        refuses("{\"femtowave_structure\": 1, \"units\": \"nm\", \"layers\": {\"M1\": [3, 1]}, \"materials\": {}, \"objects\": []}", "layers.M1: z1 must be > z0", "inverted layer");
    }
    std::printf("structure_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
