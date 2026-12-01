#pragma once
// =============================================================================
// Geometry: signed distance fields (SDF) and material assignment, shared by the open-space and PBC scenes.
//
// Arguments are always in the slot order (x, z, y) of the core frame, in metres; callers pass offsets from the
// scatterer centre. Inside the shapes the offset locals are named ay (holds the x offset), az, ax (holds the y
// offset): only the names are swapped, the arithmetic treats x and y alike.
//
// Why there is an inside() in addition to sdf(): distance and membership are two different questions.
// A sphere's sdf is `sqrt(x^2 + y^2 + z^2) - r`, and open space assigns materials with `sdf(...) <= 0`. The PBC
// cylinder test compares squares, `x*x + y*y <= r*r && fabs(z) <= half_height`, without a square root.
// `sqrt(s) <= r` and `s <= r*r` are not bitwise equivalent (sqrt is correctly rounded), so in a very thin band
// they disagree, and a sample point there would get a different material id on the outermost interface layer.
//
//   sdf()     the true signed distance; subpixel smoothing (not implemented yet) would use its magnitude and gradient
//   inside()  material membership; by default exactly `sdf(...) <= 0.0`
//
// So open-space shapes (no override) keep the sdf test, and CylinderShape overrides inside() with the squared
// test used by the PBC scene's point_in_cylinder. Both paths are bit-identical to their scene by construction.
// =============================================================================

#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

namespace fdtd {

struct Shape {
    virtual ~Shape() = default;
    // SDF convention: negative inside, zero on the interface, positive outside, in metres.
    virtual double sdf(double x, double z, double y) const = 0;
    // Material membership. Default: the sdf test.
    virtual bool inside(double x, double z, double y) const { return sdf(x, z, y) <= 0.0; }
    unsigned char material = 0;   // 0 = background (the solver's MAT_VACUUM, pinned by a static_assert there)
};

struct SphereShape : Shape {
    double cx = 0.0, cz = 0.0, cy = 0.0, r = 0.0;
    SphereShape(double r_, unsigned char m) : r(r_) { material = m; }
    double sdf(double x, double z, double y) const override {
        const double ay = x - cx, az = z - cz, ax = y - cy;
        return std::sqrt(ay * ay + az * az + ax * ax) - r;
    }
};

// Cylinder with its axis along z (the PBC geometry); open space does not use it.
struct CylinderShape : Shape {
    double cx = 0.0, cz = 0.0, cy = 0.0;
    double r = 0.0, half_height = 0.0;
    CylinderShape(double r_, double half_h, unsigned char m)
        : r(r_), half_height(half_h) { material = m; }
    // True distance. dr: radial distance in the x-y plane; dz: distance along the axis.
    double sdf(double x, double z, double y) const override {
        const double ay = x - cx, az = z - cz, ax = y - cy;
        const double dr = std::sqrt(ay * ay + ax * ax) - r;
        const double dz = std::fabs(az) - half_height;
        if (dr > 0.0 && dz > 0.0) return std::sqrt(dr * dr + dz * dz);
        return (dr > dz) ? dr : dz;
    }
    // Must stay identical to the PBC scene's point_in_cylinder: squared comparison, no square root, x^2 added first.
    // Bit-identical material maps in the PBC scene depend on this line; changing it changes the physics.
    bool inside(double x, double z, double y) const override {
        const double ay = x - cx, az = z - cz, ax = y - cy;
        return (ay * ay + ax * ax <= r * r) && (std::fabs(az) <= half_height);
    }
};

// ---- structure-file shapes (docs/structure_file.md, src/structure.hpp). Not used by any built-in scene. ----
// Membership is exact (inside() compares the coordinates, no square root where none is needed); sdf() is the true
// distance for the box and the cylinder and a bound (not the exact distance) for the ellipsoid. No scene uses
// sdf() of these shapes today (subpixel smoothing is refused with a structure file).

// Axis-aligned box: half sizes hx, hy, hz.
struct BoxShape : Shape {
    double cx = 0.0, cz = 0.0, cy = 0.0, hx = 0.0, hz = 0.0, hy = 0.0;
    double sdf(double x, double z, double y) const override {
        const double qx = std::fabs(x - cx) - hx, qz = std::fabs(z - cz) - hz, qy = std::fabs(y - cy) - hy;
        const double ox = qx > 0.0 ? qx : 0.0, oz = qz > 0.0 ? qz : 0.0, oy = qy > 0.0 ? qy : 0.0;
        const double outside = std::sqrt(ox * ox + oz * oz + oy * oy);
        const double m = qx > qz ? (qx > qy ? qx : qy) : (qz > qy ? qz : qy);
        return outside + (m < 0.0 ? m : 0.0);
    }
    bool inside(double x, double z, double y) const override {
        return std::fabs(x - cx) <= hx && std::fabs(z - cz) <= hz && std::fabs(y - cy) <= hy;
    }
};

// Axis-aligned ellipsoid: semi-axes ax, ay, az.
struct EllipsoidShape : Shape {
    double cx = 0.0, cz = 0.0, cy = 0.0, ax = 0.0, az = 0.0, ay = 0.0;
    double sdf(double x, double z, double y) const override {   // a bound: (|q|_scaled - 1) * min semi-axis
        const double u = (x - cx) / ax, w = (z - cz) / az, v = (y - cy) / ay;
        const double mn = ax < ay ? (ax < az ? ax : az) : (ay < az ? ay : az);
        return (std::sqrt(u * u + w * w + v * v) - 1.0) * mn;
    }
    bool inside(double x, double z, double y) const override {
        const double u = (x - cx) / ax, w = (z - cz) / az, v = (y - cy) / ay;
        return u * u + v * v + w * w <= 1.0;
    }
};

// Cylinder with its axis along x (axis 0), y (1) or z (2): radius r, length 2 * half_len.
struct CylinderAxisShape : Shape {
    double cx = 0.0, cz = 0.0, cy = 0.0, r = 0.0, half_len = 0.0; int axis = 2;
    void split(double x, double z, double y, double& a, double& r2) const {
        const double dx = x - cx, dz = z - cz, dy = y - cy;
        if (axis == 0)      { a = dx; r2 = dy * dy + dz * dz; }
        else if (axis == 1) { a = dy; r2 = dx * dx + dz * dz; }
        else                { a = dz; r2 = dx * dx + dy * dy; }
    }
    double sdf(double x, double z, double y) const override {
        double a, r2; split(x, z, y, a, r2);
        const double dr = std::sqrt(r2) - r, da = std::fabs(a) - half_len;
        if (dr > 0.0 && da > 0.0) return std::sqrt(dr * dr + da * da);
        return dr > da ? dr : da;
    }
    bool inside(double x, double z, double y) const override {
        double a, r2; split(x, z, y, a, r2);
        return r2 <= r * r && std::fabs(a) <= half_len;
    }
};

// Polygon in the x-y plane extruded along z from z0 to z1 (a trace, a pad, a plane of a package layer). Vertices in
// order (either orientation); membership by the even-odd rule with half-open edges, so a point on a shared edge of
// two abutting polygons belongs to exactly one of them; z0 <= z <= z1. sdf() is the exact distance to the prism.
struct PolygonPrismShape : Shape {
    std::vector<double> vx, vy;   // vertices (m)
    double z0 = 0.0, z1 = 0.0;
    bool in_xy(double x, double y) const {
        bool in = false;
        const size_t n = vx.size();
        for (size_t a = 0, b = n - 1; a < n; b = a++) {
            const bool ya = vy[a] > y, yb = vy[b] > y;
            if (ya != yb && x < (vx[b] - vx[a]) * (y - vy[a]) / (vy[b] - vy[a]) + vx[a]) in = !in;
        }
        return in;
    }
    double sdf(double x, double z, double y) const override {
        double d2 = -1.0;
        const size_t n = vx.size();
        for (size_t a = 0, b = n - 1; a < n; b = a++) {   // distance to the polygon's edges in x-y
            const double ex = vx[a] - vx[b], ey = vy[a] - vy[b], px = x - vx[b], py = y - vy[b];
            const double ee = ex * ex + ey * ey;
            double t = ee > 0.0 ? (px * ex + py * ey) / ee : 0.0; t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
            const double qx = px - t * ex, qy = py - t * ey, q2 = qx * qx + qy * qy;
            if (d2 < 0.0 || q2 < d2) d2 = q2;
        }
        const double dxy = in_xy(x, y) ? -std::sqrt(d2) : std::sqrt(d2);
        const double dz = std::fabs(z - 0.5 * (z0 + z1)) - 0.5 * (z1 - z0);
        if (dxy > 0.0 && dz > 0.0) return std::sqrt(dxy * dxy + dz * dz);
        return dxy > dz ? dxy : dz;
    }
    bool inside(double x, double z, double y) const override { return z >= z0 && z <= z1 && in_xy(x, y); }
};

struct Geometry {
    unsigned char background = 0;
    std::vector<std::unique_ptr<Shape> > shapes;   // later shapes override earlier ones (Meep convention)
    void add_sphere(double r, unsigned char m) {
        shapes.push_back(std::unique_ptr<Shape>(new SphereShape(r, m)));
    }
    void add_cylinder(double r, double half_h, unsigned char m) {
        shapes.push_back(std::unique_ptr<Shape>(new CylinderShape(r, half_h, m)));
    }
    unsigned char material_at(double x, double z, double y) const {
        unsigned char m = background;
        for (size_t s = 0; s < shapes.size(); ++s)
            if (shapes[s]->inside(x, z, y)) m = shapes[s]->material;
        return m;
    }
};

}  // namespace fdtd
